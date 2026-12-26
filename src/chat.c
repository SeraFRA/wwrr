/*
 * chat.c — conversazione con un modello Instruct (M6). Contratto in chat.h.
 * C11 puro, solo stdlib.
 */

#include "chat.h"

#include "json_min.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* posizioni lette per volta: 512 tengono il workspace sotto 40 MB */
#define PEZZO 512u

static int leggi_generazione(chat *h, const char *dir, char *err, size_t errcap)
{
    char path[1024];
    jm_arena ar = {NULL};
    jm_val *r, *v;
    char *b;
    size_t len, i;
    int rc = -1;

    if ((size_t)snprintf(path, sizeof(path), "%s/generation_config.json", dir) >=
        sizeof(path)) {
        snprintf(err, errcap, "percorso troppo lungo");
        return -1;
    }
    b = jm_slurp(path, &len, err, errcap);
    if (b == NULL) {
        return -1;
    }
    r = jm_parse(b, len, &ar, err, errcap);
    if (r == NULL) {
        goto fine;
    }
    h->penalita = 1.0f;
    v = jm_obj_get(r, "repetition_penalty");
    if (v != NULL) {
        if (v->type != JM_NUM || !(v->num > 0.0)) {
            snprintf(err, errcap, "generation_config.json: repetition_penalty");
            goto fine;
        }
        h->penalita = (float)v->num;
    }
    v = jm_obj_get(r, "eos_token_id");
    h->n_fine = 0u;
    if (v != NULL && v->type == JM_NUM && v->is_int) {
        h->fine[h->n_fine++] = v->inum;
    } else if (v != NULL && v->type == JM_ARR && v->n_items <= CHAT_FINE_MAX) {
        for (i = 0; i < v->n_items && v->items[i]->type == JM_NUM &&
                    v->items[i]->is_int; i++) {
            h->fine[h->n_fine++] = v->items[i]->inum;
        }
        if (i < v->n_items) {
            h->n_fine = 0u;
        }
    }
    if (h->n_fine == 0u) {
        snprintf(err, errcap, "generation_config.json: eos_token_id");
        goto fine;
    }
    rc = 0;
fine:
    jm_arena_free(&ar);
    free(b);
    return rc;
}

int chat_apri(chat *h, fw_model *m, const tokenizer *t, const char *dir,
              size_t contesto, char *err, size_t errcap)
{
    size_t V = (size_t)m->cfg.vocab_size;

    memset(h, 0, sizeof(*h));
    if (errcap > 0u) {
        err[0] = '\0';
    }
    h->m = m;
    h->t = t;
    h->im_start = tok_speciale(t, "<|im_start|>");
    h->im_end = tok_speciale(t, "<|im_end|>");
    if (h->im_start < 0 || h->im_end < 0 || (uint64_t)h->im_start >= V ||
        (uint64_t)h->im_end >= V) {
        snprintf(err, errcap, "il vocabolario non ha <|im_start|> e <|im_end|>");
        return -1;
    }
    if (leggi_generazione(h, dir, err, errcap) != 0) {
        return -1;
    }
    if (contesto == 0u || contesto > m->cfg.max_position_embeddings) {
        snprintf(err, errcap, "contesto di %llu token: il modello arriva a %llu",
                 (unsigned long long)contesto,
                 (unsigned long long)m->cfg.max_position_embeddings);
        return -1;
    }
    if (fw_kvcache_init(m, contesto, contesto < PEZZO ? contesto : PEZZO, &h->c,
                        err, errcap) != 0) {
        return -1;
    }
    h->storia = (int64_t *)malloc(contesto * sizeof(*h->storia));
    h->visto = (unsigned char *)calloc(V, 1u);
    if (h->storia == NULL || h->visto == NULL) {
        snprintf(err, errcap, "memoria esaurita per la conversazione");
        chat_chiudi(h);
        return -1;
    }
    return 0;
}

void chat_chiudi(chat *h)
{
    if (h->c.ws != NULL) {
        fw_kvcache_free(&h->c);
    }
    free(h->storia);
    free(h->visto);
    memset(h, 0, sizeof(*h));
}

void chat_azzera(chat *h)
{
    h->c.len = 0u;
    h->n = 0u;
    h->aperto = 0;
    memset(h->visto, 0, (size_t)h->m->cfg.vocab_size);
}

/* Accoda i token di `l` tutti insieme o nessuno. 1: non c'e' posto. */
static int accoda(chat *h, const tok_lista *l, char *err, size_t errcap)
{
    size_t i;
    if (l->n > h->c.cap - h->n) {
        snprintf(err, errcap, "conversazione piena: %llu token su %llu, il "
                 "messaggio ne chiede altri %llu", (unsigned long long)h->n,
                 (unsigned long long)h->c.cap, (unsigned long long)l->n);
        return 1;
    }
    for (i = 0; i < l->n; i++) {
        if ((uint64_t)l->id[i] >= h->m->cfg.vocab_size) {
            snprintf(err, errcap, "il token %lld non esiste nel modello",
                     (long long)l->id[i]);
            return -1;
        }
    }
    for (i = 0; i < l->n; i++) {
        h->storia[h->n++] = l->id[i];
        h->visto[l->id[i]] = 1u;
    }
    return 0;
}

/* <|im_start|> e <|im_end|>, qui e solo qui, vengono dal testo. */
static int fisso(const chat *h, const char *s, tok_lista *l, char *err,
                 size_t errcap)
{
    return tok_codifica(h->t, s, strlen(s), TOK_SPECIALI, l, err, errcap);
}

/* Chiude la risposta precedente, se serve. */
static int chiusura(const chat *h, tok_lista *l, char *err, size_t errcap)
{
    return h->aperto ? fisso(h, "<|im_end|>\n", l, err, errcap) : 0;
}

/* <|im_start|>ruolo\ntesto<|im_end|>\n */
static int componi(const chat *h, const char *ruolo, const char *testo,
                   size_t len, tok_lista *l, char *err, size_t errcap)
{
    size_t nr = strlen(ruolo);
    char *b = (char *)malloc(nr + 1u + len);
    int rc;
    if (b == NULL) {
        snprintf(err, errcap, "memoria esaurita per il messaggio");
        return -1;
    }
    /* ruolo e testo insieme: un a capo in testa al messaggio si fonde con
     * quello del ruolo, come nel riferimento */
    memcpy(b, ruolo, nr);
    b[nr] = '\n';
    if (len > 0u) {
        memcpy(b + nr + 1u, testo, len);
    }
    rc = fisso(h, "<|im_start|>", l, err, errcap) != 0 ||
         tok_codifica(h->t, b, nr + 1u + len, 0u, l, err, errcap) != 0 ||
         fisso(h, "<|im_end|>\n", l, err, errcap) != 0;
    free(b);
    return rc ? -1 : 0;
}

int chat_messaggio(chat *h, const char *ruolo, const char *testo, size_t len,
                   char *err, size_t errcap)
{
    tok_lista l = {NULL, NULL, NULL, 0u, 0u};
    int rc = -1;
    if (chiusura(h, &l, err, errcap) == 0 &&
        componi(h, ruolo, testo, len, &l, err, errcap) == 0) {
        rc = accoda(h, &l, err, errcap);
    }
    if (rc == 0) {
        h->aperto = 0;
    }
    tok_lista_libera(&l);
    return rc;
}

int chat_apri_risposta(chat *h, char *err, size_t errcap)
{
    tok_lista l = {NULL, NULL, NULL, 0u, 0u};
    int rc = fisso(h, "<|im_start|>assistant\n", &l, err, errcap);
    if (rc == 0) {
        rc = accoda(h, &l, err, errcap);
    }
    tok_lista_libera(&l);
    return rc;
}

typedef struct {
    chat *h;
    dec_emetti emetti;
    void *ctx;
    chat_esito *esito;
} turno;

/* Penalita' sulle ripetizioni: ogni token gia' visto diventa meno probabile. */
static void penalizza(void *ctx, float *logits, size_t n)
{
    const chat *h = ((const turno *)ctx)->h;
    size_t i;
    for (i = 0; h->penalita != 1.0f && i < n; i++) {
        if (h->visto[i]) {
            logits[i] = logits[i] < 0.0f ? logits[i] * h->penalita
                                         : logits[i] / h->penalita;
        }
    }
}

static int ricevi(void *ctx, int64_t id)
{
    turno *u = (turno *)ctx;
    chat *h = u->h;
    size_t i;
    for (i = 0; i < h->n_fine; i++) {
        if (id == h->fine[i]) {
            u->esito->finito = 1;
            return 1; /* non entra nella storia: chiude <|im_end|>, sempre */
        }
    }
    h->storia[h->n++] = id;
    h->visto[id] = 1u;
    u->esito->generati++;
    return u->emetti(u->ctx, id);
}

int chat_turno(chat *h, const char *testo, size_t len, size_t n_max,
               dec_emetti emetti, void *ctx, chat_esito *esito,
               char *err, size_t errcap)
{
    tok_lista l = {NULL, NULL, NULL, 0u, 0u};
    turno u;
    int rc = -1;

    memset(esito, 0, sizeof(*esito));
    if (n_max == 0u) {
        snprintf(err, errcap, "la risposta deve poter avere almeno un token");
        return -1;
    }
    if (chiusura(h, &l, err, errcap) != 0 ||
        (h->n == 0u && componi(h, "system", CHAT_SISTEMA, strlen(CHAT_SISTEMA),
                               &l, err, errcap) != 0) ||
        componi(h, "user", testo, len, &l, err, errcap) != 0 ||
        fisso(h, "<|im_start|>assistant\n", &l, err, errcap) != 0) {
        goto fine;
    }
    /* si entra solo se c'e' posto anche per la risposta intera */
    if (l.n > h->c.cap - h->n || n_max > h->c.cap - h->n - l.n) {
        snprintf(err, errcap, "conversazione piena: %llu token su %llu, ne "
                 "servono altri %llu fra messaggio e risposta",
                 (unsigned long long)h->n, (unsigned long long)h->c.cap,
                 (unsigned long long)(l.n + n_max));
        rc = 1;
        goto fine;
    }
    rc = accoda(h, &l, err, errcap);
    if (rc != 0) {
        goto fine;
    }
    h->aperto = 1;
    u.h = h;
    u.emetti = emetti;
    u.ctx = ctx;
    u.esito = esito;
    esito->letti = h->n - h->c.len;
    rc = dec_continua(h->m, &h->c, h->storia + h->c.len, esito->letti, n_max,
                      penalizza, ricevi, &u, &esito->tempi, err, errcap);
fine:
    tok_lista_libera(&l);
    return rc;
}
