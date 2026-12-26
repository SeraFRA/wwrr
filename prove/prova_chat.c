/*
 * prova_chat.c — gate C1-C6 di M6 (docs/M6.md), coi pesi Instruct.
 *
 *   C1  formato: id identici ad apply_chat_template;
 *   C2  messaggi ostili: nessun token speciale in piu';
 *   C3  forward: stesso primo token e scarto dei logits <= 0,1 (come S2);
 *   C4  risposte: tutti i token identici al riferimento, 3 turni;
 *   C5  ogni turno legge solo i token nuovi, e rileggendo tutto da capo la
 *       risposta e' la stessa;
 *   C6  (con --piena) conversazione da 4096 token: il messaggio che non entra
 *       viene rifiutato senza toccare la storia; picco RSS <= 1,5x i pesi.
 *
 * Uso: prova_chat DIR_MODELLO chat.json chat_riferimento.json [N | --piena]
 *   N: solo le prime N conversazioni di C3-C5 (per i mutanti);
 *   --piena: solo C6.
 * EXIT 0 verde, 1 rosso, 2 errore di uso o di lettura.
 */

#if !defined(_WIN32)
#define _DEFAULT_SOURCE
#endif

#include "../src/chat.h"
#include "../src/json_min.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
static double picco_rss(void)
{
    PROCESS_MEMORY_COUNTERS p;
    p.cb = sizeof(p);
    return GetProcessMemoryInfo(GetCurrentProcess(), &p, sizeof(p))
               ? (double)p.PeakWorkingSetSize : -1.0;
}
#else
#include <sys/resource.h>
static double picco_rss(void)
{
    struct rusage u;
    return getrusage(RUSAGE_SELF, &u) == 0 ? (double)u.ru_maxrss * 1024.0 : -1.0;
}
#endif

#define C3_SCARTO 0.1
#define CONTESTO 4096u

static int rossi = 0;

static void verdetto(const char *gate, long sbagli, long su)
{
    printf("  %s %s: %ld sbagliati su %ld\n",
           sbagli == 0 && su > 0 ? "[OK]     " : "[FALLITO]", gate, sbagli, su);
    rossi += sbagli != 0 || su == 0;
}

static jm_val *campo(jm_val *o, const char *nome, int tipo)
{
    jm_val *v = jm_obj_get(o, nome);
    if (v == NULL || (int)v->type != tipo) {
        fprintf(stderr, "fixture: campo '%s' mancante o di tipo sbagliato\n", nome);
        exit(2);
    }
    return v;
}

static jm_val *leggi(const char *path, jm_arena *ar, char **buf)
{
    char err[256];
    size_t n;
    jm_val *v = NULL;
    *buf = jm_slurp(path, &n, err, sizeof(err));
    if (*buf != NULL) {
        v = jm_parse(*buf, n, ar, err, sizeof(err));
    }
    if (v == NULL) {
        fprintf(stderr, "%s: %s\n", path, err);
        exit(2);
    }
    return v;
}

static void deve(int rc, const char *err)
{
    if (rc != 0) {
        fprintf(stderr, "ERRORE: %s\n", err);
        exit(2);
    }
}

static int uguali(const int64_t *a, size_t n, const jm_val *atteso)
{
    size_t i;
    for (i = 0; i < n && i < atteso->n_items && a[i] == atteso->items[i]->inum; i++) {
    }
    return i == n && n == atteso->n_items;
}

static int zitto(void *ctx, int64_t id)
{
    (void)ctx;
    (void)id;
    return 0;
}

static void formato(chat *h, jm_val *in, jm_val *att)
{
    char err[256];
    size_t i, k;
    long no = 0;
    for (i = 0; i < in->n_items && i < att->n_items; i++) {
        jm_val *c = in->items[i];
        chat_azzera(h);
        if (strcmp(c->items[0]->items[0]->str, "system") != 0) {
            deve(chat_messaggio(h, "system", CHAT_SISTEMA, strlen(CHAT_SISTEMA),
                                err, sizeof(err)), err);
        }
        for (k = 0; k < c->n_items; k++) {
            const char *t = c->items[k]->items[1]->str;
            deve(chat_messaggio(h, c->items[k]->items[0]->str, t, strlen(t), err,
                                sizeof(err)), err);
        }
        deve(chat_apri_risposta(h, err, sizeof(err)), err);
        if (!uguali(h->storia, h->n, att->items[i])) {
            printf("  conversazione %lu diversa\n", (unsigned long)i + 1u);
            no++;
        }
    }
    verdetto("C1 formato", no, in->n_items == att->n_items ? (long)i : 0);
}

static long speciali(const chat *h, size_t da)
{
    size_t i, len;
    long n = 0;
    for (i = da; i < h->n; i++) {
        /* sono token aggiunti quelli che si riconoscono dal loro contenuto */
        const unsigned char *b = tok_byte(h->t, h->storia[i], &len);
        char s[64];
        if (b != NULL && len < sizeof(s) && b[0] == '<') {
            memcpy(s, b, len);
            s[len] = '\0';
            n += tok_speciale(h->t, s) == h->storia[i];
        }
    }
    return n;
}

static void ostili(chat *h, jm_val *in)
{
    char err[256];
    size_t i;
    long no = 0;
    chat_azzera(h);
    for (i = 0; i < in->n_items; i++) {
        size_t da = h->n;
        deve(chat_messaggio(h, "user", in->items[i]->str,
                            strlen(in->items[i]->str), err, sizeof(err)), err);
        /* solo <|im_start|> in testa e <|im_end|> in fondo */
        if (speciali(h, da) != 2 || h->storia[da] != h->im_start) {
            printf("  messaggio ostile %lu: comando accettato\n",
                   (unsigned long)i + 1u);
            no++;
        }
    }
    verdetto("C2 messaggi ostili", no, (long)i);
}

/* C3 sul primo turno: il riferimento da' i 5 logits piu' alti. */
static void forward(chat *h, jm_val *turno, double *scarto, long *no)
{
    jm_val *nuovi = campo(turno, "nuovi", JM_ARR), *top = campo(turno, "top5", JM_ARR);
    size_t V = (size_t)h->m->cfg.vocab_size, i, primo = 0u;
    float *l = (float *)malloc(V * sizeof(*l));
    int64_t *ids = (int64_t *)malloc(nuovi->n_items * sizeof(*ids));
    char err[256];
    if (l == NULL || ids == NULL) {
        exit(2);
    }
    for (i = 0; i < nuovi->n_items; i++) {
        ids[i] = nuovi->items[i]->inum;
    }
    deve(fw_forward(h->m, ids, nuovi->n_items, l, err, sizeof(err)), err);
    for (i = 1; i < V; i++) {
        primo = l[i] > l[primo] ? i : primo;
    }
    *no += (int64_t)primo != top->items[0]->items[0]->inum;
    for (i = 0; i < top->n_items; i++) {
        double d = fabs((double)l[top->items[i]->items[0]->inum] -
                        top->items[i]->items[1]->num);
        *scarto = d > *scarto ? d : *scarto;
    }
    free(l);
    free(ids);
}

/* La storia prima della risposta k, rifatta da capo in `h`: i messaggi interi
 * e le risposte gia' date, chiuse qui dal banco e non da chat.c. */
static void rifai(chat *h, jm_val *messaggi, size_t k, const int64_t *storia,
                  const size_t *inizi, const size_t *lunghe)
{
    char err[256];
    size_t j, z;
    tok_lista chiudi = {NULL, NULL, NULL, 0u, 0u};
    deve(tok_codifica(h->t, "<|im_end|>\n", 11u, TOK_SPECIALI, &chiudi, err,
                      sizeof(err)), err);
    chat_azzera(h);
    deve(chat_messaggio(h, "system", CHAT_SISTEMA, strlen(CHAT_SISTEMA), err,
                        sizeof(err)), err);
    for (j = 0; j <= k; j++) {
        const char *t = messaggi->items[j]->str;
        deve(chat_messaggio(h, "user", t, strlen(t), err, sizeof(err)), err);
        deve(chat_apri_risposta(h, err, sizeof(err)), err);
        for (z = 0; j < k && z < lunghe[j]; z++) {
            h->storia[h->n++] = storia[inizi[j] + z];
        }
        for (z = 0; j < k && z < chiudi.n; z++) {
            h->storia[h->n++] = chiudi.id[z];
        }
    }
    tok_lista_libera(&chiudi);
}

static void conversazioni(chat *h, jm_val *in, jm_val *rif, size_t quante)
{
    jm_val *att = campo(rif, "chat", JM_ARR);
    size_t n_max = (size_t)campo(rif, "max_token", JM_NUM)->inum;
    char err[256];
    size_t i, k, z;
    long no3 = 0, no4 = 0, no5 = 0, turni = 0, token = 0, giusti = 0;
    double scarto = 0.0, t_decode = 0.0, t_attesa = 0.0;
    long n_decode = 0;
    int64_t *copia = (int64_t *)malloc(CONTESTO * sizeof(*copia));

    if (copia == NULL) {
        exit(2);
    }
    for (i = 0; i < in->n_items && i < quante; i++) {
        size_t inizi[16], lunghe[16];
        if (in->items[i]->n_items > 16u) {
            exit(2);
        }
        forward(h, att->items[i]->items[0], &scarto, &no3);
        chat_azzera(h);
        for (k = 0; k < in->items[i]->n_items; k++) {
            jm_val *a = att->items[i]->items[k];
            jm_val *nuovi = campo(a, "nuovi", JM_ARR), *gen = campo(a, "generati", JM_ARR);
            int finito = campo(a, "finito", JM_BOOL)->boolean;
            size_t attesi = gen->n_items - (finito ? 1u : 0u), da = h->n, gia = h->c.len;
            size_t inizio, n_dopo;
            const char *t = in->items[i]->items[k]->str;
            chat_esito e, e2;
            int esatto;

            deve(chat_turno(h, t, strlen(t), n_max, zitto, NULL, &e, err,
                            sizeof(err)), err);
            turni++;
            inizio = h->n - e.generati;
            inizi[k] = inizio;
            lunghe[k] = e.generati;
            /* C4: stessi id nuovi, stessa risposta, stessa fine */
            esatto = inizio - da == nuovi->n_items && e.generati == attesi &&
                     e.finito == finito;
            for (z = 0; z < nuovi->n_items && da + z < inizio; z++) {
                esatto &= h->storia[da + z] == nuovi->items[z]->inum;
            }
            for (z = 0; z < attesi; z++) {
                int si = z < e.generati &&
                         h->storia[inizio + z] == gen->items[z]->inum;
                giusti += si;
                esatto &= si;
            }
            token += (long)attesi;
            if (!esatto) {
                printf("  conversazione %lu, messaggio %lu: risposta diversa\n",
                       (unsigned long)i + 1u, (unsigned long)k + 1u);
                no4++;
            }
            t_attesa += e.tempi.t_prefill_s;
            t_decode += e.tempi.t_decode_s;
            n_decode += (long)e.tempi.n_forward_decode;
            /* C5: letti solo i nuovi (piu' l'eventuale ultimo token della
             * risposta tagliata, che la cache non aveva ancora) */
            esatto = e.letti == inizio - gia && gia + 1u >= da &&
                     h->c.len + 1u >= h->n;
            /* ... e da cache vuota viene la stessa cosa */
            n_dopo = h->n;
            memcpy(copia, h->storia, n_dopo * sizeof(*copia));
            {
                size_t j;
                rifai(h, in->items[i], k, copia, inizi, lunghe);
                esatto = esatto && h->n == inizio &&
                         memcmp(copia, h->storia, inizio * sizeof(*copia)) == 0;
                /* si rimette la storia com'era prima del messaggio */
                chat_azzera(h);
                for (j = 0; j < da; j++) {
                    h->storia[h->n++] = copia[j];
                    h->visto[copia[j]] = 1u;
                }
                h->aperto = da > 0u;
                deve(chat_turno(h, t, strlen(t), n_max, zitto, NULL, &e2, err,
                                sizeof(err)), err);
                esatto = esatto && h->n == n_dopo && e2.letti == inizio &&
                         memcmp(copia, h->storia, n_dopo * sizeof(*copia)) == 0;
            }
            if (!esatto) {
                printf("  conversazione %lu, messaggio %lu: memoria fra i turni\n",
                       (unsigned long)i + 1u, (unsigned long)k + 1u);
                no5++;
            }
        }
        fflush(stdout);
    }
    verdetto("C3 stesso primo token", no3, (long)i);
    printf("  %s C3 scarto massimo dei logits: %g (soglia %g)\n",
           scarto <= C3_SCARTO ? "[OK]     " : "[FALLITO]", scarto, C3_SCARTO);
    rossi += !(scarto <= C3_SCARTO);
    verdetto("C4 risposte", no4, turni);
    printf("  token identici al riferimento: %ld/%ld\n", giusti, token);
    verdetto("C5 memoria fra i turni", no5, turni);
    if (t_decode > 0.0 && turni > 0) {
        printf("  velocita': %.2f token/s, attesa media prima della risposta %.2f s\n",
               (double)n_decode / t_decode, t_attesa / (double)turni);
    }
    free(copia);
}

static void piena(chat *h)
{
    char err[256], *b;
    size_t n = 0u, len, da, gia;
    int rc;
    chat_esito e;
    double rss, limite;
    const char *pezzo = "Una riga lunga per riempire la conversazione. ";

    limite = 1.5 * (double)h->m->st.data_size;
    len = strlen(pezzo);
    b = (char *)malloc(len * 200u);
    if (b == NULL) {
        exit(2);
    }
    for (n = 0; n < 200u; n++) {
        memcpy(b + n * len, pezzo, len);
    }
    /* messaggi sempre piu' corti finche' resta posto per uno solo */
    for (n = 200u; n > 0u;) {
        rc = chat_turno(h, b, n * len, 8u, zitto, NULL, &e, err, sizeof(err));
        if (rc == 0) {
            continue;
        }
        if (rc != 1) {
            deve(rc, err);
        }
        n /= 2u;
    }
    printf("  riempita: %lu token su %lu\n", (unsigned long)h->n,
           (unsigned long)h->c.cap);
    da = h->n;
    gia = h->c.len;
    rc = chat_turno(h, b, len, 64u, zitto, NULL, &e, err, sizeof(err));
    verdetto("C6 messaggio che non entra: rifiutato, storia intatta",
             !(rc == 1 && h->n == da && h->c.len == gia &&
               strstr(err, "piena") != NULL && da + 64u + len > h->c.cap), 1);
    rss = picco_rss();
    printf("  %s C6 picco RSS: %.1f MiB (soglia %.1f, 1,5x i pesi)\n",
           rss > 0.0 && rss <= limite ? "[OK]     " : "[FALLITO]",
           rss / 1048576.0, limite / 1048576.0);
    rossi += !(rss > 0.0 && rss <= limite);
    free(b);
}

int main(int argc, char **argv)
{
    char err[512], conf[1024], pesi[1024], *b1, *b2;
    jm_arena ar = {NULL};
    jm_val *in, *rif;
    tokenizer *t;
    fw_model m;
    chat h;
    size_t quante = (size_t)-1;
    int solo_piena = argc == 5 && strcmp(argv[4], "--piena") == 0;

    if (argc != 4 && argc != 5) {
        fprintf(stderr, "uso: %s DIR chat.json chat_riferimento.json [N | --piena]\n",
                argv[0]);
        return 2;
    }
    if (argc == 5 && !solo_piena) {
        quante = (size_t)strtoul(argv[4], NULL, 10);
    }
    in = leggi(argv[2], &ar, &b1);
    rif = leggi(argv[3], &ar, &b2);
    snprintf(conf, sizeof(conf), "%s/config.json", argv[1]);
    snprintf(pesi, sizeof(pesi), "%s/model.safetensors", argv[1]);
    t = tok_carica(argv[1], err, sizeof(err));
    deve(t == NULL, err);
    deve(fw_model_load(conf, pesi, &m, err, sizeof(err)), err);
    deve(chat_apri(&h, &m, t, argv[1], CONTESTO, err, sizeof(err)), err);
    if (solo_piena) {
        piena(&h);
    } else {
        formato(&h, campo(in, "formato", JM_ARR), campo(rif, "formato", JM_ARR));
        ostili(&h, campo(in, "ostili", JM_ARR));
        conversazioni(&h, campo(in, "chat", JM_ARR), rif, quante);
    }
    chat_chiudi(&h);
    fw_model_unload(&m);
    tok_libera(t);
    jm_arena_free(&ar);
    free(b1);
    free(b2);
    printf("ESITO chat: %s\n", rossi ? "ROSSO" : "VERDE");
    return rossi != 0;
}
