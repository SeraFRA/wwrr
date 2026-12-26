/*
 * wwrr.c — il programma: testo in ingresso, continuazione in uscita (M5).
 *
 * Mette insieme tokenizer.c e il motore, che tra loro non si conoscono.
 * Su stdout va solo il testo generato, man mano e mai a mezzo carattere;
 * errori e --id vanno su stderr.
 *
 * LIMITI DICHIARATI: solo greedy; il prompt non viene ristampato; il modello
 * di oggi e' quello BASE, continua un testo e non conversa; su Windows il
 * percorso di -m deve essere ASCII.
 *
 * EXIT 0 ok, 1 errore del motore o dei file, 2 uso sbagliato.
 */

#include "decode.h"
#include "forward.h"
#include "json_min.h"
#include "tokenizer.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
/* Solo il programma parla col sistema: su Windows gli argomenti di main non
 * sono UTF-8 e stdout riscrive gli a capo. Motore e tokenizer restano C11. */
#include <windows.h>
#include <shellapi.h>
#include <fcntl.h>
#include <io.h>

static char **argomenti(int *argc, char **argv)
{
    wchar_t **w = CommandLineToArgvW(GetCommandLineW(), argc);
    char **u;
    int i;
    (void)argv;
    if (w == NULL || (u = (char **)calloc((size_t)*argc + 1u, sizeof(*u))) == NULL) {
        return NULL;
    }
    for (i = 0; i < *argc; i++) {
        int n = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, w[i], -1,
                                    NULL, 0, NULL, NULL);
        if (n <= 0 || (u[i] = (char *)malloc((size_t)n)) == NULL ||
            WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, w[i], -1, u[i],
                                n, NULL, NULL) != n) {
            return NULL;
        }
    }
    LocalFree(w);
    _setmode(_fileno(stdout), _O_BINARY);
    SetConsoleOutputCP(CP_UTF8);
    return u;
}
#else
static char **argomenti(int *argc, char **argv)
{
    (void)argc;
    return argv;
}
#endif

static const char USO[] =
    "uso: wwrr [opzioni] \"testo da continuare\"\n"
    "  -m DIR         cartella del modello (default: weights)\n"
    "  -n N           al massimo N token (default: 128)\n"
    "  --id           scrive su stderr gli id del prompt e dei token generati\n"
    "  --ignora-fine  non si ferma al token di fine testo\n"
    "  --speciali     riconosce nel testo i token speciali, come <|im_end|>\n"
    "  --             da qui in poi e' testo, anche se comincia con -\n";

typedef struct {
    const tokenizer *t;
    tok_flusso f;
    char *out;       /* basta per il token piu' lungo visto finora */
    size_t cap;
    int64_t fine;    /* -1: nessun token di fine */
    int mostra_id;
    const char *errore;
    int64_t id_errore;
} uscita;

static int stampa(const char *b, size_t n)
{
    return (n > 0u && fwrite(b, 1u, n, stdout) != n) || fflush(stdout) != 0;
}

static int emetti(void *ctx, int64_t id)
{
    uscita *u = (uscita *)ctx;
    const unsigned char *b;
    size_t n;

    if (u->mostra_id) {
        fprintf(stderr, " %lld", (long long)id);
    }
    if (id == u->fine) {
        return 1;
    }
    b = tok_byte(u->t, id, &n);
    if (b == NULL) {
        u->errore = "il modello ha scelto un token che il vocabolario non ha";
        u->id_errore = id;
        return 1;
    }
    if (3u * (n + 4u) > u->cap) {
        char *p = (char *)realloc(u->out, 3u * (n + 4u));
        if (p == NULL) {
            u->errore = "memoria esaurita";
            u->id_errore = id;
            return 1;
        }
        u->out = p;
        u->cap = 3u * (n + 4u);
    }
    if (stampa(u->out, tok_flusso_aggiungi(&u->f, b, n, u->out))) {
        u->errore = "scrittura su stdout fallita";
        u->id_errore = id;
        return 1;
    }
    return 0;
}

/* Token di fine testo da config.json. Ritorna 0 ok, -1 con err compilato. */
static int leggi_fine(const char *path, int64_t *fine, char *err, size_t errcap)
{
    jm_arena ar = {NULL};
    size_t len;
    char *b = jm_slurp(path, &len, err, errcap);
    jm_val *r, *v;
    int rc = -1;

    if (b == NULL) {
        return -1;
    }
    r = jm_parse(b, len, &ar, err, errcap);
    if (r != NULL) {
        v = jm_obj_get(r, "eos_token_id");
        if (v != NULL && v->type == JM_NUM && v->is_int) {
            *fine = v->inum;
            rc = 0;
        } else {
            snprintf(err, errcap, "config.json: eos_token_id mancante o non intero");
        }
    }
    jm_arena_free(&ar);
    free(b);
    return rc;
}

static int genera(const char *dir, const char *testo, size_t n_max,
                  unsigned opzioni, int ignora_fine, int mostra_id)
{
    char err[512] = "", conf[1024], pesi[1024];
    tok_lista l = {NULL, NULL, NULL, 0u, 0u};
    tokenizer *t = NULL;
    fw_model m;
    fw_kvcache c;
    dec_times tm;
    uscita u;
    size_t i;
    int con_modello = 0, con_cache = 0, rc = 1;

    memset(&m, 0, sizeof(m));
    memset(&c, 0, sizeof(c));
    memset(&u, 0, sizeof(u));
    if ((size_t)snprintf(conf, sizeof(conf), "%s/config.json", dir) >= sizeof(conf) ||
        (size_t)snprintf(pesi, sizeof(pesi), "%s/model.safetensors", dir) >=
            sizeof(pesi)) {
        snprintf(err, sizeof(err), "percorso troppo lungo");
        goto fine;
    }
    /* prima il testo: un prompt sbagliato non deve costare 1 GB di pesi */
    t = tok_carica(dir, err, sizeof(err));
    if (t == NULL || leggi_fine(conf, &u.fine, err, sizeof(err)) != 0 ||
        tok_codifica(t, testo, strlen(testo), opzioni, &l, err, sizeof(err)) != 0) {
        goto fine;
    }
    if (fw_model_load(conf, pesi, &m, err, sizeof(err)) != 0) {
        goto fine;
    }
    con_modello = 1;
    if (n_max > m.cfg.max_position_embeddings ||
        l.n > m.cfg.max_position_embeddings - n_max) {
        snprintf(err, sizeof(err), "%llu token di testo + %llu da generare: il "
                 "modello arriva a %llu", (unsigned long long)l.n,
                 (unsigned long long)n_max,
                 (unsigned long long)m.cfg.max_position_embeddings);
        goto fine;
    }
    if (fw_kvcache_init(&m, l.n + n_max, l.n, &c, err, sizeof(err)) != 0) {
        goto fine;
    }
    con_cache = 1;
    u.t = t;
    u.mostra_id = mostra_id;
    if (ignora_fine) {
        u.fine = -1;
    }
    if (mostra_id) {
        fprintf(stderr, "prompt:");
        for (i = 0; i < l.n; i++) {
            fprintf(stderr, " %lld", (long long)l.id[i]);
        }
        fprintf(stderr, "\ngenerati:");
    }
    rc = dec_flusso(&m, &c, l.id, l.n, n_max, emetti, &u, &tm, err,
                    sizeof(err)) != 0;
    if (mostra_id) {
        fprintf(stderr, "\n");
    }
    if (rc == 0 && u.errore != NULL) {
        snprintf(err, sizeof(err), "%s (id %lld)", u.errore,
                 (long long)u.id_errore);
        rc = 1;
    }
    if (rc == 0) {
        char coda[8];
        if (stampa(coda, tok_flusso_chiudi(&u.f, coda))) {
            snprintf(err, sizeof(err), "scrittura su stdout fallita");
            rc = 1;
        }
    }
fine:
    if (rc != 0) {
        fprintf(stderr, "wwrr: %s\n", err);
    }
    free(u.out);
    if (con_cache) {
        fw_kvcache_free(&c);
    }
    if (con_modello) {
        fw_model_unload(&m);
    }
    tok_lista_libera(&l);
    tok_libera(t);
    return rc;
}

static int uso(const char *perche)
{
    fprintf(stderr, "wwrr: %s\n%s", perche, USO);
    return 2;
}

int main(int argc, char **argv0)
{
    char **argv = argomenti(&argc, argv0);
    const char *dir = "weights", *testo = NULL;
    size_t n_max = 128u;
    unsigned opzioni = 0u;
    int ignora_fine = 0, mostra_id = 0, solo_testo = 0, i;

    if (argv == NULL) {
        return uso("argomenti non leggibili come testo Unicode");
    }
    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (solo_testo || a[0] != '-') {
            if (testo != NULL) {
                return uso("piu' di un testo: mettilo tra virgolette");
            }
            testo = a;
        } else if (strcmp(a, "--") == 0) {
            solo_testo = 1;
        } else if (strcmp(a, "-m") == 0 && i + 1 < argc) {
            dir = argv[++i];
        } else if (strcmp(a, "-n") == 0 && i + 1 < argc) {
            char *f;
            long n;
            errno = 0;
            n = strtol(argv[++i], &f, 10);
            if (errno != 0 || *f != '\0' || n < 1) {
                return uso("-n vuole un numero intero da 1 in su");
            }
            n_max = (size_t)n;
        } else if (strcmp(a, "--id") == 0) {
            mostra_id = 1;
        } else if (strcmp(a, "--ignora-fine") == 0) {
            ignora_fine = 1;
        } else if (strcmp(a, "--speciali") == 0) {
            opzioni |= TOK_SPECIALI;
        } else {
            return uso("opzione sconosciuta o incompleta");
        }
    }
    if (testo == NULL || testo[0] == '\0') {
        return uso("manca il testo");
    }
    return genera(dir, testo, n_max, opzioni, ignora_fine, mostra_id);
}
