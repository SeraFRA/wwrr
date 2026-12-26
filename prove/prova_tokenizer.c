/*
 * prova_tokenizer.c — gate V2-V6 di M5 (docs/M5.md).
 *
 * I casi li scrive strumenti/riferimento_tokenizer.py col tokenizer di
 * riferimento. Per ogni caso:
 *   V2/V3  id identici al riferimento;
 *   V4     i byte dei token, in fila, sono il testo in forma NFC;
 *   V5     gli intervalli coprono il testo originale, in ordine e senza
 *          buchi; se il testo e' gia' NFC ogni intervallo contiene
 *          esattamente i byte del suo token;
 *   flusso il testo stampato token per token e' sempre UTF-8 completo e alla
 *          fine e' uguale a quello decodificato dal riferimento.
 * Poi V6 (tempi, da clock()) e i rifiuti (UTF-8 non valido).
 *
 * Uso: prova_tokenizer DIR_MODELLO caso.bin [caso.bin ...]
 * EXIT 0 tutto verde, 1 un gate rosso, 2 errore di uso o di lettura.
 */

#include "../src/json_min.h"
#include "../src/tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define V6_SECONDI 1.0
#define MOSTRA_MAX 5

enum { G_ID, G_RITORNO, G_POSIZIONI, G_FLUSSO, G_N };
static const char *const NOMI[G_N] = {
    "id identici al riferimento", "ritorno al testo NFC", "posizioni",
    "flusso stampabile"};

typedef struct {
    const unsigned char *b;
    size_t len, p;
} cursore;

static uint32_t u32(cursore *c)
{
    const unsigned char *q = c->b + c->p;
    if (c->len - c->p < 4u) {
        fprintf(stderr, "file dei casi troncato\n");
        exit(2);
    }
    c->p += 4u;
    return (uint32_t)q[0] | (uint32_t)q[1] << 8 | (uint32_t)q[2] << 16 |
           (uint32_t)q[3] << 24;
}

static const unsigned char *blocco(cursore *c, size_t larghezza, size_t *n)
{
    const unsigned char *q;
    *n = u32(c);
    q = c->b + c->p;
    if ((c->len - c->p) / larghezza < *n) {
        fprintf(stderr, "file dei casi troncato\n");
        exit(2);
    }
    c->p += *n * larghezza;
    return q;
}

/* 1 se b[0..n) finisce su un confine di carattere (b e' UTF-8 sano). */
static int completo(const char *b, size_t n)
{
    size_t k = 0u, serve;
    unsigned char c;
    if (n == 0u) {
        return 1;
    }
    while (k < 4u && k + 1u < n && ((unsigned char)b[n - 1u - k] & 0xC0u) == 0x80u) {
        k++;
    }
    c = (unsigned char)b[n - 1u - k];
    serve = c < 0x80u ? 0u : c < 0xE0u ? 1u : c < 0xF0u ? 2u : 3u;
    return k == serve;
}

static int posizioni_ok(const tokenizer *t, const tok_lista *l,
                        const unsigned char *testo, size_t len, int gia_nfc)
{
    size_t i, coperto = 0u, prima = 0u;
    for (i = 0; i < l->n; i++) {
        size_t da = l->inizio[i], a = l->fine[i], n;
        const unsigned char *b = tok_byte(t, l->id[i], &n);
        if (da >= a || a > len || da > coperto || da < prima || a < coperto) {
            return 0;
        }
        if (gia_nfc && (da != coperto || a - da != n ||
                        memcmp(testo + da, b, n) != 0)) {
            return 0;
        }
        prima = da;
        coperto = a;
    }
    return coperto == len;
}

static void prova_file(const tokenizer *t, const char *path, long rossi[G_N])
{
    char err[256];
    size_t len, casi = 0u, cap = 0u;
    char *b = jm_slurp(path, &len, err, sizeof(err)), *out = NULL;
    cursore c;
    long miei[G_N] = {0};
    int mostrati = 0, g;

    if (b == NULL) {
        fprintf(stderr, "%s\n", err);
        exit(2);
    }
    c.b = (const unsigned char *)b;
    c.len = len;
    c.p = 0u;
    while (c.p < c.len) {
        unsigned opzioni = u32(&c);
        size_t nt, ni, nd, nn, i, scritto = 0u, tot = 0u;
        const unsigned char *testo = blocco(&c, 1u, &nt);
        const unsigned char *ids = blocco(&c, 4u, &ni);
        const unsigned char *dec = blocco(&c, 1u, &nd);
        const unsigned char *norm = blocco(&c, 1u, &nn);
        tok_lista l = {NULL, NULL, NULL, 0u, 0u};
        tok_flusso f = {{0}, 0u};
        int ok[G_N] = {1, 1, 1, 1};

        casi++;
        if (tok_codifica(t, (const char *)testo, nt, opzioni, &l, err,
                         sizeof(err)) != 0) {
            printf("  caso %lu: %s\n", (unsigned long)casi, err);
            miei[G_ID]++;
            tok_lista_libera(&l);
            continue;
        }
        ok[G_ID] = l.n == ni;
        for (i = 0; ok[G_ID] && i < ni; i++) {
            cursore q = {ids, 4u * ni, 4u * i};
            ok[G_ID] = l.id[i] == (int64_t)u32(&q);
        }
        if (3u * (nn + 8u) > cap) {
            cap = 6u * (nn + 8u);
            out = (char *)realloc(out, cap);
            if (out == NULL) {
                exit(2);
            }
        }
        for (i = 0; i < l.n; i++) {
            size_t n;
            const unsigned char *x = tok_byte(t, l.id[i], &n);
            /* con i token speciali NFC vale tratto per tratto: si salta */
            if (opzioni == 0u && (n > nn - tot || memcmp(norm + tot, x, n) != 0)) {
                ok[G_RITORNO] = 0;
                break;
            }
            tot += n;
            scritto += tok_flusso_aggiungi(&f, x, n, out + scritto);
            ok[G_FLUSSO] &= completo(out, scritto);
        }
        scritto += tok_flusso_chiudi(&f, out + scritto);
        ok[G_RITORNO] &= opzioni != 0u || tot == nn;
        ok[G_FLUSSO] &= scritto == nd && memcmp(out, dec, nd) == 0;
        ok[G_POSIZIONI] = posizioni_ok(
            t, &l, testo, nt, opzioni == 0u && nt == nn &&
            memcmp(testo, norm, nt) == 0);
        for (g = 0; g < G_N; g++) {
            miei[g] += !ok[g];
            if (!ok[g] && mostrati < MOSTRA_MAX) {
                mostrati++;
                printf("  [FALLITO] caso %lu, %s:", (unsigned long)casi, NOMI[g]);
                for (i = 0; i < nt && i < 40u; i++) {
                    printf(" %02X", testo[i]);
                }
                printf("\n");
            }
        }
        tok_lista_libera(&l);
    }
    printf("%s: %lu casi\n", path, (unsigned long)casi);
    for (g = 0; g < G_N; g++) {
        printf("  %s %s: %ld diversi\n", miei[g] ? "[FALLITO]" : "[OK]     ",
               NOMI[g], miei[g]);
        rossi[g] += miei[g];
    }
    if (casi == 0u) {
        printf("  [FALLITO] nessun caso nel file\n");
        rossi[G_ID]++;
    }
    free(out);
    free(b);
}

/* V6: codifica `len` byte ripetendo `pezzo`. */
static int tempo(const tokenizer *t, const char *pezzo, size_t len,
                 const char *cosa)
{
    char *b = (char *)malloc(len), err[256];
    size_t np = strlen(pezzo), i;
    tok_lista l = {NULL, NULL, NULL, 0u, 0u};
    clock_t t0;
    double s;
    int ok;
    if (b == NULL) {
        exit(2);
    }
    len -= len % np; /* mai un carattere tagliato in fondo */
    for (i = 0; i < len; i++) {
        b[i] = pezzo[i % np];
    }
    t0 = clock();
    ok = tok_codifica(t, b, len, 0u, &l, err, sizeof(err)) == 0;
    s = (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
    ok = ok && s <= V6_SECONDI;
    printf("  %s V6 %s: %.3f s (soglia %.1f), %lu token\n",
           ok ? "[OK]     " : "[FALLITO]", cosa, s, V6_SECONDI,
           (unsigned long)l.n);
    tok_lista_libera(&l);
    free(b);
    return !ok;
}

static int rifiuta(const tokenizer *t, const char *b, size_t n, const char *dove)
{
    char err[256];
    tok_lista l = {NULL, NULL, NULL, 0u, 0u};
    int ok = tok_codifica(t, b, n, 0u, &l, err, sizeof(err)) != 0 &&
             strstr(err, dove) != NULL;
    if (!ok) {
        printf("  [FALLITO] UTF-8 non valido accettato (atteso «%s»)\n", dove);
    }
    tok_lista_libera(&l);
    return !ok;
}

int main(int argc, char **argv)
{
    char err[256];
    tokenizer *t;
    long rossi[G_N] = {0}, tot = 0;
    clock_t t0;
    int i;

    if (argc < 3) {
        fprintf(stderr, "uso: %s DIR_MODELLO caso.bin [caso.bin ...]\n", argv[0]);
        return 2;
    }
    t0 = clock();
    t = tok_carica(argv[1], err, sizeof(err));
    if (t == NULL) {
        fprintf(stderr, "CARICAMENTO FALLITO: %s\n", err);
        return 2;
    }
    printf("vocabolario caricato in %.3f s\n",
           (double)(clock() - t0) / (double)CLOCKS_PER_SEC);
    for (i = 2; i < argc; i++) {
        prova_file(t, argv[i], rossi);
    }
    for (i = 0; i < G_N; i++) {
        tot += rossi[i];
    }
    tot += tempo(t, "Perch\xC3\xA9 no? Il 26 dicembre, print(x) \xF0\x9F\x98\x80.\n",
                 1u << 20, "1 MB di testo");
    tot += tempo(t, "a", 100000u, "una parola da 100 KB");
    tot += tempo(t, "\xCC\x81\xCC\xA3", 100000u, "100 KB di accenti");
    tot += rifiuta(t, "ab\xFF", 3u, "byte 2");
    tot += rifiuta(t, "\xC3", 1u, "byte 0");
    tot += rifiuta(t, "a\xC0\x80", 3u, "byte 1");
    tot += rifiuta(t, "\xED\xA0\x80", 3u, "byte 0");
    tot += rifiuta(t, "\xF4\x90\x80\x80", 4u, "byte 0");
    tok_libera(t);
    printf("ESITO tokenizer: %s\n", tot ? "ROSSO" : "VERDE");
    return tot != 0;
}
