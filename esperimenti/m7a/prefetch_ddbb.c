/* prefetch_ddbb: il braccio "prefetch di oggi" di M7a, eseguito davvero.
 *
 * Compila col prefetch.c di ddbb, che qui non e' copiato: wwrr e ddbb restano
 * due progetti separati e l'esperimento dichiara la versione usata.
 *   gcc -std=gnu11 -O2 -I DDBB -o prefetch_ddbb prefetch_ddbb.c \
 *       DDBB/prefetch.c DDBB/json.c DDBB/motore.c -lm
 *
 * Ingresso: NOTE (chiave TAB byte del valore) e DOMANDE (una per riga).
 * Uscita: per ogni domanda le chiavi proposte, al massimo 4, separate da TAB.
 * Il prefetch guarda solo le chiavi: e' il suo contratto [P10].
 * EXIT 0 ok, 1 errore. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "prefetch.h"

enum { NOTE_MAX = 4096, RIGA_MAX = 4096 };

static char *copia(const char *s, size_t n)
{
    char *p = malloc(n + 1);
    if (p) {
        memcpy(p, s, n);
        p[n] = '\0';
    }
    return p;
}

int main(int argc, char **argv)
{
    static motore_risposta_t note[NOTE_MAX];
    static char riga[RIGA_MAX];
    size_t n = 0;
    if (argc != 3) {
        fprintf(stderr, "uso: prefetch_ddbb NOTE DOMANDE\n");
        return 1;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) {
        fprintf(stderr, "non apro %s\n", argv[1]);
        return 1;
    }
    while (fgets(riga, sizeof riga, f)) {
        char *tab = strchr(riga, '\t');
        if (!tab || n == NOTE_MAX) {
            fprintf(stderr, "nota malformata o troppe note\n");
            return 1;
        }
        size_t k = (size_t)(tab - riga);
        char *chiave = copia(riga, k);
        if (!chiave)
            return 1;
        note[n].chiave = (const uint8_t *)chiave;
        note[n].chiave_len = (uint32_t)k;
        note[n].valore_len = (uint32_t)strtoul(tab + 1, NULL, 10);
        note[n].confidenza = 1.0;
        n++;
    }
    fclose(f);
    f = fopen(argv[2], "rb");
    if (!f) {
        fprintf(stderr, "non apro %s\n", argv[2]);
        return 1;
    }
    while (fgets(riga, sizeof riga, f)) {
        prefetch_predizione_t p[PREFETCH_PREDIZIONI_MAX];
        size_t lungo = strcspn(riga, "\r\n");
        size_t q = prefetch_predici_da_chiavi(note, n, riga, lungo, p,
                                              PREFETCH_PREDIZIONI_MAX);
        for (size_t i = 0; i < q; i++)
            printf("%s%.*s", i ? "\t" : "", (int)p[i].chiave_len, p[i].chiave);
        putchar('\n');
    }
    fclose(f);
    for (size_t i = 0; i < n; i++)
        free((void *)note[i].chiave);
    return 0;
}
