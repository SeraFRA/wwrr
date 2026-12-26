/*
 * prova_json.c — gate V1 di M5 (docs/M5.md): lettore JSON.
 * Memoria lineare, escape \u corretti, rifiuti ad alta voce.
 * EXIT 0 solo se tutto verde, 1 altrimenti.
 */

#include "../src/json_min.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define V1_MAX_BYTE (8u * 1024u * 1024u)
#define V1_MAX_CRESCITA 2.5

static int rossi = 0;

static void check(int ok, const char *cosa)
{
    printf("  %s %s\n", ok ? "[OK]     " : "[FALLITO]", cosa);
    rossi += !ok;
}

/* Byte di arena per un oggetto con n chiavi. */
static size_t arena_per(int n)
{
    char *b = (char *)malloc((size_t)n * 24u + 3u);
    size_t len = 0u, tot = 0u;
    char err[128];
    jm_arena ar = {NULL};
    jm_ablock *q;
    int i;

    if (b == NULL) {
        exit(2);
    }
    b[len++] = '{';
    for (i = 0; i < n; i++) {
        len += (size_t)sprintf(b + len, "%s\"tok%d\":%d", i ? "," : "", i, i);
    }
    b[len++] = '}';
    if (jm_parse(b, len, &ar, err, sizeof(err)) == NULL) {
        printf("  errore: %s\n", err);
        exit(1);
    }
    for (q = ar.head; q != NULL; q = q->next) {
        tot += q->cap;
    }
    jm_arena_free(&ar);
    free(b);
    return tot;
}

/* atteso NULL = il documento deve essere rifiutato */
static void stringa(const char *doc, const char *atteso, const char *cosa)
{
    jm_arena ar = {NULL};
    char err[128];
    jm_val *v = jm_parse(doc, strlen(doc), &ar, err, sizeof(err));
    if (atteso == NULL) {
        check(v == NULL && err[0] != '\0', cosa);
    } else {
        check(v != NULL && v->type == JM_STR && strcmp(v->str, atteso) == 0, cosa);
    }
    jm_arena_free(&ar);
}

int main(void)
{
    size_t a = arena_per(16000), b = arena_per(32000);
    printf("  arena: %lu byte per 16000 chiavi, %lu per 32000\n",
           (unsigned long)a, (unsigned long)b);
    check(a <= V1_MAX_BYTE, "16000 chiavi in <= 8 MB");
    check((double)b <= V1_MAX_CRESCITA * (double)a, "raddoppio <= 2,5 volte");
    stringa("\"\\u0120the\"", "\xC4\xA0the", "\\u a due byte");
    stringa("\"\\u20ac\"", "\xE2\x82\xAC", "\\u a tre byte");
    stringa("\"\\ud83d\\ude00!\"", "\xF0\x9F\x98\x80!", "coppia surrogata");
    stringa("\"a\\\\\\\"b\"", "a\\\"b", "barra e virgoletta");
    stringa("\"\\ud83d\"", NULL, "surrogato alto spaiato: rifiuto");
    stringa("\"\\ud83d\\u0041\"", NULL, "surrogato alto + lettera: rifiuto");
    stringa("\"\\ude00\"", NULL, "surrogato basso spaiato: rifiuto");
    stringa("\"\\u0000\"", NULL, "\\u0000: rifiuto");
    stringa("\"abc\\", NULL, "barra in fondo: rifiuto");
    stringa("\"abc", NULL, "stringa aperta: rifiuto");
    stringa("01", NULL, "zero iniziale: rifiuto");
    printf("ESITO V1: %s\n", rossi ? "ROSSO" : "VERDE");
    return rossi != 0;
}
