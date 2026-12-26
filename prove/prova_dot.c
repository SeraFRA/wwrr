/*
 * prova_dot.c — gate V2 di M4 (docs/M4.md): fw_dot da solo.
 *
 * Per ogni lunghezza da 1 a 100, e per le lunghezze vere del modello,
 * confronta fw_dot con la somma in double. Soglia: errore assoluto <=
 * 1e-5 x somma dei valori assoluti dei prodotti. Oltre la fine dei vettori
 * ci sono valori enormi: leggere un elemento di troppo fa fallire il gate.
 *
 * Dati da un generatore a seme fisso (stessi numeri a ogni run).
 * EXIT 0 solo se tutto verde, 1 altrimenti.
 */

#include "../src/dot.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>

#define V2_SOGLIA 1e-5
#define V2_RIPETIZIONI 20u
#define N_MAX 1024u
#define GUARDIA 64u

static uint32_t stato = 20261226u;

/* xorshift32: valori in [-1, 1) */
static float caso(void)
{
    stato ^= stato << 13;
    stato ^= stato >> 17;
    stato ^= stato << 5;
    return (float)((double)stato / 2147483648.0 - 1.0);
}

static int prova(size_t n, double *peggiore)
{
    static float a[N_MAX + GUARDIA], b[N_MAX + GUARDIA];
    unsigned r;
    int rossi = 0;

    for (r = 0; r < V2_RIPETIZIONI; r++) {
        double giusto = 0.0, scala = 0.0, rel;
        size_t k;
        for (k = 0; k < N_MAX + GUARDIA; k++) {
            a[k] = k < n ? caso() : 1e15f;
            b[k] = k < n ? caso() : 1e15f;
        }
        for (k = 0; k < n; k++) {
            double t = (double)a[k] * (double)b[k];
            giusto += t;
            scala += fabs(t);
        }
        rel = fabs((double)fw_dot(a, b, n) - giusto) / scala;
        if (rel > *peggiore) {
            *peggiore = rel;
        }
        if (!(rel <= V2_SOGLIA)) {
            rossi++;
        }
    }
    if (rossi > 0) {
        printf("  [FALLITO] n=%u: %d prove su %u oltre soglia\n",
               (unsigned)n, rossi, V2_RIPETIZIONI);
    }
    return rossi > 0;
}

int main(void)
{
    static const size_t vere[] = {128u, 768u, 896u, 1024u};
    double peggiore = 0.0;
    int falliti = 0;
    size_t i;

    for (i = 1u; i <= 100u; i++) {
        falliti += prova(i, &peggiore);
    }
    for (i = 0; i < sizeof(vere) / sizeof(vere[0]); i++) {
        falliti += prova(vere[i], &peggiore);
    }
    printf("  errore relativo peggiore: %.3g (soglia <= %g)\n", peggiore,
           V2_SOGLIA);
    printf("ESITO V2: %s (%d lunghezze fallite su 104)\n",
           falliti > 0 ? "ROSSO" : "VERDE", falliti);
    return falliti > 0;
}
