/*
 * dot.h — prodotto scalare fp32 a corsie parallele (M4, docs/M4.md).
 *
 * PERCHE' ESISTE: il C vieta al compilatore di riordinare le somme in
 * virgola mobile, quindi «s += a[k] * b[k]» resta scalare anche a -O3.
 * Qui l'ordine lo dichiariamo noi: FW_CORSIE somme parziali indipendenti,
 * che il compilatore puo' tenere nei registri vettoriali. C11 puro: niente
 * intrinseci, niente -ffast-math, niente -march.
 *
 * ORDINE DI ACCUMULO (dichiarato, deterministico):
 *   1. la corsia z somma i prodotti con k = z, z+32, z+64, ...;
 *   2. la coda (gli n % 32 elementi finali) si somma in ordine in `s`;
 *   3. le corsie si aggiungono a `s` da 0 a 31.
 *
 * TRAPPOLA DICHIARATA: le righe di Qwen2.5-0.5B (128, 896, 4864 elementi, a
 * blocchi di 1024) sono tutte multiple di 32, quindi il modello vero non
 * esegue MAI il punto 2. Lo copre solo prove/prova_dot.c (gate V2).
 */

#ifndef WWRR_DOT_H
#define WWRR_DOT_H

#include <stddef.h>

#define FW_CORSIE 32u

static inline float fw_dot(const float *a, const float *b, size_t n)
{
    float corsia[FW_CORSIE] = {0.0f};
    float s = 0.0f;
    size_t k, z;

    for (k = 0; k + FW_CORSIE <= n; k += FW_CORSIE) {
        for (z = 0; z < FW_CORSIE; z++) {
            corsia[z] += a[k + z] * b[k + z];
        }
    }
    for (; k < n; k++) {
        s += a[k] * b[k];
    }
    for (z = 0; z < FW_CORSIE; z++) {
        s += corsia[z];
    }
    return s;
}

#endif /* WWRR_DOT_H */
