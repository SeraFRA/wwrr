/*
 * decode.c — decodatore greedy di wwrr (M3, docs/M3.md).
 * Contratto e limiti dichiarati in testa a decode.h.
 * C11 puro, solo stdlib. Nessuna allocazione per token.
 */

#include "decode.h"

#include <stdio.h>
#include <time.h>

int dec_continua(fw_model *m, fw_kvcache *c, const int64_t *nuovi, size_t n_nuovi,
                 size_t n_tokens, dec_filtro filtro, dec_emetti emetti, void *ctx,
                 dec_times *tm, char *err, size_t errcap)
{
    const fw_config *cfg = &m->cfg;
    size_t V = (size_t)cfg->vocab_size;
    size_t t, k, fatti;
    float *ws0;
    clock_t t0, t1, t2;

    if (errcap > 0u) {
        err[0] = '\0';
    }
    if (c->k == NULL || c->v == NULL || c->ws == NULL || c->logits == NULL) {
        snprintf(err, errcap, "cache non inizializzata (fw_kvcache_init mancante)");
        return -1;
    }
    if (emetti == NULL || tm == NULL) {
        snprintf(err, errcap, "decodifica: emetti e tm devono essere validi");
        return -1;
    }
    if (n_nuovi == 0u || n_tokens == 0u) {
        snprintf(err, errcap, "decodifica: n_nuovi=%llu n_tokens=%llu, servono >= 1",
                 (unsigned long long)n_nuovi, (unsigned long long)n_tokens);
        return -1;
    }
    if (n_nuovi > c->cap - c->len || n_tokens > c->cap - c->len - n_nuovi) {
        snprintf(err, errcap,
                 "decodifica: %llu in cache + %llu nuovi + %llu token oltre cap=%llu",
                 (unsigned long long)c->len, (unsigned long long)n_nuovi,
                 (unsigned long long)n_tokens, (unsigned long long)c->cap);
        return -1;
    }
    ws0 = c->ws;

    /* prefill: riempie la cache K/V, a pezzi di ws_chunk posizioni */
    t0 = clock();
    for (fatti = 0u; fatti < n_nuovi; fatti += k) {
        k = n_nuovi - fatti < c->ws_chunk ? n_nuovi - fatti : c->ws_chunk;
        if (fw_forward_cached(m, c, nuovi + fatti, k, c->logits, err, errcap) != 0) {
            return -1;
        }
    }
    t1 = clock();
    if (c->ws != ws0) {
        snprintf(err, errcap,
                 "workspace riallocato durante il prefill: invariante rotta");
        return -1;
    }
    tm->t_prefill_s = (double)(t1 - t0) / (double)CLOCKS_PER_SEC;
    tm->n_prefill = n_nuovi;
    tm->n_forward_decode = 0u;

    /* fase di decoding: N argmax + (N-1) forward di un token, riusando
     * la cache. Dal fine prefill (t1) all'emissione del token N (t2). */
    for (t = 0; t < n_tokens; t++) {
        /* argmax: pari merito esatto -> id piu' basso (confronto stretto) */
        size_t best = 0u;
        float bv;
        if (filtro != NULL) {
            filtro(ctx, c->logits, V);
        }
        bv = c->logits[0];
        for (k = 1u; k < V; k++) {
            if (c->logits[k] > bv) {
                bv = c->logits[k];
                best = k;
            }
        }
        if (emetti(ctx, (int64_t)best) != 0) {
            break; /* chi chiama ha detto basta */
        }
        if (t + 1u < n_tokens) {
            int64_t tok = (int64_t)best;
            if (fw_forward_cached(m, c, &tok, 1u, c->logits, err, errcap) != 0) {
                return -1;
            }
            tm->n_forward_decode++;
            if (c->ws != ws0) {
                snprintf(err, errcap,
                         "workspace riallocato durante il decoding (passo %llu): "
                         "invariante rotta", (unsigned long long)t);
                return -1;
            }
        }
    }
    t2 = clock();
    tm->t_decode_s = (double)(t2 - t1) / (double)CLOCKS_PER_SEC;
    return 0;
}

int dec_flusso(fw_model *m, fw_kvcache *c, const int64_t *prompt, size_t n_prompt,
               size_t n_tokens, dec_emetti emetti, void *ctx, dec_times *tm,
               char *err, size_t errcap)
{
    /* INVARIANTE atomica: ogni generazione riparte da cache vuota.
     * Lo stato si invalida qui, in un solo punto, prima di qualsiasi
     * lavoro (morte atomica). */
    c->len = 0u;
    return dec_continua(m, c, prompt, n_prompt, n_tokens, NULL, emetti, ctx, tm,
                        err, errcap);
}

typedef struct {
    int64_t *out;
    size_t n;
} dec_raccolta;

static int raccogli(void *ctx, int64_t id)
{
    dec_raccolta *r = (dec_raccolta *)ctx;
    r->out[r->n++] = id;
    return 0;
}

int dec_greedy(fw_model *m, fw_kvcache *c, const int64_t *prompt, size_t n_prompt,
               size_t n_tokens, int64_t *out, dec_times *tm,
               char *err, size_t errcap)
{
    dec_raccolta r = {out, 0u};
    if (out == NULL) {
        snprintf(err, errcap, "dec_greedy: out deve essere valido");
        return -1;
    }
    return dec_flusso(m, c, prompt, n_prompt, n_tokens, raccogli, &r, tm,
                      err, errcap);
}
