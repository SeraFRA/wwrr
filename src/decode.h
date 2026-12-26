/*
 * decode.h — decodatore greedy di wwrr (M3, docs/M3.md).
 *
 * Si affianca a forward.c (M2, gate S2 verde): riusa fw_model, la KV
 * cache fp32 e fw_forward_cached dichiarati in forward.h. C11 puro,
 * solo stdlib (+ libm via forward.c).
 *
 * CONTRATTO di dec_greedy (dichiarato qui, in testa, non in produzione):
 *   - riparte SEMPRE da cache vuota: azzera c->len all'ingresso. Una
 *     generazione non eredita mai lo stato di un'altra (invariante
 *     atomica: lo stato si invalida e si conta in un solo punto);
 *   - genera ESATTAMENTE n_tokens token: nessuno stop su EOS, nessun
 *     logits processor (perimetro greedy della slice, DESIGN sez. a);
 *   - greedy = argmax sui logits; pari merito esatto -> id piu' basso
 *     (scansione con confronto stretto, stessa regola del banco M2);
 *   - NESSUNA allocazione per token: usa solo la cache e il suo
 *     workspace; a OGNI passo verifica che c->ws non sia cambiato
 *     (rifiuto ad alta voce se l'invariante si rompe);
 *   - richiede 1 <= n_prompt <= c->ws_chunk e n_prompt+n_tokens <= c->cap
 *     (rifiuto ad alta voce altrimenti);
 *   - i tempi vengono da clock(): tempo REALE su Windows (la CRT Microsoft
 *     non segue l'ISO C), tempo di CPU su Linux. t_prefill_s copre il
 *     solo prefill del prompt; t_decode_s copre la fase di decoding,
 *     dal fine prefill all'emissione del token N (N argmax +
 *     (N-1) forward di un token). ENTRAMBI riportati, come chiede
 *     docs/M3.md per S3.
 *
 * Limiti dichiarati: nessun tokenizer C (si parte dagli input_ids della
 * fixture); solo greedy; single-thread.
 */

#ifndef WWRR_DECODE_H
#define WWRR_DECODE_H

#include "forward.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
    double t_prefill_s;       /* secondi (clock()) del prefill */
    double t_decode_s;        /* secondi (clock()) del decoding */
    size_t n_prefill;         /* token del prompt prefillati */
    size_t n_forward_decode;  /* forward di un token nella fase di decoding */
} dec_times;

/* Generazione greedy di esattamente n_tokens token dal prompt.
 * out[0..n_tokens) riceve gli id generati; tm viene compilato con i
 * tempi (deve essere valido). Ritorna 0 ok, -1 con err compilato. */
int dec_greedy(fw_model *m, fw_kvcache *c, const int64_t *prompt, size_t n_prompt,
               size_t n_tokens, int64_t *out, dec_times *tm,
               char *err, size_t errcap);

#endif /* WWRR_DECODE_H */
