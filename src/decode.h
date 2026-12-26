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
 *   - richiede n_prompt >= 1 e n_prompt+n_tokens <= c->cap (rifiuto ad
 *     alta voce altrimenti); un prompt oltre c->ws_chunk si legge a pezzi;
 *   - i tempi vengono da clock(): tempo REALE su Windows (la CRT Microsoft
 *     non segue l'ISO C), tempo di CPU su Linux. t_prefill_s copre il
 *     solo prefill del prompt; t_decode_s copre la fase di decoding,
 *     dal fine prefill all'emissione del token N (N argmax +
 *     (N-1) forward di un token). ENTRAMBI riportati, come chiede
 *     docs/M3.md per S3.
 *
 * dec_flusso (M5) e' lo stesso ciclo, ma consegna ogni token appena scelto
 * e si ferma se chi chiama lo chiede. dec_greedy la usa: un solo ciclo.
 * dec_continua (M6) e' quel ciclo: NON svuota la cache, legge i token nuovi
 * dopo quelli gia' in cache e genera. Serve alla chat.
 *
 * Limiti dichiarati: lavora su id, il testo lo traduce tokenizer.h; solo
 * greedy; single-thread.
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

/* Riceve un token appena scelto. Un ritorno diverso da 0 ferma la
 * generazione: quel token non passa piu' dal modello. */
typedef int (*dec_emetti)(void *ctx, int64_t id);

/* Corregge i logits prima della scelta del token (es. penalita'). */
typedef void (*dec_filtro)(void *ctx, float *logits, size_t n);

/* Continua dalla cache com'e': legge `nuovi`, poi genera al massimo n_tokens
 * token. `filtro` puo' essere NULL; filtro ed emetti ricevono lo stesso ctx.
 * L'ultimo token consegnato a emetti NON e' in cache. */
int dec_continua(fw_model *m, fw_kvcache *c, const int64_t *nuovi, size_t n_nuovi,
                 size_t n_tokens, dec_filtro filtro, dec_emetti emetti, void *ctx,
                 dec_times *tm, char *err, size_t errcap);

/* Come dec_greedy, ma al massimo n_tokens token, consegnati a `emetti`. */
int dec_flusso(fw_model *m, fw_kvcache *c, const int64_t *prompt, size_t n_prompt,
               size_t n_tokens, dec_emetti emetti, void *ctx, dec_times *tm,
               char *err, size_t errcap);

/* Generazione greedy di esattamente n_tokens token dal prompt.
 * out[0..n_tokens) riceve gli id generati; tm viene compilato con i
 * tempi (deve essere valido). Ritorna 0 ok, -1 con err compilato. */
int dec_greedy(fw_model *m, fw_kvcache *c, const int64_t *prompt, size_t n_prompt,
               size_t n_tokens, int64_t *out, dec_times *tm,
               char *err, size_t errcap);

#endif /* WWRR_DECODE_H */
