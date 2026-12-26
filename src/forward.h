/*
 * forward.h — forward pass completo di wwrr (M2, gate S2).
 *
 * STRUTTURA (scelta dichiarata, come chiede il task M2):
 *   - fw_config: TUTTI gli iperparametri si leggono da weights/config.json
 *     con fw_config_load; nessun numero di architettura scritto a mano
 *     nel codice. I valori derivati (head_dim, kv_dim, gruppi GQA, scaling)
 *     si calcolano da quelli, con le stesse regole di HF transformers.
 *   - fw_model: i pesi restano in BF16 (2 byte, come il file pinnato:
 *     ~988 MB) in UN buffer letto dal loader M1; la conversione
 *     BF16->fp32 avviene A BLOCCHI dentro il matmul, in uno scratch
 *     riutilizzabile. Mai una copia fp32 integrale del modello (~2 GB:
 *     farebbe saltare S4 in M3). Pick RSS atteso ~1 GB, misurato dal banco.
 *   - fw_forward: embedding lookup -> num_hidden_layers layer transformer
 *     (RMSNorm pre-attention, attention GQA causale con RoPE, residual,
 *     RMSNorm pre-MLP, SwiGLU, residual) -> RMSNorm finale -> lm head
 *     Tied (riusa embed_tokens.weight: non esiste un tensore lm_head) ->
 *     logits sulla posizione del next token (ultima). Accumulo SEMPRE
 *     in fp32, ordine sequenziale deterministico.
 *
 * Architettura implementata: Qwen2, come la transformers 5.27.1 PINNATA
 * (verificato sulla sorgente installata del venv e con
 * strumenti/sonda_m2.py, non a memoria):
 *   - q/k/v proj CON bias (in 5.27.1 bias=True e' cablato), o_proj e MLP
 *     senza bias;
 *   - RoPE in formato HF «half-split»: inv_freq[i] = rope_theta^(-2i/head_dim)
 *     per i in [0, head_dim/2), freqs = pos * inv_freq, cos/sin calcolati
 *     su cat(freqs, freqs) (freq duplicate); q' = q*cos + rotate_half(q)*sin
 *     con rotate_half(x) = cat(-x[head_dim/2:], x[:head_dim/2]);
 *   - GQA: num_key_value_groups = num_attention_heads / num_key_value_heads;
 *     la query head h usa la kv head h / num_key_value_groups (repeat_kv
 *     di HF e' repeat_interleave: query head h -> kv head h/groups);
 *   - attention scaling = head_dim^-0.5; softmax in fp32 (max-subtraction)
 *     con masque causale (j <= p);
 *   - RMSNorm in fp32: w * (x * rsqrt(mean(x^2) + eps)) — HF upcasta a
 *     fp32, moltiplica per rsqrt, POI per il peso;
 *   - MLP SwiGLU: down_proj(silu(gate_proj(x)) * up_proj(x)),
 *     silu(x) = x * sigmoid(x);
 *   - lm head tied: logits = h @ embed_tokens.weight^T, bias assente.
 *
 * LIMITI DICHIARATI (in testa, non si scoprono in produzione):
 *   - solo pesi dtype BF16 (il file pinnato lo e' al 100%, 290/290:
 *     rifiuto ad alta voce altrimenti);
 *   - solo tie_word_embeddings=true (nessun tensore lm_head nel file);
 *   - solo model_type "qwen2", hidden_act "silu", use_sliding_window
 *     false (attention causale piena), rope_theta dal top-level del
 *     config (nessun rope_scaling / rope_type diverso da "default");
 *   - head_dim derivato = hidden_size / num_attention_heads (il config
 *     pinnato non ha la chiave «head_dim»; HF fa
 *     getattr(config, "head_dim", None) or hidden//heads: stessa regola);
 *   - host little-endian (il file pinnato e' LE): rifiuto ad alta voce
 *     su host big-endian;
 *   - position_ids = 0..seq-1, nessuna cache: M2 e' il prefill di un
 *     prompt; il decoding greedy con cache e' M3;
 *   - seq in [1, max_position_embeddings]; ogni id in [0, vocab_size);
 *   - single-thread; niente -ffast-math (cambiarebbe la numerica);
 *   - la RMSNorm finale e il lm head si calcolano SOLO sull'ultima
 *     posizione: sono position-wise, il risultato e' identico e i logits
 *     servono solo li' (risparmio dichiarato, non un'approssimazione);
 *   - cos/sin di RoPE calcolati in double e castati a fp32 (HF li
 *     calcola in fp32: differenza di pochi ulp, dichiarata);
 *   - il workspace delle attivazioni e' allocato per chiamata in M2
 *     (pochi MB); in M3 (decoding) si rivalutera' un workspace riusato.
 *
 * Il banco del gate S2 e' prove/prova_forward.c (EXIT != 0 se una soglia
 * si rompe); i mutanti fuori albero si creano con
 * strumenti/crea_mutanti_m2.py e il runner e' prove/gate_s2.sh.
 */

#ifndef WWRR_FORWARD_H
#define WWRR_FORWARD_H

#include "safetensors.h"

#include <stddef.h>
#include <stdint.h>

typedef struct {
    /* letti da config.json */
    uint64_t hidden_size;
    uint64_t num_layers;
    uint64_t num_heads;          /* query heads */
    uint64_t num_kv_heads;       /* kv heads (GQA) */
    uint64_t intermediate_size;  /* SwiGLU */
    uint64_t vocab_size;
    uint64_t max_position_embeddings;
    double rms_norm_eps;
    double rope_theta;
    int tie_word_embeddings;     /* deve essere 1 (limite dichiarato) */
    /* derivati (stesse regole di HF transformers) */
    uint64_t head_dim;           /* hidden_size / num_heads */
    uint64_t kv_dim;             /* num_kv_heads * head_dim */
    uint64_t num_kv_groups;      /* num_heads / num_kv_heads */
    double attn_scale;           /* head_dim^-0.5 */
} fw_config;

/* Carica e valida config.json. Ritorna 0 ok, -1 con err compilato. */
int fw_config_load(const char *path, fw_config *cfg, char *err, size_t errcap);

typedef struct {
    /* puntatori DENTRO weights_bf16 di fw_model (nessuna copia) */
    const uint16_t *input_layernorm;   /* [hidden] */
    const uint16_t *post_attention_layernorm; /* [hidden] */
    const uint16_t *q_w, *q_b;         /* [heads*head_dim, hidden], [heads*head_dim] */
    const uint16_t *k_w, *k_b;         /* [kv_dim, hidden], [kv_dim] */
    const uint16_t *v_w, *v_b;         /* [kv_dim, hidden], [kv_dim] */
    const uint16_t *o_w;               /* [hidden, heads*head_dim] */
    const uint16_t *gate_w, *up_w;     /* [intermediate, hidden] */
    const uint16_t *down_w;            /* [hidden, intermediate] */
} fw_layer_weights;

typedef struct {
    fw_config cfg;
    st_model st;               /* metadati validati dal loader M1 */
    uint16_t *weights_bf16;    /* intera sezione dati, data_size byte */
    const uint16_t *embed;     /* [vocab, hidden] (anche lm head: tied) */
    const uint16_t *final_norm;/* [hidden] */
    fw_layer_weights *layers;  /* num_layers elementi */
    float *scratch;            /* scratch riutilizzabile per la conversione
                                 * BF16->fp32 a blocchi dentro il matmul */
    size_t scratch_cap;        /* capacita' in float (>= FW_BLOCK) */
} fw_model;

/* Carica config + pesi (BF16 in RAM, letti con st_tensor_read del loader
 * M1) e risolve tutti i puntatori ai tensori, validandone le shape contro
 * il config. Rifiuto ad alta voce (err) su OGNI incoerenza. Ritorna 0 ok. */
int fw_model_load(const char *config_path, const char *model_path,
                  fw_model *m, char *err, size_t errcap);

void fw_model_unload(fw_model *m);

/* Esegue il forward pass. ids[0..seq) sono gli input_ids del prompt
 * (M2 parte da questi: nessun tokenizer C in M2). Scrive logits[0..vocab)
 * relativi alla posizione del next token (ultima posizione). Ritorna 0
 * ok, -1 con err compilato. */
int fw_forward(fw_model *m, const int64_t *ids, size_t seq, float *logits,
               char *err, size_t errcap);

#endif /* WWRR_FORWARD_H */
