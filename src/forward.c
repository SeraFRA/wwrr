/*
 * forward.c — forward pass completo di wwrr (M2, gate S2).
 * Contratto, struttura e limiti dichiarati in testa a forward.h.
 * C11 puro, solo stdlib (+ libm). Accumulazione sempre in fp32.
 *
 * Note numeriche (dichiarate):
 *   - conversione BF16->fp32 ESATTA: shift di 16 bit (BF16 e' il troncamento
 *     degli 16 bit alti di fp32; lo shift ricostruisce il fp32 esatto);
 *   - ordine di accumulo sequenziale deterministico everywhere (mai
 *     -ffast-math): torch usa i matmul di libreria con ordine proprio, il
 *     delta atteso e' ~1e-5..1e-3 sui logits, molto sotto la soglia S2=0,1
 *     (il gate la verifica coi numeri, non con questa stima);
 *   - il matmul streamma OGNI riga di peso UNA volta per tutte le posizioni
 *     della sequenza (non seq volte): la conversione a blocchi in scratch
 *     e' fatto una volta per riga, poi si accumulating tutte le posizioni.
 */

#include "forward.h"

#include "json_min.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Dimensione del blocco di conversione BF16->fp32 dentro il matmul
 * (in elementi). Lo scratch riutilizzabile e' FW_BLOCK float. */
#define FW_BLOCK 1024u

/* ------------------------------------------------------------------ */
/* Conversione BF16 -> fp32 ESATTA (shift di bit, mai approssimata)    */
/* ------------------------------------------------------------------ */

static float bf16_to_f32(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* ------------------------------------------------------------------ */
/* Config: tutti gli iperparametri da config.json                      */
/* ------------------------------------------------------------------ */

static int cfg_u64(jm_val *root, const char *key, uint64_t *out,
                   char *err, size_t errcap)
{
    jm_val *v = jm_obj_get(root, key);
    if (v == NULL || v->type != JM_NUM || !v->is_int || v->inum <= 0) {
        snprintf(err, errcap,
                 "config: chiave '%s' mancante o non e' un intero positivo", key);
        return -1;
    }
    *out = (uint64_t)v->inum;
    return 0;
}

static int cfg_double_pos(jm_val *root, const char *key, double *out,
                          char *err, size_t errcap)
{
    jm_val *v = jm_obj_get(root, key);
    if (v == NULL || v->type != JM_NUM || !(v->num > 0.0)) {
        snprintf(err, errcap,
                 "config: chiave '%s' mancante o non e' un numero positivo", key);
        return -1;
    }
    *out = v->num;
    return 0;
}

static int cfg_bool(jm_val *root, const char *key, int *out,
                    char *err, size_t errcap)
{
    jm_val *v = jm_obj_get(root, key);
    if (v == NULL || v->type != JM_BOOL) {
        snprintf(err, errcap, "config: chiave '%s' mancante o non booleana", key);
        return -1;
    }
    *out = v->boolean;
    return 0;
}

static int cfg_str_eq(jm_val *root, const char *key, const char *atteso,
                      char *err, size_t errcap)
{
    jm_val *v = jm_obj_get(root, key);
    if (v == NULL || v->type != JM_STR) {
        snprintf(err, errcap, "config: chiave '%s' mancante o non stringa", key);
        return -1;
    }
    if (strcmp(v->str, atteso) != 0) {
        snprintf(err, errcap,
                 "config: '%s' vale '%s', atteso '%s': architettura non supportata "
                 "(limite dichiarato in forward.h)", key, v->str, atteso);
        return -1;
    }
    return 0;
}

int fw_config_load(const char *path, fw_config *cfg, char *err, size_t errcap)
{
    char *buf;
    size_t len = 0u;
    jm_arena ar;
    jm_val *root;
    int sliding = 0;
    int rc = -1;

    memset(cfg, 0, sizeof(*cfg));
    if (errcap > 0u) {
        err[0] = '\0';
    }
    ar.head = NULL;
    buf = jm_slurp(path, &len, err, errcap);
    if (buf == NULL) {
        return -1;
    }
    root = jm_parse(buf, len, &ar, err, errcap);
    if (root == NULL) {
        goto fine;
    }
    if (root->type != JM_OBJ) {
        snprintf(err, errcap, "config: la radice JSON non e' un oggetto");
        goto fine;
    }

    /* architettura: rifiuto ad alta voce di cio' che non e' supportato */
    if (cfg_str_eq(root, "model_type", "qwen2", err, errcap) != 0 ||
        cfg_str_eq(root, "hidden_act", "silu", err, errcap) != 0) {
        goto fine;
    }
    if (cfg_bool(root, "use_sliding_window", &sliding, err, errcap) != 0) {
        goto fine;
    }
    if (sliding) {
        snprintf(err, errcap,
                 "config: use_sliding_window=true non supportato in M2 "
                 "(attention causale piena, limite dichiarato)");
        goto fine;
    }
    if (cfg_bool(root, "tie_word_embeddings", &cfg->tie_word_embeddings,
                 err, errcap) != 0) {
        goto fine;
    }
    if (!cfg->tie_word_embeddings) {
        snprintf(err, errcap,
                 "config: tie_word_embeddings=false non supportato in M2 "
                 "(nessun tensore lm_head nel file, limite dichiarato)");
        goto fine;
    }

    if (cfg_u64(root, "hidden_size", &cfg->hidden_size, err, errcap) != 0 ||
        cfg_u64(root, "num_hidden_layers", &cfg->num_layers, err, errcap) != 0 ||
        cfg_u64(root, "num_attention_heads", &cfg->num_heads, err, errcap) != 0 ||
        cfg_u64(root, "num_key_value_heads", &cfg->num_kv_heads, err, errcap) != 0 ||
        cfg_u64(root, "intermediate_size", &cfg->intermediate_size, err, errcap) != 0 ||
        cfg_u64(root, "vocab_size", &cfg->vocab_size, err, errcap) != 0 ||
        cfg_u64(root, "max_position_embeddings", &cfg->max_position_embeddings,
                err, errcap) != 0 ||
        cfg_double_pos(root, "rms_norm_eps", &cfg->rms_norm_eps, err, errcap) != 0 ||
        cfg_double_pos(root, "rope_theta", &cfg->rope_theta, err, errcap) != 0) {
        goto fine;
    }

    /* derivati, stesse regole di HF transformers */
    if (cfg->hidden_size % cfg->num_heads != 0u) {
        snprintf(err, errcap,
                 "config: hidden_size %llu non divisibile per num_attention_heads %llu",
                 (unsigned long long)cfg->hidden_size,
                 (unsigned long long)cfg->num_heads);
        goto fine;
    }
    cfg->head_dim = cfg->hidden_size / cfg->num_heads;
    if (cfg->head_dim % 2u != 0u) {
        snprintf(err, errcap,
                 "config: head_dim %llu dispari: RoPE half-split non applicabile",
                 (unsigned long long)cfg->head_dim);
        goto fine;
    }
    if (cfg->num_heads % cfg->num_kv_heads != 0u) {
        snprintf(err, errcap,
                 "config: num_attention_heads %llu non divisibile per num_key_value_heads %llu",
                 (unsigned long long)cfg->num_heads,
                 (unsigned long long)cfg->num_kv_heads);
        goto fine;
    }
    cfg->num_kv_groups = cfg->num_heads / cfg->num_kv_heads;
    cfg->kv_dim = cfg->num_kv_heads * cfg->head_dim;
    cfg->attn_scale = 1.0 / sqrt((double)cfg->head_dim);
    rc = 0;

fine:
    free(buf);
    jm_arena_free(&ar);
    return rc;
}

/* ------------------------------------------------------------------ */
/* Caricamento del modello: pesi BF16 in RAM, puntatori risolti        */
/* ------------------------------------------------------------------ */

static const st_tensor *trova_tensore(const st_model *st, const char *name)
{
    size_t i;
    for (i = 0; i < st->ntensors; i++) {
        if (strcmp(st->tensors[i].name, name) == 0) {
            return &st->tensors[i];
        }
    }
    return NULL;
}

/* Risolve un tensore attesa con shape esatta; *out punta DENTRO
 * weights_bf16 (nessuna copia). Rifiuto ad alta voce su ogni deviazione. */
static int risolvi(fw_model *m, const char *name, size_t ndims,
                   const uint64_t *shape, const uint16_t **out,
                   char *err, size_t errcap)
{
    const st_tensor *t = trova_tensore(&m->st, name);
    size_t k;
    if (t == NULL) {
        snprintf(err, errcap, "tensore atteso mancante nel file: '%s'", name);
        return -1;
    }
    if (t->ndims != ndims) {
        snprintf(err, errcap, "tensore '%s': %u dimensioni, attese %u",
                 name, (unsigned)t->ndims, (unsigned)ndims);
        return -1;
    }
    for (k = 0; k < ndims; k++) {
        if (t->shape[k] != shape[k]) {
            snprintf(err, errcap,
                     "tensore '%s': shape[%u]=%llu, attesa %llu (config)",
                     name, (unsigned)k, (unsigned long long)t->shape[k],
                     (unsigned long long)shape[k]);
            return -1;
        }
    }
    *out = m->weights_bf16 + (size_t)(t->off_begin / 2u);
    return 0;
}

int fw_model_load(const char *config_path, const char *model_path,
                  fw_model *m, char *err, size_t errcap)
{
    size_t i;
    uint64_t H, QD, KVD, I, V, NL;
    uint64_t attesi;
    int rc = -1;

    memset(m, 0, sizeof(*m));
    if (errcap > 0u) {
        err[0] = '\0';
    }
    if (fw_config_load(config_path, &m->cfg, err, errcap) != 0) {
        return -1;
    }
    H = m->cfg.hidden_size;
    QD = m->cfg.num_heads * m->cfg.head_dim;
    KVD = m->cfg.kv_dim;
    I = m->cfg.intermediate_size;
    V = m->cfg.vocab_size;
    NL = m->cfg.num_layers;

    /* host little-endian (il file pinnato e' LE): refusal altrimenti */
    {
        uint16_t uno = 1u;
        if (*(unsigned char *)&uno != 1u) {
            snprintf(err, errcap,
                     "host big-endian non supportato in M2 (file pinnato LE, "
                     "limite dichiarato)");
            return -1;
        }
    }

    if (st_load(model_path, &m->st, err, errcap) != 0) {
        return -1;
    }
    /* solo BF16 (limite dichiarato) */
    for (i = 0; i < m->st.ntensors; i++) {
        if (m->st.tensors[i].dtype != ST_DTYPE_BF16) {
            snprintf(err, errcap,
                     "tensore '%s' dtype %s: il forward M2 supporta solo BF16 "
                     "(limite dichiarato)",
                     m->st.tensors[i].name, st_dtype_name(m->st.tensors[i].dtype));
            goto fine;
        }
    }
    /* il file deve contenere ESATTAMENTE i tensori attesi (2 + 12 per layer):
     * tutti gli attesi presenti + conteggio uguale => nessun tensore sorpresa */
    attesi = 2u + NL * 12u;
    if (m->st.ntensors != (size_t)attesi) {
        snprintf(err, errcap,
                 "il file ha %u tensori, attesi %llu (2 + 12 x %llu layer) dal config",
                 (unsigned)m->st.ntensors, (unsigned long long)attesi,
                 (unsigned long long)NL);
        goto fine;
    }

    /* un solo buffer per tutta la sezione dati, letto tensore per tensore
     * con st_tensor_read del loader M1 (riuso dichiarato) */
    m->weights_bf16 = (uint16_t *)malloc((size_t)m->st.data_size);
    if (m->weights_bf16 == NULL) {
        snprintf(err, errcap, "memoria esaurita per %llu byte di pesi BF16",
                 (unsigned long long)m->st.data_size);
        goto fine;
    }
    for (i = 0; i < m->st.ntensors; i++) {
        const st_tensor *t = &m->st.tensors[i];
        uint64_t len = t->off_end - t->off_begin;
        if (st_tensor_read(model_path, &m->st, t, 0u,
                           m->weights_bf16 + (size_t)(t->off_begin / 2u),
                           (size_t)len, err, errcap) != 0) {
            goto fine;
        }
    }

    m->layers = (fw_layer_weights *)calloc((size_t)NL, sizeof(fw_layer_weights));
    if (m->layers == NULL) {
        snprintf(err, errcap, "memoria esaurita per %llu layer",
                 (unsigned long long)NL);
        goto fine;
    }

    /* embed + norm finale */
    {
        uint64_t sh_embed[2] = {V, H};
        uint64_t sh_norm[1] = {H};
        if (risolvi(m, "model.embed_tokens.weight", 2u, sh_embed, &m->embed,
                    err, errcap) != 0 ||
            risolvi(m, "model.norm.weight", 1u, sh_norm, &m->final_norm,
                    err, errcap) != 0) {
            goto fine;
        }
    }

    /* per layer: 12 tensori con shape validate contro il config */
    for (i = 0; i < (size_t)NL; i++) {
        char name[128];
        fw_layer_weights *L = &m->layers[i];
        uint64_t sh_h[1] = {H};
        uint64_t sh_qw[2] = {QD, H};
        uint64_t sh_qd[1] = {QD};
        uint64_t sh_kw[2] = {KVD, H};
        uint64_t sh_kd[1] = {KVD};
        uint64_t sh_ow[2] = {H, QD};
        uint64_t sh_gw[2] = {I, H};
        uint64_t sh_dw[2] = {H, I};

#define RISOLVI_L(clave, nd, sh, campo)                                      \
        do {                                                                 \
            snprintf(name, sizeof(name), "model.layers.%u.%s", (unsigned)i, clave); \
            if (risolvi(m, name, nd, sh, &L->campo, err, errcap) != 0) {     \
                goto fine;                                                   \
            }                                                                \
        } while (0)

        RISOLVI_L("input_layernorm.weight", 1u, sh_h, input_layernorm);
        RISOLVI_L("post_attention_layernorm.weight", 1u, sh_h, post_attention_layernorm);
        RISOLVI_L("self_attn.q_proj.weight", 2u, sh_qw, q_w);
        RISOLVI_L("self_attn.q_proj.bias", 1u, sh_qd, q_b);
        RISOLVI_L("self_attn.k_proj.weight", 2u, sh_kw, k_w);
        RISOLVI_L("self_attn.k_proj.bias", 1u, sh_kd, k_b);
        RISOLVI_L("self_attn.v_proj.weight", 2u, sh_kw, v_w);
        RISOLVI_L("self_attn.v_proj.bias", 1u, sh_kd, v_b);
        RISOLVI_L("self_attn.o_proj.weight", 2u, sh_ow, o_w);
        RISOLVI_L("mlp.gate_proj.weight", 2u, sh_gw, gate_w);
        RISOLVI_L("mlp.up_proj.weight", 2u, sh_gw, up_w);
        RISOLVI_L("mlp.down_proj.weight", 2u, sh_dw, down_w);
#undef RISOLVI_L
    }

    /* scratch riutilizzabile per la conversione a blocchi (mai una copia
     * fp32 integrale del modello: limite S4 di M3) */
    m->scratch_cap = FW_BLOCK;
    m->scratch = (float *)malloc(m->scratch_cap * sizeof(float));
    if (m->scratch == NULL) {
        snprintf(err, errcap, "memoria esaurita per lo scratch di conversione");
        goto fine;
    }
    rc = 0;

fine:
    if (rc != 0) {
        fw_model_unload(m);
        if (errcap > 0u && err[0] == '\0') {
            snprintf(err, errcap, "errore sconosciuto nel caricamento del modello");
        }
    }
    return rc;
}

void fw_model_unload(fw_model *m)
{
    free(m->scratch);
    free(m->layers);
    free(m->weights_bf16);
    st_unload(&m->st);
    memset(m, 0, sizeof(*m));
}

/* ------------------------------------------------------------------ */
/* Mattoni numerici                                                    */
/* ------------------------------------------------------------------ */

/* out[p*rows + i] = sum_j W[i*cols + j] * x[p*cols + j]  (+ bias[i])
 * W e' BF16 row-major [rows, cols]; x e out sono fp32 [seq, ...].
 * La conversione BF16->fp32 avviene A BLOCCHI di FW_BLOCK elementi dentro
 * lo scratch riutilizzabile; ogni riga di peso e' streammata UNA volta per
 * tutte le posizioni. Ordine di accumulo: j crescente, sequenziale. */
static void matmul_bf16_seq(const uint16_t *W, const uint16_t *bias,
                            size_t rows, size_t cols,
                            const float *x, size_t seq, float *out,
                            float *scratch, float *acc)
{
    size_t i, j, k, p;
    for (i = 0; i < rows; i++) {
        const uint16_t *wrow = W + i * cols;
        for (p = 0; p < seq; p++) {
            acc[p] = 0.0f;
        }
        for (j = 0; j < cols; j += FW_BLOCK) {
            size_t n = cols - j < (size_t)FW_BLOCK ? cols - j : (size_t)FW_BLOCK;
            for (k = 0; k < n; k++) {
                scratch[k] = bf16_to_f32(wrow[j + k]);
            }
            for (p = 0; p < seq; p++) {
                const float *xp = x + p * cols + j;
                float s = acc[p];
                for (k = 0; k < n; k++) {
                    s += scratch[k] * xp[k];
                }
                acc[p] = s;
            }
        }
        {
            float b = bias != NULL ? bf16_to_f32(bias[i]) : 0.0f;
            for (p = 0; p < seq; p++) {
                out[p * rows + i] = acc[p] + b;
            }
        }
    }
}

/* RMSNorm in fp32 come HF: w * (x * rsqrt(mean(x^2) + eps)), position-wise.
 * wbuf e' uno scratch di dim float per il peso convertito (una volta). */
static void rmsnorm(const float *x, const uint16_t *w_bf16, size_t rows,
                    size_t dim, float eps, float *out, float *wbuf)
{
    size_t r, d;
    for (d = 0; d < dim; d++) {
        wbuf[d] = bf16_to_f32(w_bf16[d]);
    }
    for (r = 0; r < rows; r++) {
        const float *xr = x + r * dim;
        float *or_ = out + r * dim;
        float var = 0.0f;
        float rs;
        for (d = 0; d < dim; d++) {
            var += xr[d] * xr[d];
        }
        var /= (float)dim;
        rs = 1.0f / sqrtf(var + eps);
        for (d = 0; d < dim; d++) {
            or_[d] = wbuf[d] * (xr[d] * rs);
        }
    }
}

/* Tavole cos/sin di RoPE in formato HF «half-split» con frequenze
 * duplicate: inv_freq[i] = theta^(-2i/head_dim), freqs = pos*inv_freq,
 * emb = cat(freqs, freqs). Calcolate in double e castate a fp32
 * (HF le calcola in fp32: differenza di pochi ulp, dichiarata in forward.h).
 * rope_tabelle_da calcola le tavole per le posizioni ASSOLUTE
 * [pos0, pos0+seq): serve al forward con cache M3, dove le posizioni
 * processate non partono da 0. rope_tabelle e' il wrapper con pos0=0
 * usato dal forward M2 (comportamento identico). */
static void rope_tabelle_da(const fw_config *cfg, size_t pos0, size_t seq,
                            float *cos_t, float *sin_t)
{
    size_t D = (size_t)cfg->head_dim;
    size_t half = D / 2u;
    size_t p, i;
    for (p = 0; p < seq; p++) {
        size_t pos = pos0 + p;
        for (i = 0; i < half; i++) {
            double inv = 1.0 / pow(cfg->rope_theta,
                                   (2.0 * (double)i) / (double)D);
            double f = (double)pos * inv;
            float c = (float)cos(f);
            float s = (float)sin(f);
            cos_t[p * D + i] = c;
            cos_t[p * D + half + i] = c;
            sin_t[p * D + i] = s;
            sin_t[p * D + half + i] = s;
        }
    }
}

static void rope_tabelle(const fw_config *cfg, size_t seq,
                         float *cos_t, float *sin_t)
{
    rope_tabelle_da(cfg, 0u, seq, cos_t, sin_t);
}

/* q' = q*cos + rotate_half(q)*sin con rotate_half(x) = cat(-x[half:], x[:half])
 * (formato HF). In place su un vettore di head_dim elementi. */
static void rope_applica_coppia(float *vec, const float *cos_t,
                                const float *sin_t, size_t head_dim)
{
    size_t half = head_dim / 2u;
    size_t i;
    for (i = 0; i < half; i++) {
        float c = cos_t[i];
        float s = sin_t[i];
        float a = vec[i];
        float b = vec[half + i];
        vec[i] = a * c - b * s;
        vec[half + i] = b * c + a * s;
    }
}

/* Applica RoPE a tutte le query head e a tutte le kv head, posizione per
 * posizione. q ha passo QD = num_heads*head_dim, k ha passo kv_dim. */
static void applica_rope(float *q, float *k, size_t seq, const fw_config *cfg,
                         const float *cos_t, const float *sin_t)
{
    size_t QD = (size_t)(cfg->num_heads * cfg->head_dim);
    size_t KVD = (size_t)cfg->kv_dim;
    size_t D = (size_t)cfg->head_dim;
    size_t p, h;
    for (p = 0; p < seq; p++) {
        const float *cp = cos_t + p * D;
        const float *sp = sin_t + p * D;
        for (h = 0; h < (size_t)cfg->num_heads; h++) {
            rope_applica_coppia(q + p * QD + h * D, cp, sp, D);
        }
        for (h = 0; h < (size_t)cfg->num_kv_heads; h++) {
            rope_applica_coppia(k + p * KVD + h * D, cp, sp, D);
        }
    }
}

static float silu(float x)
{
    /* F.silu di torch: x * sigmoid(x), con sigmoid = 1/(1+exp(-x)) */
    float s = 1.0f / (1.0f + expf(-x));
    return x * s;
}

static void add_inplace(float *a, const float *b, size_t n)
{
    size_t i;
    for (i = 0; i < n; i++) {
        a[i] += b[i];
    }
}

/* ------------------------------------------------------------------ */
/* Forward pass                                                        */
/* ------------------------------------------------------------------ */

int fw_forward(fw_model *m, const int64_t *ids, size_t seq, float *logits,
               char *err, size_t errcap)
{
    const fw_config *cfg = &m->cfg;
    size_t H = (size_t)cfg->hidden_size;
    size_t QD = (size_t)(cfg->num_heads * cfg->head_dim);
    size_t KVD = (size_t)cfg->kv_dim;
    size_t D = (size_t)cfg->head_dim;
    size_t NH = (size_t)cfg->num_heads;
    size_t G = (size_t)cfg->num_kv_groups;
    size_t I = (size_t)cfg->intermediate_size;
    size_t V = (size_t)cfg->vocab_size;
    float eps = (float)cfg->rms_norm_eps;
    float scale = (float)cfg->attn_scale;
    float *ws = NULL;
    float *x, *xnorm, *q, *k, *v, *attn, *proj, *gate, *up;
    float *scores, *acc, *cos_t, *sin_t, *norm_w;
    size_t nfloats, off;
    size_t p, l, i, h, j, d;
    int rc = -1;

    if (errcap > 0u) {
        err[0] = '\0';
    }
    if (seq == 0u || seq > (size_t)cfg->max_position_embeddings) {
        snprintf(err, errcap,
                 "seq=%llu fuori da [1, max_position_embeddings=%llu]",
                 (unsigned long long)seq,
                 (unsigned long long)cfg->max_position_embeddings);
        return -1;
    }
    for (p = 0; p < seq; p++) {
        if (ids[p] < 0 || (uint64_t)ids[p] >= cfg->vocab_size) {
            snprintf(err, errcap, "input id %lld fuori da [0, vocab_size=%llu)",
                     (long long)ids[p], (unsigned long long)cfg->vocab_size);
            return -1;
        }
    }

    /* workspace unico (un malloc, un free): attivazioni fp32.
     * CONTO DEI BUFFER (invariante: la somma del carve deve essere ESATTAMENTE
     * nfloats, verificata sotto — un conto sbagliato qui e' un heap overflow):
     *   seq*H   x3   (x, xnorm, proj)
     *   seq*QD  x2   (q, attn)
     *   seq*KVD x2   (k, v)
     *   seq*I   x2   (gate, up)
     *   seq*D   x2   (cos_t, sin_t)
     *   seq     x2   (scores, acc)
     *   H       x1   (norm_w) */
    nfloats = seq * (3u * H + 2u * QD + 2u * KVD + 2u * I + 2u * D + 2u) + H;
    if (seq != 0u && nfloats / seq < 3u * H) { /* overflow grossolano */
        snprintf(err, errcap, "workspace in overflow per seq=%llu",
                 (unsigned long long)seq);
        return -1;
    }
    ws = (float *)malloc(nfloats * sizeof(float));
    if (ws == NULL) {
        snprintf(err, errcap, "memoria esaurita per il workspace di %llu float",
                 (unsigned long long)nfloats);
        return -1;
    }
    off = 0u;
#define CARVE(nome, n)                                              \
    nome = ws + off;                                                \
    off += (n)
    CARVE(x, seq * H);
    CARVE(xnorm, seq * H);
    CARVE(q, seq * QD);
    CARVE(k, seq * KVD);
    CARVE(v, seq * KVD);
    CARVE(attn, seq * QD);
    CARVE(proj, seq * H);
    CARVE(gate, seq * I);
    CARVE(up, seq * I);
    CARVE(scores, seq);
    CARVE(acc, seq);
    CARVE(cos_t, seq * D);
    CARVE(sin_t, seq * D);
    CARVE(norm_w, H);
#undef CARVE
    /* invariante del workspace: il carve deve consumare ESATTAMENTE nfloats */
    if (off != nfloats) {
        snprintf(err, errcap,
                 "workspace: conteggio incoerente (carve=%llu, allocati=%llu): "
                 "bug di progetto, rifiuto ad alta voce",
                 (unsigned long long)off, (unsigned long long)nfloats);
        free(ws);
        return -1;
    }

    /* 1. embedding lookup (conversione esatta delle sole righe necessarie) */
    for (p = 0; p < seq; p++) {
        const uint16_t *row = m->embed + (size_t)ids[p] * H;
        for (d = 0; d < H; d++) {
            x[p * H + d] = bf16_to_f32(row[d]);
        }
    }

    /* 2. tavole RoPE per le posizioni 0..seq-1 */
    rope_tabelle(cfg, seq, cos_t, sin_t);

    /* 3. layer transformer */
    for (l = 0; l < (size_t)cfg->num_layers; l++) {
        const fw_layer_weights *L = &m->layers[l];

        /* 3a. RMSNorm pre-attention */
        rmsnorm(x, L->input_layernorm, seq, H, eps, xnorm, norm_w);

        /* 3b. proiezioni Q/K/V CON bias (in transformers 5.27.1 bias=True
         * e' cablato in Qwen2Attention: verificato con sonda_m2.py) */
        matmul_bf16_seq(L->q_w, L->q_b, QD, H, xnorm, seq, q, m->scratch, acc);
        matmul_bf16_seq(L->k_w, L->k_b, KVD, H, xnorm, seq, k, m->scratch, acc);
        matmul_bf16_seq(L->v_w, L->v_b, KVD, H, xnorm, seq, v, m->scratch, acc);

        /* 3c. RoPE su q e k */
        applica_rope(q, k, seq, cfg, cos_t, sin_t);

        /* 3d. attention GQA causale: la query head h usa la kv head h/G
         * (repeat_kv di HF e' repeat_interleave). Softmax in fp32 con
         * max-subtraction; masque causale j <= p. */
        for (h = 0; h < NH; h++) {
            size_t g = h / G;
            for (p = 0; p < seq; p++) {
                const float *qp = q + p * QD + h * D;
                float mx = -INFINITY;
                float sum = 0.0f;
                float *op = attn + p * QD + h * D;
                for (j = 0; j <= p; j++) {
                    const float *kj = k + j * KVD + g * D;
                    float s = 0.0f;
                    for (d = 0; d < D; d++) {
                        s += qp[d] * kj[d];
                    }
                    s *= scale;
                    scores[j] = s;
                    if (s > mx) {
                        mx = s;
                    }
                }
                for (j = 0; j <= p; j++) {
                    float e = expf(scores[j] - mx);
                    scores[j] = e;
                    sum += e;
                }
                for (d = 0; d < D; d++) {
                    op[d] = 0.0f;
                }
                for (j = 0; j <= p; j++) {
                    const float *vj = v + j * KVD + g * D;
                    float w = scores[j] / sum;
                    for (d = 0; d < D; d++) {
                        op[d] += w * vj[d];
                    }
                }
            }
        }

        /* 3e. o_proj (senza bias) + residual post-attention */
        matmul_bf16_seq(L->o_w, NULL, H, QD, attn, seq, proj, m->scratch, acc);
        add_inplace(x, proj, seq * H);

        /* 3f. RMSNorm pre-MLP */
        rmsnorm(x, L->post_attention_layernorm, seq, H, eps, xnorm, norm_w);

        /* 3g. SwiGLU: down(silu(gate(x)) * up(x)) */
        matmul_bf16_seq(L->gate_w, NULL, I, H, xnorm, seq, gate, m->scratch, acc);
        matmul_bf16_seq(L->up_w, NULL, I, H, xnorm, seq, up, m->scratch, acc);
        for (i = 0; i < seq * I; i++) {
            gate[i] = silu(gate[i]) * up[i];
        }
        matmul_bf16_seq(L->down_w, NULL, H, I, gate, seq, proj, m->scratch, acc);
        add_inplace(x, proj, seq * H);
    }

    /* 4. RMSNorm finale SOLO sull'ultima posizione (position-wise: risultato
     * identico, dichiarato in forward.h) */
    rmsnorm(x + (seq - 1u) * H, m->final_norm, 1u, H, eps, xnorm, norm_w);

    /* 5. lm head TIED: logits = h @ embed_tokens.weight^T (nessun tensore
     * lm_head nel file; tie_word_embeddings=true verificato al load) */
    matmul_bf16_seq(m->embed, NULL, V, H, xnorm, 1u, logits, m->scratch, acc);

    rc = 0;
    free(ws);
    return rc;
}

/* ------------------------------------------------------------------ */
/* M3 — KV cache fp32 + forward con cache (docs/M3.md)                 */
/* ------------------------------------------------------------------ */

/* Layout del workspace della cache — UNA sola fonte di verità: usato da
 * fw_kvcache_init per dimensionare e da fw_forward_cached per il carve.
 * Area FISSA (in testa, indipendente da seq): norm_w (H), scores (cap),
 * logits (vocab_size). Area per posizione (seq volte): x, xnorm, proj
 * (H cadauno), q, attn (QD), gate, up (intermediate), cos_t, sin_t
 * (head_dim), acc (1). */
static size_t ws_area_fissa(const fw_config *cfg, size_t cap)
{
    return (size_t)cfg->hidden_size + cap + (size_t)cfg->vocab_size;
}

static size_t ws_per_pos(const fw_config *cfg)
{
    size_t H = (size_t)cfg->hidden_size;
    size_t QD = (size_t)(cfg->num_heads * cfg->head_dim);
    size_t I = (size_t)cfg->intermediate_size;
    size_t D = (size_t)cfg->head_dim;
    return 3u * H + 2u * QD + 2u * I + 2u * D + 1u;
}

int fw_kvcache_init(const fw_model *m, size_t cap, size_t max_chunk,
                    fw_kvcache *c, char *err, size_t errcap)
{
    const fw_config *cfg = &m->cfg;
    size_t NL = (size_t)cfg->num_layers;
    size_t KVD = (size_t)cfg->kv_dim;
    size_t H = (size_t)cfg->hidden_size;
    size_t cache_floats, fissi, per_pos, ws_floats;

    memset(c, 0, sizeof(*c));
    if (errcap > 0u) {
        err[0] = '\0';
    }
    if (cap == 0u || max_chunk == 0u || max_chunk > cap) {
        snprintf(err, errcap,
                 "cache: cap=%llu max_chunk=%llu non validi (serve 1 <= max_chunk <= cap)",
                 (unsigned long long)cap, (unsigned long long)max_chunk);
        return -1;
    }
    /* controlli anti-overflow grossolani prima delle moltiplicazioni */
    if (KVD != 0u && cap > ((size_t)-1) / NL / KVD) {
        snprintf(err, errcap, "cache: dimensioni in overflow (cap=%llu)",
                 (unsigned long long)cap);
        return -1;
    }
    cache_floats = NL * cap * KVD; /* float per K (e tanti per V) */
    if (cache_floats > ((size_t)-1) / sizeof(float)) {
        snprintf(err, errcap, "cache: byte in overflow");
        return -1;
    }
    fissi = ws_area_fissa(cfg, cap);
    per_pos = ws_per_pos(cfg);
    if (per_pos != 0u && max_chunk > (((size_t)-1) - fissi) / per_pos) {
        snprintf(err, errcap, "workspace cache: dimensioni in overflow");
        return -1;
    }
    ws_floats = fissi + max_chunk * per_pos;
    if (ws_floats > ((size_t)-1) / sizeof(float)) {
        snprintf(err, errcap, "workspace cache: byte in overflow");
        return -1;
    }

    c->k = (float *)malloc(cache_floats * sizeof(float));
    c->v = (float *)malloc(cache_floats * sizeof(float));
    c->ws = (float *)malloc(ws_floats * sizeof(float));
    if (c->k == NULL || c->v == NULL || c->ws == NULL) {
        snprintf(err, errcap,
                 "memoria esaurita per la cache (K/V %llu float cadauna, ws %llu float)",
                 (unsigned long long)cache_floats, (unsigned long long)ws_floats);
        fw_kvcache_free(c);
        return -1;
    }
    /* cache azzerata all'init (dichiarato in forward.h) */
    memset(c->k, 0, cache_floats * sizeof(float));
    memset(c->v, 0, cache_floats * sizeof(float));

    c->cap = cap;
    c->len = 0u;
    c->ws_floats = ws_floats;
    c->ws_chunk = max_chunk;
    /* puntatori nell'area fissa (indipendenti da seq: validi sempre) */
    c->norm_w = c->ws;
    c->scores = c->ws + H;
    c->logits = c->ws + H + cap;
    return 0;
}

void fw_kvcache_free(fw_kvcache *c)
{
    free(c->k);
    free(c->v);
    free(c->ws);
    memset(c, 0, sizeof(*c));
}

int fw_forward_cached(fw_model *m, fw_kvcache *c, const int64_t *ids, size_t seq,
                      float *logits, char *err, size_t errcap)
{
    const fw_config *cfg = &m->cfg;
    size_t H = (size_t)cfg->hidden_size;
    size_t QD = (size_t)(cfg->num_heads * cfg->head_dim);
    size_t KVD = (size_t)cfg->kv_dim;
    size_t D = (size_t)cfg->head_dim;
    size_t NH = (size_t)cfg->num_heads;
    size_t G = (size_t)cfg->num_kv_groups;
    size_t I = (size_t)cfg->intermediate_size;
    size_t V = (size_t)cfg->vocab_size;
    size_t NL = (size_t)cfg->num_layers;
    float eps = (float)cfg->rms_norm_eps;
    float scale = (float)cfg->attn_scale;
    size_t pos0, fissi, per_pos, need, off;
    float *base, *x, *xnorm, *proj, *q, *attn, *gate, *up, *cos_t, *sin_t, *acc;
    size_t p, l, i, h, j, d;

    if (errcap > 0u) {
        err[0] = '\0';
    }
    if (c->k == NULL || c->v == NULL || c->ws == NULL) {
        snprintf(err, errcap, "cache non inizializzata (fw_kvcache_init mancante)");
        return -1;
    }
    if (seq == 0u || seq > c->ws_chunk) {
        snprintf(err, errcap, "seq=%llu fuori da [1, ws_chunk=%llu]",
                 (unsigned long long)seq, (unsigned long long)c->ws_chunk);
        return -1;
    }
    pos0 = c->len;
    if (pos0 > c->cap || seq > c->cap - pos0) {
        snprintf(err, errcap,
                 "cache piena: len=%llu + seq=%llu oltre cap=%llu",
                 (unsigned long long)pos0, (unsigned long long)seq,
                 (unsigned long long)c->cap);
        return -1;
    }
    for (p = 0; p < seq; p++) {
        if (ids[p] < 0 || (uint64_t)ids[p] >= cfg->vocab_size) {
            snprintf(err, errcap, "input id %lld fuori da [0, vocab_size=%llu)",
                     (long long)ids[p], (unsigned long long)cfg->vocab_size);
            return -1;
        }
    }

    /* carve dell'area per posizione, DOPO l'area fissa. nessuna malloc
     * in questo corpo: invariante del workspace riusato (dichiarata). */
    fissi = ws_area_fissa(cfg, c->cap);
    per_pos = ws_per_pos(cfg);
    need = seq * per_pos;
    if (need / seq != per_pos) {
        snprintf(err, errcap, "workspace cache: conto in overflow per seq=%llu",
                 (unsigned long long)seq);
        return -1;
    }
    if (fissi > c->ws_floats || need > c->ws_floats - fissi) {
        snprintf(err, errcap,
                 "workspace cache troppo piccolo: servi %llu float, hai %llu",
                 (unsigned long long)(fissi + need),
                 (unsigned long long)c->ws_floats);
        return -1;
    }
    base = c->ws + fissi;
    off = 0u;
#define CARVE(nome, n)                                              \
    nome = base + off;                                              \
    off += (n)
    CARVE(x, seq * H);
    CARVE(xnorm, seq * H);
    CARVE(proj, seq * H);
    CARVE(q, seq * QD);
    CARVE(attn, seq * QD);
    CARVE(gate, seq * I);
    CARVE(up, seq * I);
    CARVE(cos_t, seq * D);
    CARVE(sin_t, seq * D);
    CARVE(acc, seq);
#undef CARVE
    /* invariante del workspace: il carve deve consumare ESATTAMENTE need */
    if (off != need) {
        snprintf(err, errcap,
                 "workspace cache: conteggio incoerente (carve=%llu, attesi=%llu): "
                 "bug di progetto, rifiuto ad alta voce",
                 (unsigned long long)off, (unsigned long long)need);
        return -1;
    }

    /* 1. embedding lookup (conversione esatta delle sole righe necessarie) */
    for (p = 0; p < seq; p++) {
        const uint16_t *row = m->embed + (size_t)ids[p] * H;
        for (d = 0; d < H; d++) {
            x[p * H + d] = bf16_to_f32(row[d]);
        }
    }

    /* 2. tavole RoPE per le posizioni ASSOLUTE pos0..pos0+seq-1 */
    rope_tabelle_da(cfg, pos0, seq, cos_t, sin_t);

    /* 3. layer transformer: K/V si scrivono DIRETTAMENTE in cache */
    for (l = 0; l < NL; l++) {
        const fw_layer_weights *L = &m->layers[l];
        float *kc = c->k + (l * c->cap + pos0) * KVD;
        float *vc = c->v + (l * c->cap + pos0) * KVD;

        /* 3a. RMSNorm pre-attention */
        rmsnorm(x, L->input_layernorm, seq, H, eps, xnorm, c->norm_w);

        /* 3b. proiezioni Q/K/V CON bias; K e V vanno dritte in cache
         * (posizioni contigue pos0..pos0+seq-1, passo KVD) */
        matmul_bf16_seq(L->q_w, L->q_b, QD, H, xnorm, seq, q, m->scratch, acc);
        matmul_bf16_seq(L->k_w, L->k_b, KVD, H, xnorm, seq, kc, m->scratch, acc);
        matmul_bf16_seq(L->v_w, L->v_b, KVD, H, xnorm, seq, vc, m->scratch, acc);

        /* 3c. RoPE su q (workspace) e su k (IN CACHE, in place) alle
         * posizioni assolute */
        applica_rope(q, kc, seq, cfg, cos_t, sin_t);

        /* 3d. attention GQA causale sulla cache: la posizione locale p
         * (assoluta pos0+p) attendede su [0 .. pos0+p]. Stesso ordine
         * di operazioni di fw_forward (j crescente, max-subtraction,
         * softmax in fp32). */
        for (h = 0; h < NH; h++) {
            size_t g = h / G;
            for (p = 0; p < seq; p++) {
                size_t pa = pos0 + p;
                const float *qp = q + p * QD + h * D;
                float mx = -INFINITY;
                float sum = 0.0f;
                float *op = attn + p * QD + h * D;
                for (j = 0; j <= pa; j++) {
                    const float *kj = c->k + (l * c->cap + j) * KVD + g * D;
                    float s = 0.0f;
                    for (d = 0; d < D; d++) {
                        s += qp[d] * kj[d];
                    }
                    s *= scale;
                    c->scores[j] = s;
                    if (s > mx) {
                        mx = s;
                    }
                }
                for (j = 0; j <= pa; j++) {
                    float e = expf(c->scores[j] - mx);
                    c->scores[j] = e;
                    sum += e;
                }
                for (d = 0; d < D; d++) {
                    op[d] = 0.0f;
                }
                for (j = 0; j <= pa; j++) {
                    const float *vj = c->v + (l * c->cap + j) * KVD + g * D;
                    float w = c->scores[j] / sum;
                    for (d = 0; d < D; d++) {
                        op[d] += w * vj[d];
                    }
                }
            }
        }

        /* 3e. o_proj (senza bias) + residual post-attention */
        matmul_bf16_seq(L->o_w, NULL, H, QD, attn, seq, proj, m->scratch, acc);
        add_inplace(x, proj, seq * H);

        /* 3f. RMSNorm pre-MLP */
        rmsnorm(x, L->post_attention_layernorm, seq, H, eps, xnorm, c->norm_w);

        /* 3g. SwiGLU: down(silu(gate(x)) * up(x)) */
        matmul_bf16_seq(L->gate_w, NULL, I, H, xnorm, seq, gate, m->scratch, acc);
        matmul_bf16_seq(L->up_w, NULL, I, H, xnorm, seq, up, m->scratch, acc);
        for (i = 0; i < seq * I; i++) {
            gate[i] = silu(gate[i]) * up[i];
        }
        matmul_bf16_seq(L->down_w, NULL, H, I, gate, seq, proj, m->scratch, acc);
        add_inplace(x, proj, seq * H);
    }

    /* 4. RMSNorm finale SOLO sull'ultima posizione locale (position-wise:
     * risultato identico, dichiarato) */
    rmsnorm(x + (seq - 1u) * H, m->final_norm, 1u, H, eps, xnorm, c->norm_w);

    /* 5. lm head TIED sull'ultima posizione */
    matmul_bf16_seq(m->embed, NULL, V, H, xnorm, 1u, logits, m->scratch, acc);

    c->len = pos0 + seq;
    return 0;
}
