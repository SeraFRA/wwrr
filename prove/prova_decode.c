/*
 * prova_decode.c — banco dei gate M3 di wwrr (docs/M3.md, preregistrati
 * in quel file PRIMA del codice).
 *
 * Gate (tutti EXIT != 0 se falliscono):
 *   [M3.0] identita' della fixture di generazione: 8 prompt, n_tokens==32,
 *          ogni prompt con input_ids non vuoti ed esattamente n_tokens id
 *          attesi;
 *   [M3.1] correttezza del decoding: i token generati devono essere
 *          IDENTICI a fixture/generazione_riferimento.json su tutti gli
 *          8 prompt x n_tokens token; il banco conta i match per prompt e
 *          la posizione della prima divergenza;
 *   [M3.2] coerenza del prefill con cache: logits di fw_forward_cached
 *          (cammino M3) contro fw_forward (cammino M2) sullo stesso
 *          prompt, delta max su tutto il vocabolario <= 1e-6;
 *   [M3.3] workspace riusato: il puntatore c->ws non cambia mai
 *          (verificato dal prodotto a ogni passo in dec_greedy e qui
 *          da una chiamata all'altra);
 *   [S4]   picco RSS <= 1,5 x parametri x 2 byte (soglia calcolata dai
 *          parametri contati al load, nessun numero scritto a mano),
 *          misurato con GetProcessMemoryInfo (PeakWorkingSetSize) come
 *          in M2 — OS API dichiarata qui, il prodotto src/ resta C11
 *          stdlib. Il picco e' letto a fine run: copre load + 8 x
 *          (prefill+decoding) + verifiche [M3.2] (upper bound
 *          dichiarato del «durante prefill+decoding»).
 *
 * Misure stampate per S3 (il verdetto S3 contro llama.cpp e' in
 * prove/gate_m3.sh + strumenti/misura_s3.py): per ogni prompt t_prefill
 * e t_decode (clock(), CPU, single-thread) dentro l'UNICA esecuzione del
 * banco (dichiarato: nessun run di warm-up, prompt in ordine di fixture,
 * processo unico dopo il load), piu' la riga machine-readable
 * «S3PROMPT <idx> <n_ids> <t_prefill> <t_decode> <n_tokens> <match».
 *
 * Dimensione della cache (dichiarata): cap = somma su tutti i prompt di
 * (n_ids + n_tokens) + max n_ids. Margine voluto: un eventuale stato
 * che trabocca fra prompt (mutante «cache non azzerata») si manifesta
 * come token sbagliati al gate [M3.1] invece che come refusal di
 * capienza; il consumo vero di una generazione e' n_ids + n_tokens - 1
 * posizioni (prefill + N-1 forward di decoding: il token N esce dai
 * logits senza un suo forward). ws_chunk = max n_ids (il prefill e' la
 * chiamata piu' grande; i passi di decoding ne usano 1).
 *
 * Limiti dichiarati: nessun tokenizer C (si parte dagli input_ids della
 * fixture); prompt <= 64, input_ids <= 4096, n_tokens <= 256: rifiuto ad
 * alta voce oltre. Le stringhe della fixture vivono nell'arena del
 * chiamante (liberata a OGNI uscita dopo il parsing: lezione M2).
 *
 * Uso:  prova_decode <config.json> <model.safetensors> <generazione_riferimento.json>
 * EXIT 0 solo se tutto verde; 1 se un gate fallisce; 2 per uso errato o
 * errore di caricamento/parsing (sempre != 0: stampare non e' bloccare).
 */

#include "../src/decode.h"
#include "../src/forward.h"
#include "../src/json_min.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#endif

#define ERR_CAP 512u
#define GEN_MAX_IDS 4096u
#define GEN_MAX_PROMPTS 64u
#define GEN_MAX_TOKENS 256u
#define M3_N_ATTESO 32u
#define M3_PROMPTS_ATTESI 8u
#define M3_DELTA_PREFILL 1e-6

typedef struct {
    const char *testo;
    int64_t ids[GEN_MAX_IDS];
    size_t n_ids;
    int64_t attesi[GEN_MAX_TOKENS];
    size_t n_attesi;
} gen_prompt;

static int fallimenti = 0;

static void check(int cond, const char *etichetta, const char *dettaglio)
{
    if (cond) {
        printf("  [OK]     %s %s\n", etichetta, dettaglio);
    } else {
        printf("  [FALLITO] %s %s\n", etichetta, dettaglio);
        fallimenti++;
    }
}

/* Picco RSS del processo (stessa scelta dichiarata di M2). */
static unsigned long long picco_rss_byte(void)
{
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc;
    memset(&pmc, 0, sizeof(pmc));
    pmc.cb = sizeof(pmc);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return 0u;
    }
    return (unsigned long long)pmc.PeakWorkingSetSize;
#else
    FILE *f = fopen("/proc/self/status", "r");
    char riga[256];
    unsigned long long kb = 0u;
    if (f == NULL) {
        return 0u;
    }
    while (fgets(riga, sizeof(riga), f) != NULL) {
        if (sscanf(riga, "VmHWM: %llu kB", &kb) == 1) {
            break;
        }
    }
    fclose(f);
    return kb * 1024ull;
#endif
}

/* ------------------------------------------------------------------ */
/* Parsing di fixture/generazione_riferimento.json (parser json_min)   */
/* ------------------------------------------------------------------ */

/* Le stringhe vivono NELL'ARENA del chiamante: il chiamante la libera
 * solo dopo aver finito (lezione M2, registrata in post-mortem). */
static int parse_generazione(const char *path, jm_arena *ar, gen_prompt *prompts,
                             size_t *n_prompts, size_t *n_tokens,
                             char *err, size_t errcap)
{
    char *buf;
    size_t len = 0u;
    jm_val *root, *jprompts, *jnt;
    size_t i, np = 0u;
    int rc = -1;

    buf = jm_slurp(path, &len, err, errcap);
    if (buf == NULL) {
        return -1;
    }
    root = jm_parse(buf, len, ar, err, errcap);
    if (root == NULL) {
        goto fine;
    }
    if (root->type != JM_OBJ) {
        snprintf(err, errcap, "generazione: radice non oggetto");
        goto fine;
    }
    jnt = jm_obj_get(root, "n_tokens");
    if (jnt == NULL || jnt->type != JM_NUM || !jnt->is_int ||
        jnt->inum <= 0 || jnt->inum > (int64_t)GEN_MAX_TOKENS) {
        snprintf(err, errcap,
                 "generazione: n_tokens mancante o fuori da [1, %u]",
                 (unsigned)GEN_MAX_TOKENS);
        goto fine;
    }
    *n_tokens = (size_t)jnt->inum;

    jprompts = jm_obj_get(root, "prompt");
    if (jprompts == NULL || jprompts->type != JM_ARR ||
        jprompts->n_items == 0u || jprompts->n_items > GEN_MAX_PROMPTS) {
        snprintf(err, errcap,
                 "generazione: chiave 'prompt' mancante o fuori dai limiti "
                 "dichiarati [1, %u]", (unsigned)GEN_MAX_PROMPTS);
        goto fine;
    }
    for (i = 0; i < jprompts->n_items; i++) {
        jm_val *jp = jprompts->items[i];
        jm_val *jids, *jgen, *jtesto;
        gen_prompt *gp = &prompts[np];
        size_t k;

        if (jp->type != JM_OBJ) {
            snprintf(err, errcap, "generazione: prompt %u non e' un oggetto",
                     (unsigned)i);
            goto fine;
        }
        memset(gp, 0, sizeof(*gp));
        jtesto = jm_obj_get(jp, "testo");
        gp->testo = (jtesto != NULL && jtesto->type == JM_STR) ? jtesto->str : "?";

        jids = jm_obj_get(jp, "input_ids");
        if (jids == NULL || jids->type != JM_ARR || jids->n_items == 0u ||
            jids->n_items > GEN_MAX_IDS) {
            snprintf(err, errcap,
                     "generazione: prompt %u input_ids mancanti o oltre il limite "
                     "dichiarato %u", (unsigned)i, (unsigned)GEN_MAX_IDS);
            goto fine;
        }
        gp->n_ids = jids->n_items;
        for (k = 0; k < jids->n_items; k++) {
            jm_val *jid = jids->items[k];
            if (jid->type != JM_NUM || !jid->is_int) {
                snprintf(err, errcap,
                         "generazione: prompt %u input_ids[%u] non intero",
                         (unsigned)i, (unsigned)k);
                goto fine;
            }
            gp->ids[k] = jid->inum;
        }

        jgen = jm_obj_get(jp, "generati");
        if (jgen == NULL || jgen->type != JM_ARR || jgen->n_items == 0u ||
            jgen->n_items > GEN_MAX_TOKENS) {
            snprintf(err, errcap,
                     "generazione: prompt %u 'generati' mancante o oltre il limite "
                     "dichiarato %u", (unsigned)i, (unsigned)GEN_MAX_TOKENS);
            goto fine;
        }
        gp->n_attesi = jgen->n_items;
        for (k = 0; k < jgen->n_items; k++) {
            jm_val *jid = jgen->items[k];
            if (jid->type != JM_NUM || !jid->is_int) {
                snprintf(err, errcap,
                         "generazione: prompt %u generati[%u] non intero",
                         (unsigned)i, (unsigned)k);
                goto fine;
            }
            gp->attesi[k] = jid->inum;
        }
        np++;
    }
    *n_prompts = np;
    rc = 0;

fine:
    free(buf);
    /* NOTA: l'arena NON si libera qui (le stringhe servono al chiamante) */
    return rc;
}

/* ------------------------------------------------------------------ */
/* Banco                                                               */
/* ------------------------------------------------------------------ */

int main(int argc, char **argv)
{
    fw_model m;
    fw_kvcache cache;
    char err[ERR_CAP];
    /* statico: gli array grandi stanno in BSS, non nello stack di
     * Windows (~1 MB: lezione M2, registrata in post-mortem) */
    static gen_prompt prompts[GEN_MAX_PROMPTS];
    size_t n_prompts = 0u, n_tokens = 0u;
    float *logits_m2 = NULL, *logits_cache = NULL;
    int64_t *gen = NULL;
    size_t p, k;
    size_t max_ids = 0u, somma_pos = 0u, cap = 0u;
    uint64_t params = 0u;
    unsigned long long rss_dopo_load, rss_picco;
    jm_arena ar_gen;
    size_t match_tot = 0u, confronti_tot = 0u;
    double delta_m32_max = 0.0;
    char det[256];

    ar_gen.head = NULL;
    memset(&cache, 0, sizeof(cache));

    if (argc != 4) {
        fprintf(stderr,
                "uso: %s <config.json> <model.safetensors> <generazione_riferimento.json>\n",
                argv[0]);
        return 2;
    }

    printf("== caricamento modello (config + pesi BF16 in RAM) ==\n");
    if (fw_model_load(argv[1], argv[2], &m, err, sizeof(err)) != 0) {
        fprintf(stderr, "CARICAMENTO FALLITO: %s\n", err);
        return 2;
    }
    for (p = 0; p < m.st.ntensors; p++) {
        params += m.st.tensors[p].nelements;
    }
    printf("  pesi: %u tensori BF16, %llu parametri, %llu byte in RAM\n",
           (unsigned)m.st.ntensors, (unsigned long long)params,
           (unsigned long long)m.st.data_size);
    rss_dopo_load = picco_rss_byte();
    printf("  picco RSS dopo il load: %.1f MiB\n", (double)rss_dopo_load / 1048576.0);

    printf("== parsing fixture di generazione ==\n");
    if (parse_generazione(argv[3], &ar_gen, prompts, &n_prompts, &n_tokens,
                          err, sizeof(err)) != 0) {
        fprintf(stderr, "PARSING FALLITO: %s\n", err);
        jm_arena_free(&ar_gen);
        fw_model_unload(&m);
        return 2;
    }
    snprintf(det, sizeof(det), "(prompt=%u attesi=%u)", (unsigned)n_prompts,
             (unsigned)M3_PROMPTS_ATTESI);
    check(n_prompts == M3_PROMPTS_ATTESI, "[M3.0] numero di prompt", det);
    snprintf(det, sizeof(det), "(n_tokens=%u atteso=%u)", (unsigned)n_tokens,
             (unsigned)M3_N_ATTESO);
    check(n_tokens == M3_N_ATTESO, "[M3.0] n_tokens della fixture", det);
    for (p = 0; p < n_prompts; p++) {
        snprintf(det, sizeof(det), "(prompt %u: %u id attesi, n_tokens=%u)",
                 (unsigned)p, (unsigned)prompts[p].n_attesi, (unsigned)n_tokens);
        check(prompts[p].n_attesi == n_tokens, "[M3.0] id attesi per prompt", det);
    }
    /* gli id indicizzano embed/logits: validazione ad alta voce */
    for (p = 0; p < n_prompts; p++) {
        for (k = 0; k < prompts[p].n_ids; k++) {
            if (prompts[p].ids[k] < 0 ||
                (uint64_t)prompts[p].ids[k] >= m.cfg.vocab_size) {
                fprintf(stderr, "fixture: prompt %u input id fuori vocab\n",
                        (unsigned)p);
                jm_arena_free(&ar_gen);
                fw_model_unload(&m);
                return 2;
            }
        }
        for (k = 0; k < prompts[p].n_attesi; k++) {
            if (prompts[p].attesi[k] < 0 ||
                (uint64_t)prompts[p].attesi[k] >= m.cfg.vocab_size) {
                fprintf(stderr, "fixture: prompt %u id atteso fuori vocab\n",
                        (unsigned)p);
                jm_arena_free(&ar_gen);
                fw_model_unload(&m);
                return 2;
            }
        }
    }

    /* dimensioni della cache (formula dichiarata in testa al file) */
    for (p = 0; p < n_prompts; p++) {
        if (prompts[p].n_ids > max_ids) {
            max_ids = prompts[p].n_ids;
        }
        somma_pos += prompts[p].n_ids + n_tokens;
    }
    cap = somma_pos + max_ids;
    printf("== cache KV fp32 + workspace riusato ==\n");
    if (fw_kvcache_init(&m, cap, max_ids, &cache, err, sizeof(err)) != 0) {
        fprintf(stderr, "INIT CACHE FALLITA: %s\n", err);
        jm_arena_free(&ar_gen);
        fw_model_unload(&m);
        return 2;
    }
    printf("  dtype cache: fp32 (dichiarato); layout [layer][pos][kv_dim]\n");
    printf("  cap=%llu (= somma posizioni fixture %llu + max prompt %llu; consumo "
           "vero di una generazione max(n_ids)+N-1=%llu)\n",
           (unsigned long long)cap, (unsigned long long)somma_pos,
           (unsigned long long)max_ids,
           (unsigned long long)(max_ids + n_tokens - 1u));
    printf("  memoria cache K+V: %llu layer x %llu pos x %llu kv_dim x 2 x 4 byte "
           "= %.2f MiB\n",
           (unsigned long long)m.cfg.num_layers, (unsigned long long)cap,
           (unsigned long long)m.cfg.kv_dim,
           (double)((double)m.cfg.num_layers * (double)cap *
                    (double)m.cfg.kv_dim * 2.0 * 4.0) / 1048576.0);
    printf("  workspace riusato: %llu float = %.2f MiB (chunk=%llu posizioni, "
           "area fissa H+cap+V; mai riallocato per token)\n",
           (unsigned long long)cache.ws_floats,
           (double)((double)cache.ws_floats * 4.0) / 1048576.0,
           (unsigned long long)cache.ws_chunk);

    logits_m2 = (float *)malloc((size_t)m.cfg.vocab_size * sizeof(float));
    logits_cache = (float *)malloc((size_t)m.cfg.vocab_size * sizeof(float));
    gen = (int64_t *)malloc(n_tokens * sizeof(int64_t));
    if (logits_m2 == NULL || logits_cache == NULL || gen == NULL) {
        fprintf(stderr, "memoria esaurita per i buffer del banco\n");
        free(logits_m2);
        free(logits_cache);
        free(gen);
        fw_kvcache_free(&cache);
        jm_arena_free(&ar_gen);
        fw_model_unload(&m);
        return 2;
    }

    /* FASE 1: run di correttezza + tempi (UNICA esecuzione, dichiarata) */
    printf("== decoding greedy per prompt ([M3.1] correttezza + tempi S3) ==\n");
    for (p = 0; p < n_prompts; p++) {
        gen_prompt *gp = &prompts[p];
        dec_times tm;
        float *ws_prima = cache.ws;
        size_t match = 0u;
        size_t prima_div = (size_t)-1;

        printf("--- prompt %u/%u: %s (seq=%u) ---\n", (unsigned)(p + 1u),
               (unsigned)n_prompts, gp->testo, (unsigned)gp->n_ids);
        memset(&tm, 0, sizeof(tm));
        if (dec_greedy(&m, &cache, gp->ids, gp->n_ids, n_tokens, gen, &tm,
                       err, sizeof(err)) != 0) {
            printf("  ERRORE DEL MOTORE: %s\n", err);
            check(0, "[M3.1] decoding completato", "errore del motore");
            continue;
        }
        snprintf(det, sizeof(det), "(puntatore c->ws invariato nella generazione)");
        check(cache.ws == ws_prima, "[M3.3] workspace riusato", det);

        for (k = 0; k < n_tokens; k++) {
            if (gen[k] == gp->attesi[k]) {
                match++;
            } else if (prima_div == (size_t)-1) {
                prima_div = k;
            }
        }
        match_tot += match;
        confronti_tot += n_tokens;
        if (prima_div == (size_t)-1) {
            snprintf(det, sizeof(det), "(match=%u/%u)", (unsigned)match,
                     (unsigned)n_tokens);
        } else {
            snprintf(det, sizeof(det),
                     "(match=%u/%u, prima divergenza indice %u: atteso %" PRId64
                     " ottenuto %" PRId64 ")",
                     (unsigned)match, (unsigned)n_tokens, (unsigned)prima_div,
                     gp->attesi[prima_div], gen[prima_div]);
        }
        check(match == n_tokens, "[M3.1] token identici al riferimento", det);

        printf("  generati: ");
        for (k = 0; k < n_tokens; k++) {
            printf("%" PRId64 "%s", gen[k], k + 1u < n_tokens ? " " : "");
        }
        printf("\n");
        if (prima_div != (size_t)-1) {
            printf("  attesi  : ");
            for (k = 0; k < n_tokens; k++) {
                printf("%" PRId64 "%s", gp->attesi[k], k + 1u < n_tokens ? " " : "");
            }
            printf("\n");
        }
        printf("  t_prefill=%.6f s (%u token, %.3f tok/s)  t_decode=%.6f s "
               "(%u forward + %u argmax, %.3f tok/s)\n",
               tm.t_prefill_s, (unsigned)tm.n_prefill,
               tm.t_prefill_s > 0.0 ? (double)tm.n_prefill / tm.t_prefill_s : 0.0,
               tm.t_decode_s, (unsigned)tm.n_forward_decode, (unsigned)n_tokens,
               tm.t_decode_s > 0.0 ? (double)n_tokens / tm.t_decode_s : 0.0);
        /* riga machine-readable per strumenti/misura_s3.py */
        printf("S3PROMPT %u %u %.6f %.6f %u %u\n", (unsigned)p,
               (unsigned)gp->n_ids, tm.t_prefill_s, tm.t_decode_s,
               (unsigned)n_tokens, (unsigned)match);
    }

    /* FASE 2: [M3.2] coerenza del prefill con cache vs forward M2.
     * Qui la banca possiede la cache (azzera len a ogni prompt):
     * dichiarato. */
    printf("== [M3.2] coerenza prefill con cache vs forward M2 ==\n");
    for (p = 0; p < n_prompts; p++) {
        gen_prompt *gp = &prompts[p];
        double dmax = 0.0;

        if (fw_forward(&m, gp->ids, gp->n_ids, logits_m2, err, sizeof(err)) != 0) {
            fprintf(stderr, "FORWARD M2 FALLITO sul prompt %u: %s\n",
                    (unsigned)p, err);
            free(logits_m2);
            free(logits_cache);
            free(gen);
            fw_kvcache_free(&cache);
            jm_arena_free(&ar_gen);
            fw_model_unload(&m);
            return 2;
        }
        cache.len = 0u;
        if (fw_forward_cached(&m, &cache, gp->ids, gp->n_ids, logits_cache,
                              err, sizeof(err)) != 0) {
            fprintf(stderr, "FORWARD CACHED FALLITO sul prompt %u: %s\n",
                    (unsigned)p, err);
            free(logits_m2);
            free(logits_cache);
            free(gen);
            fw_kvcache_free(&cache);
            jm_arena_free(&ar_gen);
            fw_model_unload(&m);
            return 2;
        }
        for (k = 0; k < (size_t)m.cfg.vocab_size; k++) {
            double d = (double)logits_cache[k] - (double)logits_m2[k];
            if (d < 0.0) {
                d = -d;
            }
            if (d > dmax) {
                dmax = d;
            }
        }
        if (dmax > delta_m32_max) {
            delta_m32_max = dmax;
        }
        snprintf(det, sizeof(det), "(prompt %u: delta max=%.3g soglia<=%g)",
                 (unsigned)p, dmax, M3_DELTA_PREFILL);
        check(dmax <= M3_DELTA_PREFILL, "[M3.2] delta prefill cache vs M2", det);
    }

    /* [S4] picco RSS (letto a fine run: upper bound dichiarato) */
    rss_picco = picco_rss_byte();
    printf("== [S4] memoria ==\n");
    {
        double soglia_byte = 1.5 * (double)params * 2.0;
        snprintf(det, sizeof(det),
                 "(picco=%.1f MiB, soglia=1,5 x %llu x 2 byte=%.1f MiB)",
                 (double)rss_picco / 1048576.0, (unsigned long long)params,
                 soglia_byte / 1048576.0);
        check((double)rss_picco <= soglia_byte,
              "[S4] picco RSS <= 1,5 x parametri x 2 byte", det);
        printf("  picco RSS processo: %.1f MiB (dopo load %.1f MiB)\n",
               (double)rss_picco / 1048576.0, (double)rss_dopo_load / 1048576.0);
    }

    printf("== riepilogo ==\n");
    printf("  token identici al riferimento: %u/%u\n", (unsigned)match_tot,
           (unsigned)confronti_tot);
    printf("  delta max [M3.2] su tutto il vocabolario: %.3g (soglia <= %g)\n",
           delta_m32_max, M3_DELTA_PREFILL);

    free(logits_m2);
    free(logits_cache);
    free(gen);
    fw_kvcache_free(&cache);
    jm_arena_free(&ar_gen);
    fw_model_unload(&m);

    if (fallimenti > 0) {
        printf("ESITO M3: ROSSO (%u soglie fallite) — EXIT 1\n", fallimenti);
        return 1;
    }
    printf("ESITO M3: VERDE — EXIT 0\n");
    return 0;
}
