/*
 * prova_forward.c — banco del gate S2 (docs/DESIGN.md sez. b ed e, M2).
 *
 * S2 (APPROVATA il 26-12-2026, NON si ritocca dopo aver visto i numeri):
 *   top-1 del prossimo token IDENTICO al riferimento transformers su tutti
 *   gli 8 prompt della fixture; scostamento massimo assoluto sui logits
 *   dei top-5 del riferimento <= 0,1. EXIT != 0 quando non e' rispettata.
 *   Il riferimento e' fixture/riferimento.json (transformers 5.27.1 fp32
 *   CPU, pesi pinnati: docs/AMBIENTE.md).
 *
 * Soglie numerate di questo banco:
 *   [S2.0] identita' della fixture: topk == 5, 8 prompt, ogni prompt con
 *          5 top-5 e input_ids non vuoti (la fixture e' pinnata in M0);
 *   [S2.1] per OGNI prompt: argmax dei miei logits == top1.id del
 *          riferimento (in caso di pari merito esatto vince l'id piu'
 *          basso: regola dichiarata; i pari merito esatti in fp32 non si
 *          aspettano);
 *   [S2.2] per OGNI prompt: max |mio_logit[id] - rif_logit[id]| sui 5 id
 *          del top-5 del riferimento <= 0,1 (soglia approvata).
 *
 * Misure stampate ma NON gate in M2 (S3 ed S4 sono M3, dichiarato qui):
 *   - tempo CPU per forward (clock(), single-thread);
 *   - picco RSS del processo. Su Windows il banco usa GetProcessMemoryInfo
 *     (OS API, link -lpsapi) e su Linux /proc/self/status (VmHWM): SCELTA
 *     DICHIARATA qui, il prodotto src/ resta C11 stdlib pura. Il valore
 *     S4 di riferimento (1,5 x parametri x 2 byte) e' stampato a confronto,
 *     informativo: il gate S4 vera' in M3.
 *
 * Limiti dichiarati: nessun tokenizer C in M2 — il testo del top-1
 * OTTENUTO non si decodifica, il confronto e' sugli id (il testo atteso
 * viene dalla fixture). input_ids <= 4096 per prompt, top-k <= 16,
 * prompt <= 64: rifiuto ad alta voce oltre.
 *
 * Uso:  prova_forward <config.json> <model.safetensors> <riferimento.json>
 * EXIT 0 solo se tutto verde; 1 se una soglia S2 fallisce; 2 per uso
 * errato o errore di caricamento (sempre != 0: stampare non e' bloccare).
 */

#include "../src/forward.h"
#include "../src/json_min.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#endif

#define ERR_CAP 512u
#define RIF_MAX_IDS 4096u
#define RIF_MAX_TOPK 16u
#define RIF_MAX_PROMPTS 64u
#define S2_SOGLIA_DELTA 0.1
#define S2_PROMPTS_ATTESI 8u
#define S2_TOPK_ATTESO 5u

typedef struct {
    const char *testo;
    int64_t ids[RIF_MAX_IDS];
    size_t n_ids;
    int64_t top1_id;
    const char *top1_testo;
    int64_t top5_id[RIF_MAX_TOPK];
    double top5_logit[RIF_MAX_TOPK];
    const char *top5_testo[RIF_MAX_TOPK];
    size_t n_top5;
} rif_prompt;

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

/* Picco RSS del processo (scelta dichiarata in testa al file). */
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

/* Stampa una stringa di token escapando i caratteri di controllo (i testi
 * della fixture contengono \n, \", '): la tabella resta leggibile. */
static void stampa_testo(const char *s)
{
    putchar('\'');
    if (s != NULL) {
        for (; *s != '\0'; s++) {
            switch (*s) {
            case '\n': printf("\\n"); break;
            case '\r': printf("\\r"); break;
            case '\t': printf("\\t"); break;
            case '\'': printf("\\'"); break;
            case '\\': printf("\\\\"); break;
            default: putchar((unsigned char)*s); break;
            }
        }
    }
    putchar('\'');
}

/* ------------------------------------------------------------------ */
/* Parsing di fixture/riferimento.json con il parser minimo condiviso  */
/* ------------------------------------------------------------------ */

/* Parsa fixture/riferimento.json. Le stringhe (testi) vivono NELL'ARENA
 * del chiamante: il chiamante la libera solo dopo aver finito di stamparle
 * (in M2 si e' visto un use-after-free per arena liberata troppo presto:
 * registrato in didattica/post-mortem.md). */
static int parse_riferimento(const char *path, jm_arena *ar, rif_prompt *prompts,
                             size_t *n_prompts, char *err, size_t errcap)
{
    char *buf;
    size_t len = 0u;
    jm_val *root, *jprompts, *jtopk;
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
        snprintf(err, errcap, "riferimento: radice non oggetto");
        goto fine;
    }
    /* [S2.0] topk della fixture */
    jtopk = jm_obj_get(root, "topk");
    if (jtopk == NULL || jtopk->type != JM_NUM || !jtopk->is_int ||
        jtopk->inum != (int64_t)S2_TOPK_ATTESO) {
        snprintf(err, errcap,
                 "riferimento: topk atteso %u (fixture pinnata)", (unsigned)S2_TOPK_ATTESO);
        goto fine;
    }
    jprompts = jm_obj_get(root, "prompt");
    if (jprompts == NULL || jprompts->type != JM_ARR) {
        snprintf(err, errcap, "riferimento: chiave 'prompt' mancante o non array");
        goto fine;
    }
    if (jprompts->n_items == 0u || jprompts->n_items > RIF_MAX_PROMPTS) {
        snprintf(err, errcap, "riferimento: %u prompt, fuori dai limiti dichiarati",
                 (unsigned)jprompts->n_items);
        goto fine;
    }
    for (i = 0; i < jprompts->n_items; i++) {
        jm_val *jp = jprompts->items[i];
        jm_val *jids, *jtop1, *jtop5, *jtesto;
        rif_prompt *rp = &prompts[np];
        size_t k;

        if (jp->type != JM_OBJ) {
            snprintf(err, errcap, "riferimento: prompt %u non e' un oggetto", (unsigned)i);
            goto fine;
        }
        memset(rp, 0, sizeof(*rp));
        jtesto = jm_obj_get(jp, "testo");
        rp->testo = (jtesto != NULL && jtesto->type == JM_STR) ? jtesto->str : "?";

        jids = jm_obj_get(jp, "input_ids");
        if (jids == NULL || jids->type != JM_ARR || jids->n_items == 0u ||
            jids->n_items > RIF_MAX_IDS) {
            snprintf(err, errcap,
                     "riferimento: prompt %u input_ids mancanti o oltre il limite "
                     "dichiarato %u", (unsigned)i, (unsigned)RIF_MAX_IDS);
            goto fine;
        }
        rp->n_ids = jids->n_items;
        for (k = 0; k < jids->n_items; k++) {
            jm_val *jid = jids->items[k];
            if (jid->type != JM_NUM || !jid->is_int) {
                snprintf(err, errcap,
                         "riferimento: prompt %u input_ids[%u] non intero",
                         (unsigned)i, (unsigned)k);
                goto fine;
            }
            rp->ids[k] = jid->inum;
        }

        jtop1 = jm_obj_get(jp, "top1");
        if (jtop1 == NULL || jtop1->type != JM_OBJ) {
            snprintf(err, errcap, "riferimento: prompt %u senza top1", (unsigned)i);
            goto fine;
        }
        {
            jm_val *jid = jm_obj_get(jtop1, "id");
            jm_val *jtxt = jm_obj_get(jtop1, "testo");
            if (jid == NULL || jid->type != JM_NUM || !jid->is_int) {
                snprintf(err, errcap, "riferimento: prompt %u top1.id non intero",
                         (unsigned)i);
                goto fine;
            }
            rp->top1_id = jid->inum;
            rp->top1_testo = (jtxt != NULL && jtxt->type == JM_STR) ? jtxt->str : "?";
        }

        jtop5 = jm_obj_get(jp, "top5");
        if (jtop5 == NULL || jtop5->type != JM_ARR ||
            jtop5->n_items == 0u || jtop5->n_items > RIF_MAX_TOPK) {
            snprintf(err, errcap,
                     "riferimento: prompt %u top5 mancante o oltre il limite "
                     "dichiarato %u", (unsigned)i, (unsigned)RIF_MAX_TOPK);
            goto fine;
        }
        rp->n_top5 = jtop5->n_items;
        for (k = 0; k < jtop5->n_items; k++) {
            jm_val *je = jtop5->items[k];
            jm_val *jid, *jlog, *jtxt;
            if (je->type != JM_OBJ) {
                snprintf(err, errcap,
                         "riferimento: prompt %u top5[%u] non oggetto",
                         (unsigned)i, (unsigned)k);
                goto fine;
            }
            jid = jm_obj_get(je, "id");
            jlog = jm_obj_get(je, "logit");
            jtxt = jm_obj_get(je, "testo");
            if (jid == NULL || jid->type != JM_NUM || !jid->is_int ||
                jlog == NULL || jlog->type != JM_NUM) {
                snprintf(err, errcap,
                         "riferimento: prompt %u top5[%u] senza id/logit validi",
                         (unsigned)i, (unsigned)k);
                goto fine;
            }
            rp->top5_id[k] = jid->inum;
            rp->top5_logit[k] = jlog->num;
            rp->top5_testo[k] = (jtxt != NULL && jtxt->type == JM_STR) ? jtxt->str : "?";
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
    char err[ERR_CAP];
    /* statico: ~2 MB di BSS, non stack (lo stack di default di Windows e'
     * ~1 MB: un array locale di questa size farebbe overflow prima di
     * main — bug visto in M2, registrato in didattica/post-mortem.md) */
    static rif_prompt prompts[RIF_MAX_PROMPTS];
    size_t n_prompts = 0u;
    float *logits = NULL;
    size_t p, k;
    double delta_globale = 0.0;
    double tempo_totale = 0.0;
    size_t top1_ok = 0u;
    unsigned long long rss_dopo_load, rss_picco;
    uint64_t params = 0u;
    jm_arena ar_rif; /* le stringhe del riferimento vivono qui: liberata a
                       * OGNI uscita di main dopo il parsing (in M2 si e' visto
                       * un use-after-free per arena liberata troppo presto) */
    ar_rif.head = NULL;

    if (argc != 4) {
        fprintf(stderr,
                "uso: %s <config.json> <model.safetensors> <riferimento.json>\n",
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
    printf("  config: hidden=%llu layer=%llu heads=%llu kv_heads=%llu head_dim=%llu\n",
           (unsigned long long)m.cfg.hidden_size,
           (unsigned long long)m.cfg.num_layers,
           (unsigned long long)m.cfg.num_heads,
           (unsigned long long)m.cfg.num_kv_heads,
           (unsigned long long)m.cfg.head_dim);
    printf("  config: intermediate=%llu vocab=%llu eps=%g rope_theta=%g tied=%d\n",
           (unsigned long long)m.cfg.intermediate_size,
           (unsigned long long)m.cfg.vocab_size,
           m.cfg.rms_norm_eps, m.cfg.rope_theta, m.cfg.tie_word_embeddings);
    printf("  pesi: %u tensori BF16, %llu parametri, %llu byte in RAM\n",
           (unsigned)m.st.ntensors, (unsigned long long)params,
           (unsigned long long)m.st.data_size);
    rss_dopo_load = picco_rss_byte();
    printf("  picco RSS dopo il load: %.1f MiB\n", (double)rss_dopo_load / 1048576.0);

    printf("== parsing riferimento ==\n");
    if (parse_riferimento(argv[3], &ar_rif, prompts, &n_prompts,
                          err, sizeof(err)) != 0) {
        fprintf(stderr, "PARSING RIFERIMENTO FALLITO: %s\n", err);
        jm_arena_free(&ar_rif);
        fw_model_unload(&m);
        return 2;
    }
    {
        char det[128];
        snprintf(det, sizeof(det), "(prompt=%u attesi=%u, topk=%u)",
                 (unsigned)n_prompts, (unsigned)S2_PROMPTS_ATTESI,
                 (unsigned)S2_TOPK_ATTESO);
        check(n_prompts == S2_PROMPTS_ATTESI, "[S2.0] identita' della fixture", det);
    }
    for (p = 0; p < n_prompts; p++) {
        if (prompts[p].n_top5 != S2_TOPK_ATTESO) {
            char det[128];
            snprintf(det, sizeof(det), "(prompt %u ha %u top-5, attesi %u)",
                     (unsigned)p, (unsigned)prompts[p].n_top5,
                     (unsigned)S2_TOPK_ATTESO);
            check(0, "[S2.0] top-5 per prompt", det);
        }
    }

    logits = (float *)malloc((size_t)m.cfg.vocab_size * sizeof(float));
    if (logits == NULL) {
        fprintf(stderr, "memoria esaurita per i logits\n");
        jm_arena_free(&ar_rif);
        fw_model_unload(&m);
        return 2;
    }

    /* gli id del riferimento indicizzano i logits: validazione ad alta voce */
    for (p = 0; p < n_prompts; p++) {
        if (prompts[p].top1_id < 0 ||
            (uint64_t)prompts[p].top1_id >= m.cfg.vocab_size) {
            fprintf(stderr, "riferimento: prompt %u top1.id fuori vocab\n",
                    (unsigned)p);
            free(logits);
            jm_arena_free(&ar_rif);
            fw_model_unload(&m);
            return 2;
        }
        for (k = 0; k < prompts[p].n_top5; k++) {
            if (prompts[p].top5_id[k] < 0 ||
                (uint64_t)prompts[p].top5_id[k] >= m.cfg.vocab_size) {
                fprintf(stderr, "riferimento: prompt %u top5 id fuori vocab\n",
                        (unsigned)p);
                free(logits);
                jm_arena_free(&ar_rif);
                fw_model_unload(&m);
                return 2;
            }
        }
    }

    printf("== forward + confronto S2 per prompt ==\n");
    for (p = 0; p < n_prompts; p++) {
        rif_prompt *rp = &prompts[p];
        clock_t t0, t1;
        double secs;
        size_t my_top1 = 0u;
        float my_top1_val;
        double delta_max = 0.0;
        char det[256];

        printf("--- prompt %u/%u: %s (seq=%u) ---\n", (unsigned)(p + 1u),
               (unsigned)n_prompts, rp->testo, (unsigned)rp->n_ids);

        t0 = clock();
        if (fw_forward(&m, rp->ids, rp->n_ids, logits, err, sizeof(err)) != 0) {
            fprintf(stderr, "FORWARD FALLITO sul prompt %u: %s\n", (unsigned)p, err);
            free(logits);
            jm_arena_free(&ar_rif);
            fw_model_unload(&m);
            return 2;
        }
        t1 = clock();
        secs = (double)(t1 - t0) / (double)CLOCKS_PER_SEC;
        tempo_totale += secs;

        /* mio top-1 (argmax; pari merito esatto -> id piu' basso) */
        my_top1_val = logits[0];
        for (k = 1; k < (size_t)m.cfg.vocab_size; k++) {
            if (logits[k] > my_top1_val) {
                my_top1_val = logits[k];
                my_top1 = k;
            }
        }

        /* delta sui top-5 DEL RIFERIMENTO */
        for (k = 0; k < rp->n_top5; k++) {
            double d = (double)logits[rp->top5_id[k]] - rp->top5_logit[k];
            if (d < 0.0) {
                d = -d;
            }
            if (d > delta_max) {
                delta_max = d;
            }
        }
        if (delta_max > delta_globale) {
            delta_globale = delta_max;
        }

        printf("  top-1 atteso:   id=%" PRId64 " testo=", rp->top1_id);
        stampa_testo(rp->top1_testo);
        printf("\n  top-1 ottenuto: id=%u\n", (unsigned)my_top1);
        snprintf(det, sizeof(det), "(atteso=%" PRId64 " ottenuto=%u)",
                 rp->top1_id, (unsigned)my_top1);
        check((int64_t)my_top1 == rp->top1_id, "[S2.1] top-1 identico", det);
        if ((int64_t)my_top1 == rp->top1_id) {
            top1_ok++;
        }
        snprintf(det, sizeof(det), "(delta_max=%.6g soglia<=%g)", delta_max,
                 S2_SOGLIA_DELTA);
        check(delta_max <= S2_SOGLIA_DELTA, "[S2.2] delta max sui top-5", det);

        printf("  dettaglio top-5 del riferimento (id: atteso -> mio, |delta|):\n");
        for (k = 0; k < rp->n_top5; k++) {
            double d = (double)logits[rp->top5_id[k]] - rp->top5_logit[k];
            if (d < 0.0) {
                d = -d;
            }
            printf("    id=%-7" PRId64 " %12.6f -> %12.6f  (%.3g)  ",
                   rp->top5_id[k], rp->top5_logit[k],
                   (double)logits[rp->top5_id[k]], d);
            stampa_testo(rp->top5_testo[k]);
            printf("\n");
        }
        printf("  tempo forward: %.3f s (CPU, single-thread)\n", secs);
    }

    rss_picco = picco_rss_byte();
    printf("== riepilogo ==\n");
    printf("  prompt con top-1 identico: %u/%u\n", (unsigned)top1_ok,
           (unsigned)n_prompts);
    printf("  delta max complessiva sui top-5: %.6g (soglia <= %g)\n",
           delta_globale, S2_SOGLIA_DELTA);
    printf("  tempo totale forward: %.3f s (CPU) su %u prompt\n", tempo_totale,
           (unsigned)n_prompts);
    printf("  picco RSS processo: %.1f MiB (dopo load %.1f MiB)\n",
           (double)rss_picco / 1048576.0, (double)rss_dopo_load / 1048576.0);
    {
        /* riferimento S4 (M3): 1,5 x parametri x 2 byte — INFORMATIVO qui */
        double s4_rif = 1.5 * (double)params * 2.0;
        printf("  riferimento S4 (informativo, il gate e' M3): 1,5 x %llu params "
               "x 2 byte = %.1f MiB\n", (unsigned long long)params,
               s4_rif / 1048576.0);
    }

    free(logits);
    jm_arena_free(&ar_rif);
    fw_model_unload(&m);

    if (fallimenti > 0) {
        printf("ESITO S2: ROSSO (%u soglie fallite) — EXIT 1\n", fallimenti);
        return 1;
    }
    printf("ESITO S2: VERDE — EXIT 0\n");
    return 0;
}
