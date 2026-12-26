/*
 * prova_loader.c — banco del gate S1 (docs/DESIGN.md sez. b e sez. e, M1).
 *
 * S1 (approvata): «Loader: numero di tensori caricati == numero di tensori
 * dichiarati nell'header safetensors, shape corrispondenti; file troncato o
 * corrotto rifiutato ad alta voce, non accettato in silenzio» — EXIT != 0.
 *
 * Il banco e' tarato sul FILE PINNATO weights/model.safetensors
 * (Qwen/Qwen2.5-0.5B, revision 060db6499f32faf8b98477b0a26969ef7d8b9987,
 * sha256 in docs/AMBIENTE.md). Le soglie numerate sotto sono state verificate
 * INDIPENDENTEMENTE dal loader C il 2026-12-26 con Python (parser JSON proprio
 * + libreria safetensors): 290 tensori, 494032768 parametri dalle shape,
 * coherence col size del file (494032768 x 2 byte BF16 + 8 + 32280 = size).
 *
 * Soglie numerate (ogni asserzione quantitativa ha la sua soglia):
 *   [S1.0] identita' del file: file_size == 988097824, header_size == 32280,
 *          data_size == 988065536;
 *   [S1.1] numero tensori caricati == 290;
 *   [S1.2] totale parametri (prodotto delle shape) == 494032768;
 *   [S1.3] dtype: BF16 == 290 e nessun altro dtype; per OGNI tensore
 *          (off_end - off_begin) == nelements * 2 (R4 riverificata dal banco);
 *   [S1.4] sonde sul cammino dati (un gate che prova un cammino solo non e'
 *          un gate): model.norm.weight letto PER INTERO (1792 byte) e primi
 *          16 byte == ef40d940e440dc40d140d540db40d440; primi 16 byte di
 *          model.embed_tokens.weight == 25bc2c3d223c6d3ae2bc1abbb7baa3bc.
 *          Valori estratti con Python dal file pinnato il 2026-12-26: se il
 *          loader leggesse dall'offset sbagliato, i byte non coinciderebbero;
 *   [S1.5] copertura R6 riverificata dal banco: primo begin == 0 e ultimo
 *          end == data_size (ordinamento per begin).
 *
 * Uso:
 *   prova_loader <file>
 *       Carica, stampa il riepilogo e applica le soglie [S1.0]-[S1.5].
 *       EXIT 0 solo se tutto verde; ogni rifiuto e' stampato AD ALTA VOCE
 *       su stderr e esce con EXIT != 0.
 *   prova_loader --gate <reale> <mutante1> <mutante2> <mutante3>
 *       Il banco completo: il file reale deve essere VERDE, OGNI mutante
 *       deve essere RIFIUTATO (rosso). EXIT != 0 se un'aspettativa fallisce
 *       (reale rosso, o un mutante accettato in silenzio).
 *
 * I mutanti si creano FUORI dall'albero con strumenti/crea_mutanti.py
 * (default /c/tmp/wwrr-mutanti); il runner e' prove/gate_s1.sh.
 */

#include "../src/safetensors.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ERR_CAP 512u

/* Valori del file pinnato, verificati indipendentemente (vedi testa). */
#define PIN_FILE_SIZE 988097824ULL
#define PIN_HEADER_SIZE 32280ULL
#define PIN_DATA_SIZE 988065536ULL
#define PIN_NTENSORS 290u
#define PIN_PARAMS 494032768ULL
#define PIN_N_BF16 290u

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

static const st_tensor *trova(const st_model *m, const char *name)
{
    size_t i;
    for (i = 0; i < m->ntensors; i++) {
        if (strcmp(m->tensors[i].name, name) == 0) {
            return &m->tensors[i];
        }
    }
    return NULL;
}

static int esadecimale_uguale(const unsigned char *buf, size_t n,
                              const char *hex_atteso)
{
    size_t i;
    if (strlen(hex_atteso) != n * 2u) {
        return 0;
    }
    for (i = 0; i < n; i++) {
        unsigned byte;
        if (sscanf(hex_atteso + i * 2u, "%2x", &byte) != 1) {
            return 0;
        }
        if (buf[i] != (unsigned char)byte) {
            return 0;
        }
    }
    return 1;
}

/* Carica un file e stampa il riepilogo. Ritorna 0 se il loader lo accetta,
 * 1 se lo rifiuta (messaggio ad alta voce gia' stampato su stderr). */
static int carica_e_riepiloga(const char *path, st_model *m)
{
    char err[ERR_CAP];
    size_t i;
    uint64_t totali[ST_DTYPE_UNKNOWN + 1];
    uint64_t params = 0u;

    memset(totali, 0, sizeof(totali));
    if (st_load(path, m, err, sizeof(err)) != 0) {
        fprintf(stderr, "RIFIUTO AD ALTA VOCE: %s\n  -> %s\n", path, err);
        return 1;
    }
    for (i = 0; i < m->ntensors; i++) {
        totali[m->tensors[i].dtype]++;
        params += m->tensors[i].nelements;
    }
    printf("File: %s\n", path);
    printf("  file_size   = %" PRIu64 " byte\n", m->file_size);
    printf("  header_size = %" PRIu64 " byte\n", m->header_size);
    printf("  data_size   = %" PRIu64 " byte\n", m->data_size);
    printf("  tensori     = %u\n", (unsigned)m->ntensors);
    printf("  parametri (dalle shape) = %" PRIu64 "\n", params);
    printf("  dtype counts:");
    for (i = 0; i < (size_t)ST_DTYPE_UNKNOWN; i++) {
        if (totali[i] > 0u) {
            printf(" %s=%" PRIu64, st_dtype_name((st_dtype)i), totali[i]);
        }
    }
    printf("\n");
    return 0;
}

/* Le soglie numerate [S1.0]-[S1.5] sul file pinnato. */
static void applica_soglie(const char *path, const st_model *m)
{
    char err[ERR_CAP];
    size_t i;
    uint64_t params = 0u;
    uint64_t n_bf16 = 0u;
    int r4_ok = 1;
    const st_tensor *norm;
    const st_tensor *embed;
    unsigned char buf[1792];
    static const char hex_norm[33] = "ef40d940e440dc40d140d540db40d440";
    static const char hex_embed[33] = "25bc2c3d223c6d3ae2bc1abbb7baa3bc";

    printf("Soglie numerate sul file pinnato:\n");

    {
        char det[256];
        snprintf(det, sizeof(det),
                 "(file_size=%" PRIu64 " header=%" PRIu64 " data=%" PRIu64 ")",
                 m->file_size, m->header_size, m->data_size);
        check(m->file_size == PIN_FILE_SIZE && m->header_size == PIN_HEADER_SIZE &&
                  m->data_size == PIN_DATA_SIZE,
              "[S1.0] identita' del file pinnato", det);
    }
    {
        char det[128];
        snprintf(det, sizeof(det), "(caricati=%u attesi=%u)",
                 (unsigned)m->ntensors, (unsigned)PIN_NTENSORS);
        check(m->ntensors == PIN_NTENSORS, "[S1.1] numero tensori == header", det);
    }
    for (i = 0; i < m->ntensors; i++) {
        params += m->tensors[i].nelements;
        if (m->tensors[i].dtype == ST_DTYPE_BF16) {
            n_bf16++;
        }
        if (m->tensors[i].off_end - m->tensors[i].off_begin !=
            m->tensors[i].nelements * st_dtype_size(m->tensors[i].dtype)) {
            r4_ok = 0;
        }
    }
    {
        char det[128];
        snprintf(det, sizeof(det), "(conteggio=%" PRIu64 " atteso=%" PRIu64 ")",
                 params, (uint64_t)PIN_PARAMS);
        check(params == PIN_PARAMS, "[S1.2] totale parametri dalle shape", det);
    }
    {
        char det[160];
        snprintf(det, sizeof(det), "(BF16=%" PRIu64 " attesi=%u, R4 per-tensore %s)",
                 n_bf16, (unsigned)PIN_N_BF16, r4_ok ? "ok" : "VIOLATA");
        check(n_bf16 == PIN_N_BF16 && n_bf16 == m->ntensors && r4_ok,
              "[S1.3] dtype BF16 ovunque e shape/offset coerenti", det);
    }

    /* [S1.4] sonde sul cammino dati */
    norm = trova(m, "model.norm.weight");
    embed = trova(m, "model.embed_tokens.weight");
    check(norm != NULL && embed != NULL, "[S1.4] tensori sonda presenti",
          "(model.norm.weight, model.embed_tokens.weight)");
    if (norm != NULL) {
        int ok_read = st_tensor_read(path, m, norm, 0u, buf, sizeof(buf),
                                     err, sizeof(err)) == 0;
        char det[256];
        snprintf(det, sizeof(det), "(lettura %s, primi 16 byte %s)",
                 ok_read ? "ok" : "ERRORE",
                 ok_read && esadecimale_uguale(buf, 16u, hex_norm)
                     ? "coincidenti"
                     : "DIVERSI");
        check(ok_read && norm->nelements * 2u == sizeof(buf) &&
                  esadecimale_uguale(buf, 16u, hex_norm),
              "[S1.4a] lettura integrale di model.norm.weight", det);
        if (!ok_read) {
            printf("         dettaglio errore: %s\n", err);
        }
    }
    if (embed != NULL) {
        int ok_read = st_tensor_read(path, m, embed, 0u, buf, 16u,
                                     err, sizeof(err)) == 0;
        char det[256];
        snprintf(det, sizeof(det), "(primi 16 byte %s)",
                 ok_read && esadecimale_uguale(buf, 16u, hex_embed)
                     ? "coincidenti"
                     : "DIVERSI");
        check(ok_read && esadecimale_uguale(buf, 16u, hex_embed),
              "[S1.4b] sonda su model.embed_tokens.weight (offset 0)", det);
        if (!ok_read) {
            printf("         dettaglio errore: %s\n", err);
        }
    }

    /* [S1.5] copertura riverificata dal banco */
    {
        uint64_t primo_begin = UINT64_MAX;
        uint64_t ultimo_end = 0u;
        for (i = 0; i < m->ntensors; i++) {
            if (m->tensors[i].off_begin < primo_begin) {
                primo_begin = m->tensors[i].off_begin;
            }
            if (m->tensors[i].off_end > ultimo_end) {
                ultimo_end = m->tensors[i].off_end;
            }
        }
        {
            char det[160];
            snprintf(det, sizeof(det), "(primo begin=%" PRIu64 " ultimo end=%" PRIu64
                                       " data_size=%" PRIu64 ")",
                     primo_begin, ultimo_end, m->data_size);
            check(primo_begin == 0u && ultimo_end == m->data_size,
                  "[S1.5] copertura della sezione dati", det);
        }
    }
}

/* Mode singola: carica + riepilogo + soglie. EXIT 0 solo se tutto verde. */
static int mode_singola(const char *path)
{
    st_model m;
    int rifiutato = carica_e_riepiloga(path, &m);
    if (rifiutato) {
        return 1;
    }
    fallimenti = 0;
    applica_soglie(path, &m);
    st_unload(&m);
    if (fallimenti > 0) {
        printf("ESITO: ROSSO (%d soglie fallite)\n", fallimenti);
        return 1;
    }
    printf("ESITO: VERDE\n");
    return 0;
}

int main(int argc, char **argv)
{
    if (argc >= 2 && strcmp(argv[1], "--gate") == 0) {
        int i;
        int gate_rosso = 0;
        st_model m;
        if (argc != 6) {
            fprintf(stderr,
                    "uso: %s --gate <reale> <mutante1> <mutante2> <mutante3>\n",
                    argv[0]);
            return 2;
        }
        printf("=== GATE S1: file reale (atteso VERDE) ===\n");
        fallimenti = 0;
        if (carica_e_riepiloga(argv[2], &m) != 0) {
            printf("ESITO reale: ROSSO (rifiutato)\n");
            gate_rosso = 1;
        } else {
            applica_soglie(argv[2], &m);
            st_unload(&m);
            if (fallimenti > 0) {
                printf("ESITO reale: ROSSO (%d soglie fallite)\n", fallimenti);
                gate_rosso = 1;
            } else {
                printf("ESITO reale: VERDE\n");
            }
        }
        for (i = 3; i < argc; i++) {
            printf("=== GATE S1: mutante %s (atteso RIFIUTATO, EXIT != 0) ===\n",
                   argv[i]);
            if (carica_e_riepiloga(argv[i], &m) == 0) {
                printf("ESITO mutante: ACCETTATO IN SILENZIO -> GATE ROSSO\n");
                st_unload(&m);
                gate_rosso = 1;
            } else {
                printf("ESITO mutante: rifiutato ad alta voce (rosso atteso) OK\n");
            }
        }
        if (gate_rosso) {
            printf("GATE S1: ROSSO\n");
            return 1;
        }
        printf("GATE S1: VERDE (reale verde, %d mutanti tutti rifiutati)\n",
               argc - 3);
        return 0;
    }
    if (argc != 2) {
        fprintf(stderr, "uso: %s <file.safetensors>\n       %s --gate <reale> <m1> <m2> <m3>\n",
                argv[0], argv[0]);
        return 2;
    }
    return mode_singola(argv[1]);
}
