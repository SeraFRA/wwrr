/*
 * safetensors.h — loader safetensors minimo per wwrr (M1, gate S1).
 *
 * Contratto (invarianti, scritte PRIMA del codice; ogni violazione fa
 * fallire st_load con messaggio in err, e il banco prove/prova_loader.c
 * la trasformera' in EXIT != 0 — stampare non e' bloccare):
 *
 *   R1  file >= 8 byte; N = uint64 little-endian nei primi 8 byte;
 *       8 + N <= dimensione file (altrimenti file troncato nell'header)
 *       e N <= ST_MAX_HEADER.
 *   R2  l'header e' JSON valido con radice oggetto (parser minimo: limiti
 *       dichiarati in testa a safetensors.c).
 *   R3  ogni voce tranne "__metadata__" e' un tensore: "dtype" stringa tra
 *       quelle supportate, "shape" array di interi >= 0 (max ST_MAX_DIMS
 *       dimensioni), "data_offsets" array di esattamente 2 interi con
 *       begin <= end. Chiavi sconosciute dentro una voce di tensore:
 *       rifiuto (strettezza dichiarata).
 *   R4  per ogni tensore: (end - begin) == nelements * dimensione_dtype,
 *       con nelements = prodotto delle shape e overflow controllato:
 *       shape e offset incoerenti -> rifiuto.
 *   R5  per ogni tensore: end <= data_size, con data_size = file - 8 - N:
 *       offset oltre EOF o dati che finiscono prima -> rifiuto ad alta voce.
 *   R6  copertura della sezione dati (la spec safetensors vuole il buffer
 *       interamente indicizzato, senza buchi): ordinati per begin, il primo
 *       begin == 0, ogni begin == end del precedente, ultimo end == data_size.
 *
 * Limiti dichiarati (si dichiarano in testa, non si scoprono in produzione):
 *   - header <= ST_MAX_HEADER byte (il file pinnato ne ha 32280);
 *   - max ST_MAX_TENSORS tensori (il file pinnato ne ha 290);
 *   - max ST_MAX_DIMS dimensioni per tensore; shape vuota ammessa (scalare,
 *     nelements = 1);
 *   - nome di tensore <= ST_MAX_NAME-1 byte;
 *   - su Windows si usano _fseeki64/_ftelli64 di <stdio.h> (MS CRT, nessuna
 *     libreria esterna) perche' long e' a 32 bit e i file dei modelli
 *     superano i 2 GB; altrove fseek/ftell ISO C11. Scelta dichiarata qui.
 *   - st_load legge e valida header e offset SENZA caricare i dati in RAM;
 *     i dati di un tensore si leggono con st_tensor_read (il banco lo usa
 *     per le sonde [S1.4]: un gate che prova un cammino solo non e' un gate).
 */

#ifndef WWRR_SAFETENSORS_H
#define WWRR_SAFETENSORS_H

#include <stddef.h>
#include <stdint.h>

#define ST_MAX_HEADER (100u * 1024u * 1024u) /* 100 MiB */
#define ST_MAX_TENSORS 100000u
#define ST_MAX_DIMS 8u
#define ST_MAX_NAME 256u

typedef enum {
    ST_DTYPE_F64 = 0,
    ST_DTYPE_F32,
    ST_DTYPE_F16,
    ST_DTYPE_BF16,
    ST_DTYPE_I64,
    ST_DTYPE_I32,
    ST_DTYPE_I16,
    ST_DTYPE_I8,
    ST_DTYPE_U8,
    ST_DTYPE_BOOL,
    ST_DTYPE_UNKNOWN
} st_dtype;

typedef struct {
    char *name;                  /* allocato con malloc, liberato da st_unload */
    st_dtype dtype;
    uint64_t shape[ST_MAX_DIMS];
    size_t ndims;
    uint64_t nelements;          /* prodotto delle shape (1 se shape vuota) */
    uint64_t off_begin;          /* relativi all'inizio della sezione dati */
    uint64_t off_end;
} st_tensor;

typedef struct {
    st_tensor *tensors;          /* array di ntensors elementi */
    size_t ntensors;
    uint64_t file_size;
    uint64_t header_size;        /* N */
    uint64_t data_size;          /* file_size - 8 - N */
} st_model;

/* Carica e valida il file. Ritorna 0 se valido; -1 con err compilato
 * (messaggio ad alta voce) su OGNI violazione di R1-R6 o errore I/O. */
int st_load(const char *path, st_model *m, char *err, size_t errcap);

/* Libera quanto allocato da st_load e azzera la struttura. */
void st_unload(st_model *m);

const char *st_dtype_name(st_dtype d);
uint64_t st_dtype_size(st_dtype d); /* 0 per ST_DTYPE_UNKNOWN */

/* Legge n byte del tensore t a partire da rel_off (relativo a off_begin)
 * dentro buf. Rifiuta se rel_off + n supera la lunghezza del tensore o se
 * la lettura dal file e' corta (file troncato). Ritorna 0 ok, -1 con err. */
int st_tensor_read(const char *path, const st_model *m, const st_tensor *t,
                   uint64_t rel_off, void *buf, size_t n,
                   char *err, size_t errcap);

#endif /* WWRR_SAFETENSORS_H */
