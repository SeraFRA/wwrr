/*
 * safetensors.c — loader safetensors minimo per wwrr (M1, gate S1).
 * Contratto R1-R6 in safetensors.h. C11 puro, solo stdlib.
 *
 * Il parser JSON minimo NON vive piu' qui: dal M2 e' in src/json_min.c/.h
 * (codice spostato identico, prefisso jm_), riusato anche dal forward e
 * dal banco S2. Limiti del parser dichiarati in testa a json_min.h.
 * Qui restano: validazione R1-R6, dtype, I/O, API pubblica.
 */

#include "safetensors.h"

#include "json_min.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* dtype                                                               */
/* ------------------------------------------------------------------ */

static const struct {
    const char *name;
    uint64_t size;
} st_dtype_table[ST_DTYPE_UNKNOWN + 1] = {
    {"F64", 8u},  {"F32", 4u},  {"F16", 2u},  {"BF16", 2u}, {"I64", 8u},
    {"I32", 4u},  {"I16", 2u},  {"I8", 1u},   {"U8", 1u},   {"BOOL", 1u},
    {"?", 0u},
};

const char *st_dtype_name(st_dtype d)
{
    if (d < 0 || d > ST_DTYPE_UNKNOWN) {
        return "?";
    }
    return st_dtype_table[d].name;
}

uint64_t st_dtype_size(st_dtype d)
{
    if (d < 0 || d > ST_DTYPE_UNKNOWN) {
        return 0u;
    }
    return st_dtype_table[d].size;
}

static st_dtype dtype_from_string(const char *s)
{
    int i;
    for (i = 0; i < (int)ST_DTYPE_UNKNOWN; i++) {
        if (strcmp(s, st_dtype_table[i].name) == 0) {
            return (st_dtype)i;
        }
    }
    return ST_DTYPE_UNKNOWN;
}

/* ------------------------------------------------------------------ */
/* Validazione R3-R6 e costruzione del modello                         */
/* ------------------------------------------------------------------ */

static char *dup_string(const char *s)
{
    size_t n = strlen(s) + 1u;
    char *d = (char *)malloc(n);
    if (d != NULL) {
        memcpy(d, s, n);
    }
    return d;
}

static void set_err(char *err, size_t errcap, const char *msg,
                    const char *name)
{
    if (errcap > 0u && err[0] == '\0') {
        snprintf(err, errcap, "%s '%s'", msg, name);
    }
}

static int build_model(jm_val *root, uint64_t data_size, st_model *m,
                       char *err, size_t errcap)
{
    size_t i;
    size_t count = 0u;
    uint64_t total_params = 0u; /* solo per il controllo di overflow */

    if (errcap > 0u) {
        err[0] = '\0';
    }
    if (root->type != JM_OBJ) {
        snprintf(err, errcap, "radice dell'header non e' un oggetto JSON");
        return -1;
    }
    for (i = 0; i < root->n_pairs; i++) {
        if (strcmp(root->pairs[i].key, "__metadata__") != 0) {
            count++;
        }
    }
    if (count == 0u) {
        snprintf(err, errcap, "nessun tensore nell'header");
        return -1;
    }
    if (count > ST_MAX_TENSORS) {
        snprintf(err, errcap, "troppi tensori: %llu oltre il limite dichiarato %u",
                 (unsigned long long)count, (unsigned)ST_MAX_TENSORS);
        return -1;
    }
    m->tensors = (st_tensor *)calloc(count, sizeof(st_tensor));
    if (m->tensors == NULL) {
        snprintf(err, errcap, "memoria esaurita per %llu tensori",
                 (unsigned long long)count);
        return -1;
    }

    for (i = 0; i < root->n_pairs; i++) {
        const char *name = root->pairs[i].key;
        jm_val *entry = root->pairs[i].val;
        jm_val *jdtype, *jshape, *joffs;
        st_tensor *t;
        size_t k;

        if (strcmp(name, "__metadata__") == 0) {
            if (entry->type != JM_OBJ) {
                snprintf(err, errcap, "__metadata__ non e' un oggetto JSON");
                return -1;
            }
            continue; /* contenuto ignorato: dichiarato in testa al file */
        }
        t = &m->tensors[m->ntensors];
        if (entry->type != JM_OBJ) {
            set_err(err, errcap, "voce del tensore non e' un oggetto:", name);
            return -1;
        }
        /* strettezza dichiarata: solo dtype, shape, data_offsets */
        for (k = 0; k < entry->n_pairs; k++) {
            const char *k2 = entry->pairs[k].key;
            if (strcmp(k2, "dtype") != 0 && strcmp(k2, "shape") != 0 &&
                strcmp(k2, "data_offsets") != 0) {
                snprintf(err, errcap,
                         "chiave sconosciuta '%s' nella voce del tensore '%s'",
                         k2, name);
                return -1;
            }
        }
        jdtype = jm_obj_get(entry, "dtype");
        jshape = jm_obj_get(entry, "shape");
        joffs = jm_obj_get(entry, "data_offsets");
        if (jdtype == NULL || jshape == NULL || joffs == NULL) {
            set_err(err, errcap, "voce incompleta (dtype/shape/data_offsets):", name);
            return -1;
        }
        if (strlen(name) >= ST_MAX_NAME) {
            set_err(err, errcap, "nome oltre il limite dichiarato:", name);
            return -1;
        }
        t->name = dup_string(name);
        if (t->name == NULL) {
            snprintf(err, errcap, "memoria esaurita per il nome '%s'", name);
            return -1;
        }
        m->ntensors++; /* da qui st_unload sa quanti nomi liberare */

        if (jdtype->type != JM_STR) {
            set_err(err, errcap, "dtype non e' una stringa:", name);
            return -1;
        }
        t->dtype = dtype_from_string(jdtype->str);
        if (t->dtype == ST_DTYPE_UNKNOWN) {
            snprintf(err, errcap,
                     "dtype non supportato '%s' nel tensore '%s' (supportati: "
                     "F64 F32 F16 BF16 I64 I32 I16 I8 U8 BOOL)",
                     jdtype->str, name);
            return -1;
        }

        if (jshape->type != JM_ARR) {
            set_err(err, errcap, "shape non e' un array:", name);
            return -1;
        }
        if (jshape->n_items > ST_MAX_DIMS) {
            set_err(err, errcap, "troppe dimensioni oltre il limite dichiarato:", name);
            return -1;
        }
        t->ndims = jshape->n_items;
        t->nelements = 1u;
        for (k = 0; k < jshape->n_items; k++) {
            jm_val *d = jshape->items[k];
            if (d->type != JM_NUM || !d->is_int || d->inum < 0) {
                set_err(err, errcap, "shape con valore non intero non negativo:", name);
                return -1;
            }
            t->shape[k] = (uint64_t)d->inum;
            if (t->shape[k] != 0u &&
                t->nelements > UINT64_MAX / t->shape[k]) {
                set_err(err, errcap, "prodotto delle shape in overflow:", name);
                return -1;
            }
            t->nelements *= t->shape[k];
        }

        if (joffs->type != JM_ARR || joffs->n_items != 2u) {
            set_err(err, errcap, "data_offsets non e' un array di 2 interi:", name);
            return -1;
        }
        for (k = 0; k < 2u; k++) {
            jm_val *o = joffs->items[k];
            if (o->type != JM_NUM || !o->is_int || o->inum < 0) {
                set_err(err, errcap, "data_offsets con valore non intero non negativo:", name);
                return -1;
            }
        }
        t->off_begin = (uint64_t)joffs->items[0]->inum;
        t->off_end = (uint64_t)joffs->items[1]->inum;
        if (t->off_begin > t->off_end) {
            set_err(err, errcap, "data_offsets con begin > end:", name);
            return -1;
        }

        /* R4: shape e offset coerenti (overflow controllato) */
        {
            uint64_t dsize = st_dtype_size(t->dtype);
            uint64_t expected;
            if (t->nelements != 0u && dsize > UINT64_MAX / t->nelements) {
                set_err(err, errcap, "byte attesi in overflow:", name);
                return -1;
            }
            expected = t->nelements * dsize;
            if (expected != t->off_end - t->off_begin) {
                snprintf(err, errcap,
                         "tensore '%s': shape e offset incoerenti (nelements=%llu "
                         "x %llu byte = %llu, ma data_offsets dice %llu byte)",
                         name, (unsigned long long)t->nelements,
                         (unsigned long long)dsize,
                         (unsigned long long)expected,
                         (unsigned long long)(t->off_end - t->off_begin));
                return -1;
            }
        }
        /* R5: offset dentro la sezione dati (file troncato / offset corrotto) */
        if (t->off_end > data_size) {
            snprintf(err, errcap,
                     "tensore '%s': data_offsets oltre la sezione dati "
                     "(end=%llu > data_size=%llu): file troncato o offset corrotto",
                     name, (unsigned long long)t->off_end,
                     (unsigned long long)data_size);
            return -1;
        }
        if (t->nelements > UINT64_MAX - total_params) {
            snprintf(err, errcap, "totale parametri in overflow");
            return -1;
        }
        total_params += t->nelements;
    }

    /* R6: copertura della sezione dati senza buchi ne' sovrapposizioni */
    {
        st_tensor **ord = (st_tensor **)malloc(m->ntensors * sizeof(st_tensor *));
        size_t a;
        if (ord == NULL) {
            snprintf(err, errcap, "memoria esaurita per l'ordinamento");
            return -1;
        }
        for (a = 0; a < m->ntensors; a++) {
            ord[a] = &m->tensors[a];
        }
        /* insertion sort: ntensors e' piccolo (290 nel file pinnato) */
        for (a = 1; a < m->ntensors; a++) {
            st_tensor *key = ord[a];
            size_t b = a;
            while (b > 0u && ord[b - 1u]->off_begin > key->off_begin) {
                ord[b] = ord[b - 1u];
                b--;
            }
            ord[b] = key;
        }
        if (ord[0]->off_begin != 0u) {
            snprintf(err, errcap,
                     "copertura dei dati: il primo tensore '%s' inizia a %llu "
                     "invece di 0 (buco all'inizio)",
                     ord[0]->name, (unsigned long long)ord[0]->off_begin);
            free(ord);
            return -1;
        }
        for (a = 1; a < m->ntensors; a++) {
            if (ord[a]->off_begin != ord[a - 1u]->off_end) {
                snprintf(err, errcap,
                         "copertura dei dati: buco o sovrapposizione tra '%s' "
                         "(end=%llu) e '%s' (begin=%llu)",
                         ord[a - 1u]->name,
                         (unsigned long long)ord[a - 1u]->off_end,
                         ord[a]->name, (unsigned long long)ord[a]->off_begin);
                free(ord);
                return -1;
            }
        }
        if (ord[m->ntensors - 1u]->off_end != data_size) {
            snprintf(err, errcap,
                     "copertura dei dati: l'ultimo tensore '%s' finisce a %llu "
                     "invece di data_size=%llu",
                     ord[m->ntensors - 1u]->name,
                     (unsigned long long)ord[m->ntensors - 1u]->off_end,
                     (unsigned long long)data_size);
            free(ord);
            return -1;
        }
        free(ord);
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* I/O di basso livello                                                */
/* ------------------------------------------------------------------ */

static int seek_end(FILE *f, int64_t *out)
{
#if defined(_WIN32)
    /* long e' a 32 bit su Windows: i file dei modelli superano i 2 GB.
     * Usiamo le estensioni MS CRT di <stdio.h> (nessuna libreria esterna);
     * scelta dichiarata in testa a safetensors.h. */
    if (_fseeki64(f, 0, SEEK_END) != 0) {
        return -1;
    }
    *out = _ftelli64(f);
    return *out < 0 ? -1 : 0;
#else
    if (fseek(f, 0, SEEK_END) != 0) {
        return -1;
    }
    *out = (int64_t)ftell(f);
    return *out < 0 ? -1 : 0;
#endif
}

static int seek_to(FILE *f, uint64_t off)
{
#if defined(_WIN32)
    return _fseeki64(f, (__int64)off, SEEK_SET);
#else
    return fseek(f, (long)off, SEEK_SET);
#endif
}

static uint64_t read_u64le(const unsigned char b[8])
{
    uint64_t v = 0u;
    int i;
    for (i = 7; i >= 0; i--) {
        v = (v << 8) | (uint64_t)b[i];
    }
    return v;
}

/* ------------------------------------------------------------------ */
/* API pubblica                                                        */
/* ------------------------------------------------------------------ */

int st_load(const char *path, st_model *m, char *err, size_t errcap)
{
    FILE *f = NULL;
    unsigned char lenbuf[8];
    unsigned char *hbuf = NULL;
    int64_t fsize = 0;
    uint64_t n;
    jm_arena ar;
    jm_val *root = NULL;
    int rc = -1;

    ar.head = NULL;
    memset(m, 0, sizeof(*m));
    if (errcap > 0u) {
        err[0] = '\0';
    }

    f = fopen(path, "rb");
    if (f == NULL) {
        snprintf(err, errcap, "impossibile aprire '%s'", path);
        goto fine;
    }
    if (seek_end(f, &fsize) != 0) {
        snprintf(err, errcap, "impossibile determinare la dimensione di '%s'", path);
        goto fine;
    }
    m->file_size = (uint64_t)fsize;
    if (fsize < 8) {
        snprintf(err, errcap,
                 "file troppo corto (%lld byte): mancano gli 8 byte di lunghezza "
                 "dell'header (R1)",
                 (long long)fsize);
        goto fine;
    }
    if (seek_to(f, 0u) != 0 || fread(lenbuf, 1u, 8u, f) != 8u) {
        snprintf(err, errcap, "lettura della lunghezza dell'header fallita (R1)");
        goto fine;
    }
    n = read_u64le(lenbuf);
    if (n > (uint64_t)ST_MAX_HEADER) {
        snprintf(err, errcap,
                 "header dichiarato di %llu byte, oltre il limite dichiarato %u (R1)",
                 (unsigned long long)n, (unsigned)ST_MAX_HEADER);
        goto fine;
    }
    if (n < 2u || n > (uint64_t)fsize - 8u) {
        snprintf(err, errcap,
                 "header dichiarato di %llu byte ma il file e' di %lld byte: "
                 "file troncato nell'header (R1)",
                 (unsigned long long)n, (long long)fsize);
        goto fine;
    }
    m->header_size = n;
    m->data_size = (uint64_t)fsize - 8u - n;

    hbuf = (unsigned char *)malloc((size_t)n + 1u);
    if (hbuf == NULL) {
        snprintf(err, errcap, "memoria esaurita per l'header di %llu byte",
                 (unsigned long long)n);
        goto fine;
    }
    if (fread(hbuf, 1u, (size_t)n, f) != (size_t)n) {
        snprintf(err, errcap, "lettura dell'header corta: file troncato (R1)");
        goto fine;
    }
    hbuf[n] = '\0';

    root = jm_parse((const char *)hbuf, (size_t)n, &ar, err, errcap);
    if (root == NULL) {
        /* err gia' compilato da jm_parse (che controlla anche la
         * spazzatura dopo la radice) */
        goto fine;
    }
    if (build_model(root, m->data_size, m, err, errcap) != 0) {
        goto fine;
    }
    rc = 0;

fine:
    if (f != NULL) {
        fclose(f);
    }
    free(hbuf);
    jm_arena_free(&ar);
    if (rc != 0) {
        st_unload(m);
        if (errcap > 0u && err[0] == '\0') {
            snprintf(err, errcap, "errore sconosciuto nel caricamento di '%s'", path);
        }
    }
    return rc;
}

void st_unload(st_model *m)
{
    size_t i;
    if (m->tensors != NULL) {
        for (i = 0; i < m->ntensors; i++) {
            free(m->tensors[i].name);
        }
        free(m->tensors);
    }
    memset(m, 0, sizeof(*m));
}

int st_tensor_read(const char *path, const st_model *m, const st_tensor *t,
                   uint64_t rel_off, void *buf, size_t n,
                   char *err, size_t errcap)
{
    FILE *f;
    uint64_t len = t->off_end - t->off_begin;
    uint64_t abs_off;
    size_t got;

    if (errcap > 0u) {
        err[0] = '\0';
    }
    if (rel_off > len || (uint64_t)n > len - rel_off) {
        snprintf(err, errcap,
                 "lettura fuori dal tensore '%s' (rel_off=%llu n=%llu len=%llu)",
                 t->name, (unsigned long long)rel_off, (unsigned long long)n,
                 (unsigned long long)len);
        return -1;
    }
    f = fopen(path, "rb");
    if (f == NULL) {
        snprintf(err, errcap, "impossibile aprire '%s'", path);
        return -1;
    }
    abs_off = 8u + m->header_size + t->off_begin + rel_off;
    if (seek_to(f, abs_off) != 0) {
        snprintf(err, errcap, "seek oltre EOF nel tensore '%s'", t->name);
        fclose(f);
        return -1;
    }
    got = fread(buf, 1u, n, f);
    fclose(f);
    if (got != n) {
        snprintf(err, errcap,
                 "lettura corta nel tensore '%s': chiesti %llu byte, letti %llu "
                 "(file troncato)",
                 t->name, (unsigned long long)n, (unsigned long long)got);
        return -1;
    }
    return 0;
}
