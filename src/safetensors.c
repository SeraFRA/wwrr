/*
 * safetensors.c — loader safetensors minimo per wwrr (M1, gate S1).
 * Contratto R1-R6 in safetensors.h. C11 puro, solo stdlib.
 *
 * LIMITI DEL PARSER JSON (dichiarati in testa al file, come vuole il metodo):
 *   - e' un parser minimo sufficiente all'header safetensors: oggetti,
 *     array, stringhe, numeri, true/false/null. Nient'altro.
 *   - profondita' massima 32 livelli (JSON_MAX_DEPTH): oltre, rifiuto.
 *   - stringhe: escape supportati \" \\ \/ \b \f \n \r \t e \uXXXX solo per
 *     codice < 0x80 (i nomi dei tensori del modello pinnato sono ASCII);
 *     \u sopra 0x7F e caratteri di controllo non escapati: rifiuto.
 *   - numeri: grammatica JSON completa (cifre prima e dopo il '.', cifre
 *     nell'esponente) letta come double; per shape e data_offsets si richiede
 *     intero (nessun '.', nessun esponente) in [0, 2^63): un numero
 *     frazionario li' e' rifiuto.
 *   - chiavi duplicate nello stesso oggetto: NON rilevate (limite
 *     dichiarato; nella validazione vince la prima occorrenza).
 *   - header <= ST_MAX_HEADER byte, max ST_MAX_TENSORS tensori,
 *     max ST_MAX_DIMS dimensioni, nome <= ST_MAX_NAME-1 byte.
 *   - dopo la radice JSON qualsiasi byte residuo e' rifiuto ("spazzatura").
 *
 * Le allocazioni del parser vivono in un'arena (un solo giro di free):
 * gli errori di parsing non lasciano memorie appese. Il modello caricato
 * (nomi e array dei tensori) ha malloc propri, liberati da st_unload.
 */

#include "safetensors.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define JSON_MAX_DEPTH 32

/* ------------------------------------------------------------------ */
/* Arena: allocazioni del parser, liberate tutte insieme               */
/* ------------------------------------------------------------------ */

typedef struct ablock {
    struct ablock *next;
    size_t used;
    size_t cap;
    unsigned char data[];
} ablock;

typedef struct {
    ablock *head;
} arena;

static void *ar_alloc(arena *a, size_t n)
{
    ablock *b;
    void *p;

    n = (n + 7u) & ~(size_t)7u; /* allineamento a 8 */
    b = a->head;
    if (b == NULL || b->cap - b->used < n) {
        size_t cap = n > 4096u ? n : 4096u;
        b = (ablock *)malloc(sizeof(ablock) + cap);
        if (b == NULL) {
            return NULL;
        }
        b->next = a->head;
        b->used = 0;
        b->cap = cap;
        a->head = b;
    }
    p = b->data + b->used;
    b->used += n;
    return p;
}

static void ar_free(arena *a)
{
    ablock *b = a->head;
    while (b != NULL) {
        ablock *next = b->next;
        free(b);
        b = next;
    }
    a->head = NULL;
}

/* ------------------------------------------------------------------ */
/* DOM JSON minima                                                     */
/* ------------------------------------------------------------------ */

enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ };

typedef struct jval jval;

typedef struct {
    char *key;
    jval *val;
} jpair;

struct jval {
    int type;
    double num;      /* J_NUM */
    int64_t inum;    /* J_NUM, valido se is_int */
    int is_int;      /* J_NUM */
    int boolean;     /* J_BOOL */
    char *str;       /* J_STR (arena) */
    jval **items;    /* J_ARR (arena) */
    size_t n_items;
    size_t cap_items;
    jpair *pairs;    /* J_OBJ (arena) */
    size_t n_pairs;
    size_t cap_pairs;
};

typedef struct {
    const char *start;
    const char *cur;
    const char *end;
    arena *ar;
    char *err;
    size_t errcap;
} parser;

static void perr(parser *p, const char *msg)
{
    if (p->errcap > 0u && p->err[0] == '\0') {
        snprintf(p->err, p->errcap, "%s (offset %lld nell'header)", msg,
                 (long long)(p->cur - p->start));
    }
}

static void skip_ws(parser *p)
{
    while (p->cur < p->end &&
           (*p->cur == ' ' || *p->cur == '\t' || *p->cur == '\n' ||
            *p->cur == '\r')) {
        p->cur++;
    }
}

static jval *new_jval(parser *p, int type)
{
    jval *v = (jval *)ar_alloc(p->ar, sizeof(jval));
    if (v == NULL) {
        perr(p, "memoria esaurita");
        return NULL;
    }
    memset(v, 0, sizeof(*v));
    v->type = type;
    return v;
}

static int hex4(parser *p, unsigned *out)
{
    unsigned v = 0u;
    int i;
    if (p->end - p->cur < 4) {
        perr(p, "escape \\u troncato");
        return -1;
    }
    for (i = 0; i < 4; i++) {
        char c = p->cur[i];
        v <<= 4;
        if (c >= '0' && c <= '9') {
            v |= (unsigned)(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            v |= (unsigned)(c - 'a' + 10);
        } else if (c >= 'A' && c <= 'F') {
            v |= (unsigned)(c - 'A' + 10);
        } else {
            perr(p, "escape \\u con cifre non esadecimali");
            return -1;
        }
    }
    p->cur += 4;
    *out = v;
    return 0;
}

/* Parsa una stringa JSON (il cursore e' sul '"' iniziale). Ritorna la
 * stringa decodificata in arena, o NULL con err compilato. */
static char *parse_string(parser *p)
{
    char *out;
    size_t n = 0u;
    size_t cap;

    if (p->cur >= p->end || *p->cur != '"') {
        perr(p, "attesa una stringa");
        return NULL;
    }
    p->cur++;
    cap = (size_t)(p->end - p->cur) + 1u; /* limite superiore della decodifica */
    out = (char *)ar_alloc(p->ar, cap);
    if (out == NULL) {
        perr(p, "memoria esaurita");
        return NULL;
    }
    while (p->cur < p->end && *p->cur != '"') {
        unsigned char c = (unsigned char)*p->cur;
        if (c == '\\') {
            p->cur++;
            if (p->cur >= p->end) {
                perr(p, "escape in fondo all'header");
                return NULL;
            }
            switch (*p->cur) {
            case '"': out[n++] = '"'; p->cur++; break;
            case '\\': out[n++] = '\\'; p->cur++; break;
            case '/': out[n++] = '/'; p->cur++; break;
            case 'b': out[n++] = '\b'; p->cur++; break;
            case 'f': out[n++] = '\f'; p->cur++; break;
            case 'n': out[n++] = '\n'; p->cur++; break;
            case 'r': out[n++] = '\r'; p->cur++; break;
            case 't': out[n++] = '\t'; p->cur++; break;
            case 'u': {
                unsigned code;
                p->cur++;
                if (hex4(p, &code) != 0) {
                    return NULL;
                }
                if (code > 0x7Fu) {
                    perr(p, "escape \\u sopra 0x7F: fuori dal supporto dichiarato");
                    return NULL;
                }
                out[n++] = (char)code;
                break;
            }
            default:
                perr(p, "escape sconosciuto");
                return NULL;
            }
        } else if (c < 0x20u) {
            perr(p, "carattere di controllo non escapato nella stringa");
            return NULL;
        } else {
            out[n++] = (char)c;
            p->cur++;
        }
    }
    if (p->cur >= p->end) {
        perr(p, "stringa non terminata");
        return NULL;
    }
    p->cur++; /* '"' finale */
    out[n] = '\0';
    return out;
}

static jval *parse_value(parser *p, int depth);

static int scan_digits(parser *p)
{
    const char *dig_start = p->cur;
    while (p->cur < p->end && *p->cur >= '0' && *p->cur <= '9') {
        p->cur++;
    }
    return p->cur == dig_start ? -1 : 0;
}

static jval *parse_number(parser *p)
{
    const char *begin = p->cur;
    char buf[64];
    size_t n;
    int is_int = 1;
    jval *v;
    char *endptr;

    if (p->cur < p->end && *p->cur == '-') {
        p->cur++;
    }
    if (scan_digits(p) != 0) {
        perr(p, "numero malformato: mancano le cifre intere");
        return NULL;
    }
    if (p->cur < p->end && *p->cur == '.') {
        is_int = 0;
        p->cur++;
        if (scan_digits(p) != 0) {
            perr(p, "numero malformato: parte frazionaria senza cifre");
            return NULL;
        }
    }
    if (p->cur < p->end && (*p->cur == 'e' || *p->cur == 'E')) {
        is_int = 0;
        p->cur++;
        if (p->cur < p->end && (*p->cur == '+' || *p->cur == '-')) {
            p->cur++;
        }
        if (scan_digits(p) != 0) {
            perr(p, "numero malformato: esponente senza cifre");
            return NULL;
        }
    }
    n = (size_t)(p->cur - begin);
    if (n >= sizeof(buf)) {
        perr(p, "numero troppo lungo");
        return NULL;
    }
    memcpy(buf, begin, n);
    buf[n] = '\0';
    v = new_jval(p, J_NUM);
    if (v == NULL) {
        return NULL;
    }
    errno = 0;
    v->num = strtod(buf, &endptr);
    if (errno != 0 || endptr != buf + n) {
        perr(p, "numero non convertibile");
        return NULL;
    }
    v->is_int = is_int;
    if (is_int) {
        errno = 0;
        v->inum = strtoll(buf, &endptr, 10);
        if (errno != 0 || endptr != buf + n) {
            perr(p, "intero fuori range int64");
            return NULL;
        }
    }
    return v;
}

static int arr_push(parser *p, jval *arr, jval *item)
{
    if (arr->n_items == arr->cap_items) {
        size_t newcap = arr->cap_items == 0u ? 8u : arr->cap_items * 2u;
        jval **ni = (jval **)ar_alloc(p->ar, newcap * sizeof(jval *));
        if (ni == NULL) {
            perr(p, "memoria esaurita");
            return -1;
        }
        if (arr->items != NULL) {
            memcpy(ni, arr->items, arr->n_items * sizeof(jval *));
        }
        arr->items = ni;
        arr->cap_items = newcap;
    }
    arr->items[arr->n_items] = item;
    arr->n_items++;
    return 0;
}

static jval *parse_array(parser *p, int depth)
{
    jval *arr = new_jval(p, J_ARR);
    if (arr == NULL) {
        return NULL;
    }
    p->cur++; /* '[' */
    skip_ws(p);
    if (p->cur < p->end && *p->cur == ']') {
        p->cur++;
        return arr;
    }
    for (;;) {
        jval *item;
        skip_ws(p);
        item = parse_value(p, depth + 1);
        if (item == NULL) {
            return NULL;
        }
        if (arr_push(p, arr, item) != 0) {
            return NULL;
        }
        skip_ws(p);
        if (p->cur >= p->end) {
            perr(p, "array non chiuso");
            return NULL;
        }
        if (*p->cur == ']') {
            p->cur++;
            return arr;
        }
        if (*p->cur != ',') {
            perr(p, "atteso ',' oppure ']' nell'array");
            return NULL;
        }
        p->cur++;
    }
}

static int obj_push(parser *p, jval *obj, char *key, jval *val)
{
    if (obj->n_pairs == obj->cap_pairs) {
        size_t newcap = obj->cap_pairs == 0u ? 8u : obj->cap_pairs * 2u;
        jpair *np = (jpair *)ar_alloc(p->ar, newcap * sizeof(jpair));
        if (np == NULL) {
            perr(p, "memoria esaurita");
            return -1;
        }
        if (obj->pairs != NULL) {
            memcpy(np, obj->pairs, obj->n_pairs * sizeof(jpair));
        }
        obj->pairs = np;
        obj->cap_pairs = newcap;
    }
    obj->pairs[obj->n_pairs].key = key;
    obj->pairs[obj->n_pairs].val = val;
    obj->n_pairs++;
    return 0;
}

static jval *parse_object(parser *p, int depth)
{
    jval *obj = new_jval(p, J_OBJ);
    if (obj == NULL) {
        return NULL;
    }
    p->cur++; /* '{' */
    skip_ws(p);
    if (p->cur < p->end && *p->cur == '}') {
        p->cur++;
        return obj;
    }
    for (;;) {
        char *key;
        jval *val;
        skip_ws(p);
        key = parse_string(p);
        if (key == NULL) {
            return NULL;
        }
        skip_ws(p);
        if (p->cur >= p->end || *p->cur != ':') {
            perr(p, "atteso ':' dopo la chiave");
            return NULL;
        }
        p->cur++;
        skip_ws(p);
        val = parse_value(p, depth + 1);
        if (val == NULL) {
            return NULL;
        }
        if (obj_push(p, obj, key, val) != 0) {
            return NULL;
        }
        skip_ws(p);
        if (p->cur >= p->end) {
            perr(p, "oggetto non chiuso");
            return NULL;
        }
        if (*p->cur == '}') {
            p->cur++;
            return obj;
        }
        if (*p->cur != ',') {
            perr(p, "atteso ',' oppure '}' nell'oggetto");
            return NULL;
        }
        p->cur++;
    }
}

static int match_literal(parser *p, const char *lit)
{
    size_t n = strlen(lit);
    if ((size_t)(p->end - p->cur) < n || memcmp(p->cur, lit, n) != 0) {
        return 0;
    }
    p->cur += n;
    return 1;
}

static jval *parse_value(parser *p, int depth)
{
    jval *v;
    if (depth > JSON_MAX_DEPTH) {
        perr(p, "profondita' JSON oltre il limite dichiarato (32)");
        return NULL;
    }
    skip_ws(p);
    if (p->cur >= p->end) {
        perr(p, "fine inattesa dell'header");
        return NULL;
    }
    switch (*p->cur) {
    case '{':
        return parse_object(p, depth);
    case '[':
        return parse_array(p, depth);
    case '"': {
        char *s = parse_string(p);
        if (s == NULL) {
            return NULL;
        }
        v = new_jval(p, J_STR);
        if (v == NULL) {
            return NULL;
        }
        v->str = s;
        return v;
    }
    case 't':
        if (!match_literal(p, "true")) {
            perr(p, "letterale inatteso");
            return NULL;
        }
        v = new_jval(p, J_BOOL);
        if (v != NULL) {
            v->boolean = 1;
        }
        return v;
    case 'f':
        if (!match_literal(p, "false")) {
            perr(p, "letterale inatteso");
            return NULL;
        }
        v = new_jval(p, J_BOOL);
        if (v != NULL) {
            v->boolean = 0;
        }
        return v;
    case 'n':
        if (!match_literal(p, "null")) {
            perr(p, "letterale inatteso");
            return NULL;
        }
        return new_jval(p, J_NULL);
    default:
        if (*p->cur == '-' || (*p->cur >= '0' && *p->cur <= '9')) {
            return parse_number(p);
        }
        perr(p, "carattere inatteso: valore JSON non riconosciuto");
        return NULL;
    }
}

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

static jval *obj_get(jval *obj, const char *key)
{
    size_t i;
    for (i = 0; i < obj->n_pairs; i++) {
        if (strcmp(obj->pairs[i].key, key) == 0) {
            return obj->pairs[i].val;
        }
    }
    return NULL;
}

static void set_err(char *err, size_t errcap, const char *msg,
                    const char *name)
{
    if (errcap > 0u && err[0] == '\0') {
        snprintf(err, errcap, "%s '%s'", msg, name);
    }
}

static int build_model(jval *root, uint64_t data_size, st_model *m,
                       char *err, size_t errcap)
{
    size_t i;
    size_t count = 0u;
    uint64_t total_params = 0u; /* solo per il controllo di overflow */

    if (errcap > 0u) {
        err[0] = '\0';
    }
    if (root->type != J_OBJ) {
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
        jval *entry = root->pairs[i].val;
        jval *jdtype, *jshape, *joffs;
        st_tensor *t;
        size_t k;

        if (strcmp(name, "__metadata__") == 0) {
            if (entry->type != J_OBJ) {
                snprintf(err, errcap, "__metadata__ non e' un oggetto JSON");
                return -1;
            }
            continue; /* contenuto ignorato: dichiarato in testa al file */
        }
        t = &m->tensors[m->ntensors];
        if (entry->type != J_OBJ) {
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
        jdtype = obj_get(entry, "dtype");
        jshape = obj_get(entry, "shape");
        joffs = obj_get(entry, "data_offsets");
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

        if (jdtype->type != J_STR) {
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

        if (jshape->type != J_ARR) {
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
            jval *d = jshape->items[k];
            if (d->type != J_NUM || !d->is_int || d->inum < 0) {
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

        if (joffs->type != J_ARR || joffs->n_items != 2u) {
            set_err(err, errcap, "data_offsets non e' un array di 2 interi:", name);
            return -1;
        }
        for (k = 0; k < 2u; k++) {
            jval *o = joffs->items[k];
            if (o->type != J_NUM || !o->is_int || o->inum < 0) {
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
    arena ar;
    parser p;
    jval *root = NULL;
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

    p.start = (const char *)hbuf;
    p.cur = (const char *)hbuf;
    p.end = (const char *)hbuf + n;
    p.ar = &ar;
    p.err = err;
    p.errcap = errcap;
    root = parse_value(&p, 0);
    if (root == NULL) {
        /* err gia' compilato da perr */
        goto fine;
    }
    skip_ws(&p);
    if (p.cur != p.end) {
        perr(&p, "spazzatura dopo la radice JSON");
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
    ar_free(&ar);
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
