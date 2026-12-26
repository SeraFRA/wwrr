/*
 * json_min.c — parser JSON minimo condiviso di wwrr (M2).
 * Codice spostato da src/safetensors.c (M1) con prefisso jm_ sui simboli
 * pubblici; limiti dichiarati in testa a json_min.h. C11 puro, solo stdlib.
 *
 * Le allocazioni del parser vivono nell'arena del chiamante (un solo giro
 * di free): gli errori di parsing non lasciano memorie appese.
 */

#include "json_min.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* Arena: allocazioni del parser, liberate tutte insieme               */
/* ------------------------------------------------------------------ */

static void *jm_ar_alloc(jm_arena *a, size_t n)
{
    jm_ablock *b;
    void *p;

    n = (n + 7u) & ~(size_t)7u; /* allineamento a 8 */
    b = a->head;
    if (b == NULL || b->cap - b->used < n) {
        size_t cap = n > 4096u ? n : 4096u;
        b = (jm_ablock *)malloc(sizeof(jm_ablock) + cap);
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

void jm_arena_free(jm_arena *a)
{
    jm_ablock *b = a->head;
    while (b != NULL) {
        jm_ablock *next = b->next;
        free(b);
        b = next;
    }
    a->head = NULL;
}

/* ------------------------------------------------------------------ */
/* Parser (interno)                                                    */
/* ------------------------------------------------------------------ */

typedef struct {
    const char *start;
    const char *cur;
    const char *end;
    jm_arena *ar;
    char *err;
    size_t errcap;
} jm_parser;

static void perr(jm_parser *p, const char *msg)
{
    if (p->errcap > 0u && p->err[0] == '\0') {
        snprintf(p->err, p->errcap, "%s (offset %lld nel JSON)", msg,
                 (long long)(p->cur - p->start));
    }
}

static void skip_ws(jm_parser *p)
{
    while (p->cur < p->end &&
           (*p->cur == ' ' || *p->cur == '\t' || *p->cur == '\n' ||
            *p->cur == '\r')) {
        p->cur++;
    }
}

static jm_val *new_jval(jm_parser *p, int type)
{
    jm_val *v = (jm_val *)jm_ar_alloc(p->ar, sizeof(jm_val));
    if (v == NULL) {
        perr(p, "memoria esaurita");
        return NULL;
    }
    memset(v, 0, sizeof(*v));
    v->type = type;
    return v;
}

static int hex4(jm_parser *p, unsigned *out)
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

/* Codice -> UTF-8 (da ddbb, json.c, accedi_utf8). Ritorna i byte scritti. */
static size_t scrivi_utf8(char *o, unsigned cp)
{
    if (cp < 0x80u) {
        o[0] = (char)cp;
        return 1u;
    }
    if (cp < 0x800u) {
        o[0] = (char)(0xC0u | (cp >> 6));
        o[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2u;
    }
    if (cp < 0x10000u) {
        o[0] = (char)(0xE0u | (cp >> 12));
        o[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        o[2] = (char)(0x80u | (cp & 0x3Fu));
        return 3u;
    }
    o[0] = (char)(0xF0u | (cp >> 18));
    o[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
    o[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
    o[3] = (char)(0x80u | (cp & 0x3Fu));
    return 4u;
}

/* Parsa una stringa JSON (il cursore e' sul '"' iniziale). Ritorna la
 * stringa decodificata in arena, o NULL con err compilato. */
static char *parse_string(jm_parser *p)
{
    char *out;
    size_t n = 0u;
    size_t cap;

    if (p->cur >= p->end || *p->cur != '"') {
        perr(p, "attesa una stringa");
        return NULL;
    }
    p->cur++;
    /* Spazio: la distanza dalla virgoletta che chiude (nessun escape si
     * allunga decodificandosi). Fino a M4 qui si riservava tutto il resto del
     * documento, per OGNI stringa: 243 KB di JSON occupavano 2 GB (V1). */
    {
        const char *q = p->cur;
        while (q < p->end && *q != '"') {
            q += (*q == '\\' && p->end - q > 1) ? 2 : 1;
        }
        cap = (size_t)(q - p->cur) + 1u;
    }
    out = (char *)jm_ar_alloc(p->ar, cap);
    if (out == NULL) {
        perr(p, "memoria esaurita");
        return NULL;
    }
    while (p->cur < p->end && *p->cur != '"') {
        unsigned char c = (unsigned char)*p->cur;
        if (c == '\\') {
            p->cur++;
            if (p->cur >= p->end) {
                perr(p, "escape in fondo al documento");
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
                if (code == 0u) {
                    perr(p, "escape \\u0000: la stringa verrebbe troncata");
                    return NULL;
                }
                if (code >= 0xD800u && code <= 0xDBFFu) {
                    unsigned bassa;
                    if (p->end - p->cur < 2 || p->cur[0] != '\\' ||
                        p->cur[1] != 'u') {
                        perr(p, "surrogato alto spaiato");
                        return NULL;
                    }
                    p->cur += 2;
                    if (hex4(p, &bassa) != 0) {
                        return NULL;
                    }
                    if (bassa < 0xDC00u || bassa > 0xDFFFu) {
                        perr(p, "surrogato alto spaiato");
                        return NULL;
                    }
                    code = 0x10000u + ((code - 0xD800u) << 10) + (bassa - 0xDC00u);
                } else if (code >= 0xDC00u && code <= 0xDFFFu) {
                    perr(p, "surrogato basso spaiato");
                    return NULL;
                }
                n += scrivi_utf8(out + n, code);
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

static jm_val *parse_value(jm_parser *p, int depth);

static int scan_digits(jm_parser *p)
{
    const char *dig_start = p->cur;
    while (p->cur < p->end && *p->cur >= '0' && *p->cur <= '9') {
        p->cur++;
    }
    return p->cur == dig_start ? -1 : 0;
}

static jm_val *parse_number(jm_parser *p)
{
    const char *begin = p->cur;
    char buf[64];
    size_t n;
    int is_int = 1;
    jm_val *v;
    char *endptr;

    if (p->cur < p->end && *p->cur == '-') {
        p->cur++;
    }
    if (p->end - p->cur > 1 && p->cur[0] == '0' && p->cur[1] >= '0' &&
        p->cur[1] <= '9') {
        perr(p, "numero malformato: zero iniziale");
        return NULL;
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
    v = new_jval(p, JM_NUM);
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

static int arr_push(jm_parser *p, jm_val *arr, jm_val *item)
{
    if (arr->n_items == arr->cap_items) {
        size_t newcap = arr->cap_items == 0u ? 8u : arr->cap_items * 2u;
        jm_val **ni = (jm_val **)jm_ar_alloc(p->ar, newcap * sizeof(jm_val *));
        if (ni == NULL) {
            perr(p, "memoria esaurita");
            return -1;
        }
        if (arr->items != NULL) {
            memcpy(ni, arr->items, arr->n_items * sizeof(jm_val *));
        }
        arr->items = ni;
        arr->cap_items = newcap;
    }
    arr->items[arr->n_items] = item;
    arr->n_items++;
    return 0;
}

static jm_val *parse_array(jm_parser *p, int depth)
{
    jm_val *arr = new_jval(p, JM_ARR);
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
        jm_val *item;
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

static int obj_push(jm_parser *p, jm_val *obj, char *key, jm_val *val)
{
    if (obj->n_pairs == obj->cap_pairs) {
        size_t newcap = obj->cap_pairs == 0u ? 8u : obj->cap_pairs * 2u;
        jm_pair *np = (jm_pair *)jm_ar_alloc(p->ar, newcap * sizeof(jm_pair));
        if (np == NULL) {
            perr(p, "memoria esaurita");
            return -1;
        }
        if (obj->pairs != NULL) {
            memcpy(np, obj->pairs, obj->n_pairs * sizeof(jm_pair));
        }
        obj->pairs = np;
        obj->cap_pairs = newcap;
    }
    obj->pairs[obj->n_pairs].key = key;
    obj->pairs[obj->n_pairs].val = val;
    obj->n_pairs++;
    return 0;
}

static jm_val *parse_object(jm_parser *p, int depth)
{
    jm_val *obj = new_jval(p, JM_OBJ);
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
        jm_val *val;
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

static int match_literal(jm_parser *p, const char *lit)
{
    size_t n = strlen(lit);
    if ((size_t)(p->end - p->cur) < n || memcmp(p->cur, lit, n) != 0) {
        return 0;
    }
    p->cur += n;
    return 1;
}

static jm_val *parse_value(jm_parser *p, int depth)
{
    jm_val *v;
    if (depth > JM_MAX_DEPTH) {
        perr(p, "profondita' JSON oltre il limite dichiarato (32)");
        return NULL;
    }
    skip_ws(p);
    if (p->cur >= p->end) {
        perr(p, "fine inattesa del documento");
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
        v = new_jval(p, JM_STR);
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
        v = new_jval(p, JM_BOOL);
        if (v != NULL) {
            v->boolean = 1;
        }
        return v;
    case 'f':
        if (!match_literal(p, "false")) {
            perr(p, "letterale inatteso");
            return NULL;
        }
        v = new_jval(p, JM_BOOL);
        if (v != NULL) {
            v->boolean = 0;
        }
        return v;
    case 'n':
        if (!match_literal(p, "null")) {
            perr(p, "letterale inatteso");
            return NULL;
        }
        return new_jval(p, JM_NULL);
    default:
        if (*p->cur == '-' || (*p->cur >= '0' && *p->cur <= '9')) {
            return parse_number(p);
        }
        perr(p, "carattere inatteso: valore JSON non riconosciuto");
        return NULL;
    }
}

/* ------------------------------------------------------------------ */
/* API pubblica                                                        */
/* ------------------------------------------------------------------ */

jm_val *jm_parse(const char *buf, size_t len, jm_arena *a,
                 char *err, size_t errcap)
{
    jm_parser p;
    jm_val *root;

    if (errcap > 0u) {
        err[0] = '\0';
    }
    p.start = buf;
    p.cur = buf;
    p.end = buf + len;
    p.ar = a;
    p.err = err;
    p.errcap = errcap;
    root = parse_value(&p, 0);
    if (root == NULL) {
        return NULL;
    }
    skip_ws(&p);
    if (p.cur != p.end) {
        perr(&p, "spazzatura dopo la radice JSON");
        return NULL;
    }
    return root;
}

jm_val *jm_obj_get(jm_val *obj, const char *key)
{
    size_t i;
    if (obj == NULL || obj->type != JM_OBJ) {
        return NULL;
    }
    for (i = 0; i < obj->n_pairs; i++) {
        if (strcmp(obj->pairs[i].key, key) == 0) {
            return obj->pairs[i].val;
        }
    }
    return NULL;
}

char *jm_slurp(const char *path, size_t *len_out, char *err, size_t errcap)
{
    FILE *f;
    int64_t fsize;
    char *buf;
    size_t got;

    if (errcap > 0u) {
        err[0] = '\0';
    }
    f = fopen(path, "rb");
    if (f == NULL) {
        snprintf(err, errcap, "impossibile aprire '%s'", path);
        return NULL;
    }
#if defined(_WIN32)
    /* come in safetensors.c: long e' a 32 bit su Windows; qui i file sono
     * piccoli ma usiamo la stessa disciplina dichiarata (scelta di M1). */
    if (_fseeki64(f, 0, SEEK_END) != 0) {
        snprintf(err, errcap, "impossibile determinare la dimensione di '%s'", path);
        fclose(f);
        return NULL;
    }
    fsize = (int64_t)_ftelli64(f);
    if (fsize < 0 || _fseeki64(f, 0, SEEK_SET) != 0) {
        snprintf(err, errcap, "impossibile determinare la dimensione di '%s'", path);
        fclose(f);
        return NULL;
    }
#else
    if (fseek(f, 0, SEEK_END) != 0) {
        snprintf(err, errcap, "impossibile determinare la dimensione di '%s'", path);
        fclose(f);
        return NULL;
    }
    fsize = (int64_t)ftell(f);
    if (fsize < 0 || fseek(f, 0, SEEK_SET) != 0) {
        snprintf(err, errcap, "impossibile determinare la dimensione di '%s'", path);
        fclose(f);
        return NULL;
    }
#endif
    buf = (char *)malloc((size_t)fsize + 1u);
    if (buf == NULL) {
        snprintf(err, errcap, "memoria esaurita per '%s' (%lld byte)", path,
                 (long long)fsize);
        fclose(f);
        return NULL;
    }
    got = fread(buf, 1u, (size_t)fsize, f);
    fclose(f);
    if (got != (size_t)fsize) {
        snprintf(err, errcap, "lettura corta di '%s': chiesti %lld byte, letti %llu",
                 path, (long long)fsize, (unsigned long long)got);
        free(buf);
        return NULL;
    }
    buf[fsize] = '\0';
    if (len_out != NULL) {
        *len_out = (size_t)fsize;
    }
    return buf;
}
