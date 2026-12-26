/*
 * tokenizer.c — BPE a byte di Qwen2 (M5). Contratto in tokenizer.h.
 * C11 puro, solo stdlib. Le tabelle Unicode sono generate (unicode_tab.h).
 */

#include "tokenizer.h"

#include "json_min.h"
#include "unicode_tab.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NESSUNO ((size_t)-1)
#define VUOTA UINT64_MAX

typedef struct {
    unsigned char *b;
    size_t len;
} parola;

typedef struct {
    uint64_t coppia; /* id sinistro << 32 | id destro; VUOTA = libera */
    uint32_t rango;
    uint32_t nuovo;
} fusione;

struct tokenizer {
    parola *voci;        /* id -> byte (b NULL: id inesistente) */
    size_t n_voci;
    uint32_t byte_id[256];
    fusione *fusioni;    /* tabella hash a indirizzamento aperto */
    size_t maschera;
    uint32_t *aggiunti;  /* id dei token aggiunti */
    size_t n_aggiunti;
};

/* ------------------------------------------------------------------ */
/* UTF-8                                                               */
/* ------------------------------------------------------------------ */

/* Decodifica un carattere. Ritorna i byte letti; 0 se la sequenza e' giusta
 * ma incompleta; -k se i primi k byte non possono essere UTF-8. */
static int leggi_utf8(const unsigned char *s, size_t n, uint32_t *cp)
{
    unsigned min = 0x80u, max = 0xBFu;
    int serve, i;
    uint32_t c = s[0];

    if (c < 0x80u) {
        *cp = c;
        return 1;
    }
    if (c >= 0xC2u && c <= 0xDFu) {
        serve = 2;
        c &= 0x1Fu;
    } else if (c >= 0xE0u && c <= 0xEFu) {
        serve = 3;
        min = c == 0xE0u ? 0xA0u : 0x80u;  /* niente forme lunghe */
        max = c == 0xEDu ? 0x9Fu : 0xBFu;  /* niente surrogati */
        c &= 0x0Fu;
    } else if (c >= 0xF0u && c <= 0xF4u) {
        serve = 4;
        min = c == 0xF0u ? 0x90u : 0x80u;
        max = c == 0xF4u ? 0x8Fu : 0xBFu;  /* fino a U+10FFFF */
        c &= 0x07u;
    } else {
        return -1;
    }
    for (i = 1; i < serve; i++) {
        if ((size_t)i >= n) {
            return 0;
        }
        if (s[i] < min || s[i] > max) {
            return -i;
        }
        c = (c << 6) | (s[i] & 0x3Fu);
        min = 0x80u;
        max = 0xBFu;
    }
    *cp = c;
    return serve;
}

static size_t scrivi_utf8(unsigned char *o, uint32_t cp)
{
    if (cp < 0x80u) {
        o[0] = (unsigned char)cp;
        return 1u;
    }
    if (cp < 0x800u) {
        o[0] = (unsigned char)(0xC0u | (cp >> 6));
        o[1] = (unsigned char)(0x80u | (cp & 0x3Fu));
        return 2u;
    }
    if (cp < 0x10000u) {
        o[0] = (unsigned char)(0xE0u | (cp >> 12));
        o[1] = (unsigned char)(0x80u | ((cp >> 6) & 0x3Fu));
        o[2] = (unsigned char)(0x80u | (cp & 0x3Fu));
        return 3u;
    }
    o[0] = (unsigned char)(0xF0u | (cp >> 18));
    o[1] = (unsigned char)(0x80u | ((cp >> 12) & 0x3Fu));
    o[2] = (unsigned char)(0x80u | ((cp >> 6) & 0x3Fu));
    o[3] = (unsigned char)(0x80u | (cp & 0x3Fu));
    return 4u;
}

/* ------------------------------------------------------------------ */
/* Tabelle Unicode                                                     */
/* ------------------------------------------------------------------ */

#define N_DI(t) (sizeof(t) / sizeof((t)[0]))

static int in_classe(const uint32_t (*t)[2], size_t n, uint32_t c)
{
    size_t a = 0u, b = n;
    while (a < b) {
        size_t m = a + (b - a) / 2u;
        if (c > t[m][1]) {
            a = m + 1u;
        } else if (c < t[m][0]) {
            b = m;
        } else {
            return 1;
        }
    }
    return 0;
}

enum { C_ALTRO, C_LETTERA, C_NUMERO, C_SPAZIO, C_ACAPO };

static unsigned char classe_di(uint32_t c)
{
    if (c == '\r' || c == '\n') {
        return C_ACAPO;
    }
    if (in_classe(UT_LETTERE, N_DI(UT_LETTERE), c)) {
        return C_LETTERA;
    }
    if (in_classe(UT_NUMERI, N_DI(UT_NUMERI), c)) {
        return C_NUMERO;
    }
    if (in_classe(UT_SPAZI, N_DI(UT_SPAZI), c)) {
        return C_SPAZIO;
    }
    return C_ALTRO;
}

static uint32_t ccc_di(uint32_t c)
{
    size_t a = 0u, b = N_DI(UT_CCC);
    if (c < 0x300u) {
        return 0u;
    }
    while (a < b) {
        size_t m = a + (b - a) / 2u;
        if (UT_CCC[m][0] < c) {
            a = m + 1u;
        } else {
            b = m;
        }
    }
    return a < N_DI(UT_CCC) && UT_CCC[a][0] == c ? UT_CCC[a][1] : 0u;
}

/* Sillabe coreane: si scompongono e ricompongono con una formula. */
#define H_S 0xAC00u
#define H_L 0x1100u
#define H_V 0x1161u
#define H_T 0x11A7u
#define H_NL 19u
#define H_NV 21u
#define H_NT 28u
#define H_NS (H_NL * H_NV * H_NT)

/* Un passo di scomposizione: 0 = il carattere non si scompone. */
static int scomponi(uint32_t c, uint32_t *x, uint32_t *y)
{
    size_t a = 0u, b = N_DI(UT_SCOMP);
    if (c < 0xC0u) {
        return 0;
    }
    if (c >= H_S && c < H_S + H_NS) {
        uint32_t s = c - H_S;
        if (s % H_NT != 0u) {
            *x = c - s % H_NT;
            *y = H_T + s % H_NT;
        } else {
            *x = H_L + s / (H_NV * H_NT);
            *y = H_V + s % (H_NV * H_NT) / H_NT;
        }
        return 1;
    }
    while (a < b) {
        size_t m = a + (b - a) / 2u;
        if (UT_SCOMP[m][0] < c) {
            a = m + 1u;
        } else {
            b = m;
        }
    }
    if (a < N_DI(UT_SCOMP) && UT_SCOMP[a][0] == c) {
        *x = UT_SCOMP[a][1];
        *y = UT_SCOMP[a][2];
        return 1;
    }
    return 0;
}

/* Carattere composto da x + y, 0 se non esiste. */
static uint32_t componi(uint32_t x, uint32_t y)
{
    size_t a = 0u, b = N_DI(UT_COMP);
    if (x >= H_L && x < H_L + H_NL && y >= H_V && y < H_V + H_NV) {
        return H_S + ((x - H_L) * H_NV + (y - H_V)) * H_NT;
    }
    if (x >= H_S && x < H_S + H_NS && (x - H_S) % H_NT == 0u &&
        y > H_T && y < H_T + H_NT) {
        return x + (y - H_T);
    }
    while (a < b) {
        size_t m = a + (b - a) / 2u;
        if (UT_COMP[m][0] < x || (UT_COMP[m][0] == x && UT_COMP[m][1] < y)) {
            a = m + 1u;
        } else {
            b = m;
        }
    }
    return a < N_DI(UT_COMP) && UT_COMP[a][0] == x && UT_COMP[a][1] == y
               ? UT_COMP[a][2] : 0u;
}

/* ------------------------------------------------------------------ */
/* NFC, tenendo il conto di quali byte originali finiscono dove        */
/* ------------------------------------------------------------------ */

typedef struct {
    uint32_t c;
    uint32_t ccc;
    size_t da, a; /* byte originali [da, a) */
} segno;

typedef struct {
    segno *v;
    size_t n, cap;
} segni;

static int segni_push(segni *s, uint32_t c, size_t da, size_t a)
{
    if (s->n == s->cap) {
        size_t cap = s->cap == 0u ? 64u : s->cap * 2u;
        segno *v = (segno *)realloc(s->v, cap * sizeof(*v));
        if (v == NULL) {
            return -1;
        }
        s->v = v;
        s->cap = cap;
    }
    s->v[s->n].c = c;
    s->v[s->n].ccc = ccc_di(c);
    s->v[s->n].da = da;
    s->v[s->n].a = a;
    s->n++;
    return 0;
}

/* Scomposizione completa. La profondita' e' quella delle tabelle (<= 4). */
static int push_scomposto(segni *s, uint32_t c, size_t da, size_t a)
{
    uint32_t x, y;
    if (!scomponi(c, &x, &y)) {
        return segni_push(s, c, da, a);
    }
    if (push_scomposto(s, x, da, a) != 0) {
        return -1;
    }
    return y != 0u ? push_scomposto(s, y, da, a) : 0;
}

/* Ordinamento stabile per classe di v[0..n) (merge sort, tmp di n posti):
 * una fila lunghissima di accenti non deve costare n^2. */
static void ordina(segno *v, segno *tmp, size_t n)
{
    size_t passo, i;
    for (passo = 1u; passo < n; passo *= 2u) {
        for (i = 0; i < n; i += 2u * passo) {
            size_t m = i + passo < n ? i + passo : n;
            size_t f = m + passo < n ? m + passo : n;
            size_t a = i, b = m, k = i;
            while (a < m && b < f) {
                tmp[k++] = v[b].ccc < v[a].ccc ? v[b++] : v[a++];
            }
            while (a < m) {
                tmp[k++] = v[a++];
            }
            while (b < f) {
                tmp[k++] = v[b++];
            }
        }
        memcpy(v, tmp, n * sizeof(*v));
    }
}

static int nfc(segni *s)
{
    size_t i, j, n = 0u, base = NESSUNO, g = 0u;
    size_t *inizi;
    segno *tmp;

    if (s->n == 0u) {
        return 0;
    }
    /* 1. ordine canonico: ogni fila di segni combinanti, per classe */
    tmp = (segno *)malloc(s->n * sizeof(*tmp));
    if (tmp == NULL) {
        return -1;
    }
    for (i = 0; i < s->n; i = j + 1u) {
        for (j = i; j < s->n && s->v[j].ccc != 0u; j++) {
        }
        if (j - i > 1u) {
            ordina(s->v + i, tmp, j - i);
        }
    }
    free(tmp);
    /* 2. composizione: un segno si unisce alla base se niente lo blocca */
    for (i = 0; i < s->n; i++) {
        segno x = s->v[i];
        if (base != NESSUNO &&
            (base + 1u == n || s->v[n - 1u].ccc < x.ccc)) {
            uint32_t c = componi(s->v[base].c, x.c);
            if (c != 0u) {
                segno *b = &s->v[base];
                b->c = c;
                b->da = x.da < b->da ? x.da : b->da;
                b->a = x.a > b->a ? x.a : b->a;
                continue;
            }
        }
        if (x.ccc == 0u) {
            base = n;
        }
        s->v[n++] = x;
    }
    s->n = n;
    /* 3. posizioni: se due intervalli si accavallano (riordino, fusione sopra
     * un altro segno) il gruppo intero prende l'intervallo comune */
    inizi = (size_t *)malloc(n * sizeof(*inizi));
    if (inizi == NULL) {
        return -1;
    }
    /* pila di gruppi: il primo elemento di ognuno porta l'intervallo */
    for (i = 0; i < n; i++) {
        inizi[g++] = i;
        while (g > 1u && s->v[inizi[g - 2u]].a > s->v[inizi[g - 1u]].da) {
            segno *u = &s->v[inizi[g - 2u]];
            const segno *w = &s->v[inizi[g - 1u]];
            u->da = w->da < u->da ? w->da : u->da;
            u->a = w->a > u->a ? w->a : u->a;
            g--;
        }
    }
    for (i = 0; i < g; i++) {
        size_t fine = i + 1u < g ? inizi[i + 1u] : n;
        for (j = inizi[i] + 1u; j < fine; j++) {
            s->v[j].da = s->v[inizi[i]].da;
            s->v[j].a = s->v[inizi[i]].a;
        }
    }
    free(inizi);
    return 0;
}

/* ------------------------------------------------------------------ */
/* Taglio in pezzi                                                     */
/* ------------------------------------------------------------------ */

/*
 * La regola di Qwen2, scritta a mano, prima alternativa che va bene:
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)
 *   | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}
 *   | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
 * Ritorna la fine del pezzo che comincia in i (sempre > i).
 */
static size_t taglia(const segno *v, const unsigned char *k, size_t n, size_t i)
{
    size_t j;

    if (v[i].c == '\'' && i + 1u < n) {
        uint32_t a = v[i + 1u].c | 0x20u;
        uint32_t b = i + 2u < n ? (v[i + 2u].c | 0x20u) : 0u;
        /* U+017F, la s lunga, per (?i) vale una s */
        if ((v[i + 1u].c < 0x80u && (a == 's' || a == 't' || a == 'm' ||
                                     a == 'd')) || v[i + 1u].c == 0x17Fu) {
            return i + 2u;
        }
        if (v[i + 1u].c < 0x80u && i + 2u < n && v[i + 2u].c < 0x80u &&
            ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') ||
             (a == 'l' && b == 'l'))) {
            return i + 3u;
        }
    }
    j = i;
    if (k[j] == C_ALTRO || k[j] == C_SPAZIO) {
        j++;
    }
    if (j < n && k[j] == C_LETTERA) {
        while (j < n && k[j] == C_LETTERA) {
            j++;
        }
        return j;
    }
    if (k[i] == C_NUMERO) {
        return i + 1u;
    }
    j = v[i].c == ' ' ? i + 1u : i;
    if (j < n && k[j] == C_ALTRO) {
        while (j < n && k[j] == C_ALTRO) {
            j++;
        }
        while (j < n && k[j] == C_ACAPO) {
            j++;
        }
        return j;
    }
    /* resta una fila di spazi e a capo, [i, j) */
    {
        size_t dopo_acapo = NESSUNO;
        for (j = i; j < n && (k[j] == C_SPAZIO || k[j] == C_ACAPO); j++) {
            if (k[j] == C_ACAPO) {
                dopo_acapo = j + 1u;
            }
        }
        if (dopo_acapo != NESSUNO) {
            return dopo_acapo;
        }
    }
    /* l'ultimo spazio prima di una parola resta alla parola */
    if (j < n && j - i > 1u) {
        return j - 1u;
    }
    return j;
}

/* ------------------------------------------------------------------ */
/* Fusione a coppie                                                    */
/* ------------------------------------------------------------------ */

static size_t mescola(uint64_t x)
{
    x ^= x >> 31;
    x *= 0x9E3779B97F4A7C15u;
    x ^= x >> 29;
    return (size_t)x;
}

static const fusione *cerca(const tokenizer *t, uint32_t a, uint32_t b)
{
    uint64_t c = (uint64_t)a << 32 | b;
    size_t i = mescola(c) & t->maschera;
    while (t->fusioni[i].coppia != VUOTA) {
        if (t->fusioni[i].coppia == c) {
            return &t->fusioni[i];
        }
        i = (i + 1u) & t->maschera;
    }
    return NULL;
}

typedef struct {
    uint32_t id;
    size_t da, a;        /* byte originali */
    size_t prima, dopo;  /* lista doppia; NESSUNO = fine */
    int vivo;
} simbolo;

typedef struct {
    uint32_t rango;
    uint32_t nuovo;
    size_t pos;
} candidato;

typedef struct {
    simbolo *s;
    candidato *h;  /* heap: rango minore, poi posizione minore */
    size_t nh;
} banco_bpe;

static int prima_di(const candidato *a, const candidato *b)
{
    return a->rango != b->rango ? a->rango < b->rango : a->pos < b->pos;
}

static void proponi(const tokenizer *t, banco_bpe *w, size_t i)
{
    const fusione *f;
    size_t k;
    candidato c;
    if (i == NESSUNO || w->s[i].dopo == NESSUNO) {
        return;
    }
    f = cerca(t, w->s[i].id, w->s[w->s[i].dopo].id);
    if (f == NULL) {
        return;
    }
    c.rango = f->rango;
    c.nuovo = f->nuovo;
    c.pos = i;
    for (k = w->nh++; k > 0u && prima_di(&c, &w->h[(k - 1u) / 2u]);
         k = (k - 1u) / 2u) {
        w->h[k] = w->h[(k - 1u) / 2u];
    }
    w->h[k] = c;
}

static candidato estrai(banco_bpe *w)
{
    candidato cima = w->h[0], c = w->h[--w->nh];
    size_t k = 0u;
    for (;;) {
        size_t f = 2u * k + 1u;
        if (f >= w->nh) {
            break;
        }
        if (f + 1u < w->nh && prima_di(&w->h[f + 1u], &w->h[f])) {
            f++;
        }
        if (!prima_di(&w->h[f], &c)) {
            break;
        }
        w->h[k] = w->h[f];
        k = f;
    }
    w->h[k] = c;
    return cima;
}

static int lista_push(tok_lista *l, uint32_t id, size_t da, size_t a)
{
    if (l->n == l->cap) {
        size_t cap = l->cap == 0u ? 64u : l->cap * 2u;
        int64_t *x = (int64_t *)realloc(l->id, cap * sizeof(*x));
        size_t *y;
        if (x == NULL) {
            return -1;
        }
        l->id = x;
        y = (size_t *)realloc(l->inizio, cap * sizeof(*y));
        if (y == NULL) {
            return -1;
        }
        l->inizio = y;
        y = (size_t *)realloc(l->fine, cap * sizeof(*y));
        if (y == NULL) {
            return -1;
        }
        l->fine = y;
        l->cap = cap;
    }
    l->id[l->n] = (int64_t)id;
    l->inizio[l->n] = da;
    l->fine[l->n] = a;
    l->n++;
    return 0;
}

/* Fonde i primi n simboli di w e accoda i token. Ogni fusione toglie un
 * simbolo e propone al massimo due coppie: il heap sta in 3n posti. */
static int fondi(const tokenizer *t, banco_bpe *w, size_t n, tok_lista *l)
{
    size_t i;
    w->nh = 0u;
    for (i = 0; i < n; i++) {
        w->s[i].prima = i > 0u ? i - 1u : NESSUNO;
        w->s[i].dopo = i + 1u < n ? i + 1u : NESSUNO;
        w->s[i].vivo = 1;
    }
    for (i = 0; i < n; i++) {
        proponi(t, w, i);
    }
    while (w->nh > 0u) {
        candidato c = estrai(w);
        simbolo *x = &w->s[c.pos], *y;
        const fusione *f;
        if (!x->vivo || x->dopo == NESSUNO) {
            continue;
        }
        y = &w->s[x->dopo];
        f = cerca(t, x->id, y->id);
        if (f == NULL || f->nuovo != c.nuovo) {
            continue; /* proposta vecchia: la coppia e' cambiata */
        }
        x->id = c.nuovo;
        x->da = y->da < x->da ? y->da : x->da;
        x->a = y->a > x->a ? y->a : x->a;
        y->vivo = 0;
        x->dopo = y->dopo;
        if (x->dopo != NESSUNO) {
            w->s[x->dopo].prima = c.pos;
        }
        proponi(t, w, x->prima);
        proponi(t, w, c.pos);
    }
    for (i = 0; i != NESSUNO; i = w->s[i].dopo) {
        if (lista_push(l, w->s[i].id, w->s[i].da, w->s[i].a) != 0) {
            return -1;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Codifica                                                            */
/* ------------------------------------------------------------------ */

/* Codifica testo[da..a), senza token speciali. */
static int codifica_tratto(const tokenizer *t, const unsigned char *testo,
                           size_t da, size_t a, tok_lista *l,
                           char *err, size_t errcap)
{
    segni s = {NULL, 0u, 0u};
    unsigned char *classi = NULL;
    banco_bpe w = {NULL, NULL, 0u};
    size_t cap_w = 0u, i, j, p;
    int rc = -1;

    for (p = da; p < a;) {
        uint32_t c = 0u;
        int k = leggi_utf8(testo + p, a - p, &c);
        if (k <= 0) {
            snprintf(err, errcap, "testo non UTF-8 al byte %llu",
                     (unsigned long long)p);
            goto fine;
        }
        if (push_scomposto(&s, c, p, p + (size_t)k) != 0) {
            goto memoria;
        }
        p += (size_t)k;
    }
    if (nfc(&s) != 0) {
        goto memoria;
    }
    classi = (unsigned char *)malloc(s.n + 1u);
    if (classi == NULL) {
        goto memoria;
    }
    for (i = 0; i < s.n; i++) {
        classi[i] = classe_di(s.v[i].c);
    }
    for (i = 0; i < s.n; i = j) {
        size_t nb = 0u, q;
        j = taglia(s.v, classi, s.n, i);
        if (4u * (j - i) > cap_w) {
            size_t cap = 4u * (j - i) > 2u * cap_w ? 4u * (j - i) : 2u * cap_w;
            simbolo *ns = (simbolo *)realloc(w.s, cap * sizeof(*ns));
            candidato *nh;
            if (ns == NULL) {
                goto memoria;
            }
            w.s = ns;
            nh = (candidato *)realloc(w.h, 3u * cap * sizeof(*nh));
            if (nh == NULL) {
                goto memoria;
            }
            w.h = nh;
            cap_w = cap;
        }
        for (q = i; q < j; q++) {
            unsigned char u[4];
            const segno *g = &s.v[q];
            size_t len = scrivi_utf8(u, g->c), z;
            /* intatto: solo lui in questo intervallo, e byte uguali */
            int intatto = g->a - g->da == len &&
                          memcmp(u, testo + g->da, len) == 0;
            for (z = 0; z < len; z++) {
                simbolo *x = &w.s[nb++];
                x->id = t->byte_id[u[z]];
                x->da = intatto ? g->da + z : g->da;
                x->a = intatto ? g->da + z + 1u : g->a;
            }
        }
        if (fondi(t, &w, nb, l) != 0) {
            goto memoria;
        }
    }
    rc = 0;
    goto fine;
memoria:
    snprintf(err, errcap, "memoria esaurita nella codifica");
fine:
    free(s.v);
    free(classi);
    free(w.s);
    free(w.h);
    return rc;
}

/* Token aggiunto piu' lungo che comincia in testo[p], NESSUNO se non c'e'. */
static size_t speciale_in(const tokenizer *t, const unsigned char *testo,
                          size_t p, size_t len)
{
    size_t i, meglio = NESSUNO;
    for (i = 0; i < t->n_aggiunti; i++) {
        const parola *v = &t->voci[t->aggiunti[i]];
        if (v->len <= len - p && v->b[0] == testo[p] &&
            memcmp(v->b, testo + p, v->len) == 0 &&
            (meglio == NESSUNO || v->len > t->voci[meglio].len)) {
            meglio = t->aggiunti[i];
        }
    }
    return meglio;
}

int tok_codifica(const tokenizer *t, const char *testo, size_t len,
                 unsigned opzioni, tok_lista *l, char *err, size_t errcap)
{
    const unsigned char *u = (const unsigned char *)testo;
    size_t da = 0u, p = 0u;

    if (errcap > 0u) {
        err[0] = '\0';
    }
    while ((opzioni & TOK_SPECIALI) != 0u && p < len) {
        size_t id = speciale_in(t, u, p, len);
        if (id == NESSUNO) {
            p++;
            continue;
        }
        if (codifica_tratto(t, u, da, p, l, err, errcap) != 0) {
            return -1;
        }
        da = p + t->voci[id].len;
        if (lista_push(l, (uint32_t)id, p, da) != 0) {
            snprintf(err, errcap, "memoria esaurita nella codifica");
            return -1;
        }
        p = da;
    }
    return codifica_tratto(t, u, da, len, l, err, errcap);
}

void tok_lista_libera(tok_lista *l)
{
    free(l->id);
    free(l->inizio);
    free(l->fine);
    memset(l, 0, sizeof(*l));
}

const unsigned char *tok_byte(const tokenizer *t, int64_t id, size_t *len)
{
    if (id < 0 || (uint64_t)id >= t->n_voci || t->voci[id].b == NULL) {
        return NULL;
    }
    *len = t->voci[id].len;
    return t->voci[id].b;
}

int64_t tok_speciale(const tokenizer *t, const char *contenuto)
{
    size_t i, n = strlen(contenuto);
    for (i = 0; i < t->n_aggiunti; i++) {
        const parola *v = &t->voci[t->aggiunti[i]];
        if (v->len == n && memcmp(v->b, contenuto, n) == 0) {
            return (int64_t)t->aggiunti[i];
        }
    }
    return -1;
}

/* ------------------------------------------------------------------ */
/* Flusso                                                              */
/* ------------------------------------------------------------------ */

static size_t sostituto(char *out)
{
    memcpy(out, "\xEF\xBF\xBD", 3u);
    return 3u;
}

size_t tok_flusso_aggiungi(tok_flusso *f, const unsigned char *b, size_t len,
                           char *out)
{
    size_t i, n = 0u;
    for (i = 0; i < len; i++) {
        f->attesa[f->n++] = b[i];
        while (f->n > 0u) {
            uint32_t c;
            int k = leggi_utf8(f->attesa, f->n, &c);
            size_t via;
            if (k == 0) {
                break; /* carattere a meta': si aspetta */
            }
            if (k > 0) {
                via = (size_t)k;
                memcpy(out + n, f->attesa, via);
                n += via;
            } else {
                via = (size_t)-k;
                n += sostituto(out + n);
            }
            f->n -= via;
            memmove(f->attesa, f->attesa + via, f->n);
        }
    }
    return n;
}

size_t tok_flusso_chiudi(tok_flusso *f, char *out)
{
    size_t n = f->n > 0u ? sostituto(out) : 0u;
    f->n = 0u;
    return n;
}

/* ------------------------------------------------------------------ */
/* Caricamento                                                         */
/* ------------------------------------------------------------------ */

/* vocab.json e merges.txt scrivono ogni byte come un carattere stampabile
 * (alfabeto di GPT-2): i 188 byte stampabili restano se stessi, gli altri
 * diventano U+0100, U+0101, ... Qui la mappa inversa. */
static void alfabeto(int inversa[0x144])
{
    int b, n = 0x100;
    for (b = 0; b < 0x144; b++) {
        inversa[b] = -1;
    }
    for (b = 0; b < 256; b++) {
        if ((b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE) {
            inversa[b] = b;
        } else {
            inversa[n++] = b;
        }
    }
}

/* Traduce in byte la voce s[0..n). Scrive in o (n byte bastano). -1: errore. */
static int in_byte(const int inversa[0x144], const char *s, size_t n,
                   unsigned char *o, size_t *len)
{
    size_t p = 0u;
    *len = 0u;
    while (p < n) {
        uint32_t c = 0u;
        int k = leggi_utf8((const unsigned char *)s + p, n - p, &c);
        if (k <= 0 || c >= 0x144u || inversa[c] < 0) {
            return -1;
        }
        o[(*len)++] = (unsigned char)inversa[c];
        p += (size_t)k;
    }
    return *len > 0u ? 0 : -1;
}

/* Tabella temporanea byte -> id, serve solo a leggere merges.txt. */
typedef struct {
    uint32_t *id; /* UINT32_MAX = libera */
    size_t maschera;
} indice;

static size_t impronta(const unsigned char *b, size_t n)
{
    uint64_t h = 0xCBF29CE484222325u;
    size_t i;
    for (i = 0; i < n; i++) {
        h = (h ^ b[i]) * 0x100000001B3u;
    }
    return mescola(h);
}

static uint32_t *posto(const tokenizer *t, const indice *x,
                       const unsigned char *b, size_t n)
{
    size_t i = impronta(b, n) & x->maschera;
    while (x->id[i] != UINT32_MAX) {
        const parola *v = &t->voci[x->id[i]];
        if (v->len == n && memcmp(v->b, b, n) == 0) {
            break;
        }
        i = (i + 1u) & x->maschera;
    }
    return &x->id[i];
}

static size_t potenza_sopra(size_t n)
{
    size_t p = 16u;
    while (p < n) {
        p *= 2u;
    }
    return p;
}

/* Registra i byte di un id nuovo. */
static int metti_voce(tokenizer *t, int64_t id, const unsigned char *b, size_t n)
{
    if (id < 0 || (uint64_t)id >= t->n_voci || t->voci[id].b != NULL) {
        return -1;
    }
    t->voci[id].b = (unsigned char *)malloc(n);
    if (t->voci[id].b == NULL) {
        return -1;
    }
    memcpy(t->voci[id].b, b, n);
    t->voci[id].len = n;
    return 0;
}

static char *leggi_da(const char *dir, const char *nome, size_t *len,
                      char *err, size_t errcap)
{
    char path[1024];
    int n = snprintf(path, sizeof(path), "%s/%s", dir, nome);
    if (n < 0 || (size_t)n >= sizeof(path)) {
        snprintf(err, errcap, "percorso troppo lungo: %s", nome);
        return NULL;
    }
    return jm_slurp(path, len, err, errcap);
}

static int opzione_attiva(jm_val *v, const char *nome)
{
    jm_val *o = jm_obj_get(v, nome);
    return o != NULL && (o->type != JM_BOOL || o->boolean);
}

/* vocab.json + token aggiunti di tokenizer_config.json. */
static int carica_voci(tokenizer *t, const char *dir, const int inversa[0x144],
                       indice *x, char *err, size_t errcap)
{
    jm_arena ar = {NULL};
    jm_val *voc, *conf, *agg;
    char *bv = NULL, *bc = NULL;
    unsigned char *tmp = NULL;
    size_t lv = 0u, lc = 0u, i, n;
    int rc = -1;

    bv = leggi_da(dir, "vocab.json", &lv, err, errcap);
    if (bv == NULL || (voc = jm_parse(bv, lv, &ar, err, errcap)) == NULL) {
        goto fine;
    }
    bc = leggi_da(dir, "tokenizer_config.json", &lc, err, errcap);
    if (bc == NULL || (conf = jm_parse(bc, lc, &ar, err, errcap)) == NULL) {
        goto fine;
    }
    agg = jm_obj_get(conf, "added_tokens_decoder");
    if (voc->type != JM_OBJ || voc->n_pairs < 256u || agg == NULL ||
        agg->type != JM_OBJ) {
        snprintf(err, errcap, "vocab.json o added_tokens_decoder malformati");
        goto fine;
    }
    n = voc->n_pairs;
    if (n > 10000000u || agg->n_pairs > 10000u) {
        snprintf(err, errcap, "vocabolario oltre i limiti");
        goto fine;
    }
    /* gli id devono essere 0..n-1 e i token aggiunti venire subito dopo */
    t->n_voci = n + agg->n_pairs;
    t->voci = (parola *)calloc(t->n_voci, sizeof(*t->voci));
    t->aggiunti = (uint32_t *)malloc((agg->n_pairs + 1u) * sizeof(uint32_t));
    x->maschera = potenza_sopra(2u * n) - 1u;
    x->id = (uint32_t *)malloc((x->maschera + 1u) * sizeof(uint32_t));
    tmp = (unsigned char *)malloc(lv + 1u);
    if (t->voci == NULL || t->aggiunti == NULL || x->id == NULL || tmp == NULL) {
        snprintf(err, errcap, "memoria esaurita per il vocabolario");
        goto fine;
    }
    memset(x->id, 0xFF, (x->maschera + 1u) * sizeof(uint32_t));
    for (i = 0; i < n; i++) {
        const char *chiave = voc->pairs[i].key;
        jm_val *v = voc->pairs[i].val;
        size_t len;
        uint32_t *q;
        if (v->type != JM_NUM || !v->is_int || v->inum >= (int64_t)n ||
            in_byte(inversa, chiave, strlen(chiave), tmp, &len) != 0 ||
            metti_voce(t, v->inum, tmp, len) != 0) {
            snprintf(err, errcap, "vocab.json: voce %llu ('%s') non valida",
                     (unsigned long long)i, chiave);
            goto fine;
        }
        q = posto(t, x, tmp, len);
        if (*q != UINT32_MAX) {
            snprintf(err, errcap, "vocab.json: '%s' compare due volte", chiave);
            goto fine;
        }
        *q = (uint32_t)v->inum;
    }
    for (i = 0; i < agg->n_pairs; i++) {
        jm_val *v = agg->pairs[i].val, *c = jm_obj_get(v, "content");
        char *f;
        long id = strtol(agg->pairs[i].key, &f, 10);
        if (*f != '\0' || c == NULL || c->type != JM_STR || c->str[0] == '\0' ||
            opzione_attiva(v, "lstrip") || opzione_attiva(v, "rstrip") ||
            opzione_attiva(v, "single_word") || opzione_attiva(v, "normalized") ||
            metti_voce(t, id, (unsigned char *)c->str, strlen(c->str)) != 0) {
            snprintf(err, errcap, "token aggiunto '%s' non supportato",
                     agg->pairs[i].key);
            goto fine;
        }
        t->aggiunti[t->n_aggiunti++] = (uint32_t)id;
    }
    for (i = 0; i < 256u; i++) {
        unsigned char b = (unsigned char)i;
        t->byte_id[i] = *posto(t, x, &b, 1u);
        if (t->byte_id[i] == UINT32_MAX) {
            snprintf(err, errcap, "vocab.json: manca il byte %u", (unsigned)i);
            goto fine;
        }
    }
    rc = 0;
fine:
    free(bv);
    free(bc);
    free(tmp);
    jm_arena_free(&ar);
    return rc;
}

/* merges.txt: una coppia per riga, la prima riga e' la piu' prioritaria. */
static int carica_fusioni(tokenizer *t, const char *dir,
                          const int inversa[0x144], const indice *x,
                          char *err, size_t errcap)
{
    size_t len = 0u, p, righe = 1u, rango = 0u, i;
    char *b = leggi_da(dir, "merges.txt", &len, err, errcap);
    unsigned char *tmp;
    int rc = -1;

    if (b == NULL) {
        return -1;
    }
    for (p = 0; p < len; p++) {
        righe += b[p] == '\n';
    }
    t->maschera = potenza_sopra(2u * righe) - 1u;
    t->fusioni = (fusione *)malloc((t->maschera + 1u) * sizeof(*t->fusioni));
    tmp = (unsigned char *)malloc(len + 1u);
    if (t->fusioni == NULL || tmp == NULL) {
        snprintf(err, errcap, "memoria esaurita per le fusioni");
        goto fine;
    }
    for (i = 0; i <= t->maschera; i++) {
        t->fusioni[i].coppia = VUOTA;
    }
    for (p = 0; p < len;) {
        const char *r = b + p, *spazio;
        const char *f = (const char *)memchr(r, '\n', len - p);
        size_t n = f != NULL ? (size_t)(f - r) : len - p, na, nb;
        uint32_t ia, ib, ic;
        uint64_t c;
        p += n + 1u;
        if (n > 0u && r[n - 1u] == '\r') {
            n--;
        }
        if (n == 0u || (n >= 8u && memcmp(r, "#version", 8u) == 0)) {
            continue;
        }
        spazio = (const char *)memchr(r, ' ', n);
        if (spazio == NULL ||
            in_byte(inversa, r, (size_t)(spazio - r), tmp, &na) != 0 ||
            in_byte(inversa, spazio + 1, n - (size_t)(spazio - r) - 1u,
                    tmp + na, &nb) != 0) {
            snprintf(err, errcap, "merges.txt: fusione %llu malformata",
                     (unsigned long long)rango);
            goto fine;
        }
        ia = *posto(t, x, tmp, na);
        ib = *posto(t, x, tmp + na, nb);
        ic = *posto(t, x, tmp, na + nb);
        if (ia == UINT32_MAX || ib == UINT32_MAX || ic == UINT32_MAX) {
            snprintf(err, errcap, "merges.txt: fusione %llu fuori vocabolario",
                     (unsigned long long)rango);
            goto fine;
        }
        c = (uint64_t)ia << 32 | ib;
        i = mescola(c) & t->maschera;
        while (t->fusioni[i].coppia != VUOTA && t->fusioni[i].coppia != c) {
            i = (i + 1u) & t->maschera;
        }
        if (t->fusioni[i].coppia == c) {
            snprintf(err, errcap, "merges.txt: fusione %llu ripetuta",
                     (unsigned long long)rango);
            goto fine;
        }
        t->fusioni[i].coppia = c;
        t->fusioni[i].rango = (uint32_t)rango++;
        t->fusioni[i].nuovo = ic;
    }
    rc = 0;
fine:
    free(b);
    free(tmp);
    return rc;
}

tokenizer *tok_carica(const char *dir, char *err, size_t errcap)
{
    tokenizer *t = (tokenizer *)calloc(1u, sizeof(*t));
    indice x = {NULL, 0u};
    int inversa[0x144];
    int rc;

    if (errcap > 0u) {
        err[0] = '\0';
    }
    if (t == NULL) {
        snprintf(err, errcap, "memoria esaurita");
        return NULL;
    }
    alfabeto(inversa);
    rc = carica_voci(t, dir, inversa, &x, err, errcap);
    if (rc == 0) {
        rc = carica_fusioni(t, dir, inversa, &x, err, errcap);
    }
    free(x.id);
    if (rc != 0) {
        tok_libera(t);
        return NULL;
    }
    return t;
}

void tok_libera(tokenizer *t)
{
    size_t i;
    if (t == NULL) {
        return;
    }
    for (i = 0; t->voci != NULL && i < t->n_voci; i++) {
        free(t->voci[i].b);
    }
    free(t->voci);
    free(t->fusioni);
    free(t->aggiunti);
    free(t);
}
