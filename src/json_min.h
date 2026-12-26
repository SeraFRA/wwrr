/*
 * json_min.h — parser JSON minimo condiviso di wwrr (M2).
 *
 * Nel M1 il parser viveva dentro src/safetensors.c (statico, solo per
 * l'header safetensors). Il M2 lo riusa per weights/config.json e per
 * fixture/riferimento.json: una sola fonte di verita', come vuole il
 * metodo. Il codice e' lo STESSO del M1, spostato qui con prefisso jm_;
 * il gate S1 (prove/prova_loader.c) deve restare verde identico.
 *
 * LIMITI DICHIARATI (in testa, non si scoprono in produzione):
 *   - oggetti, array, stringhe, numeri, true/false/null. Nient'altro.
 *   - profondita' massima 32 livelli (JM_MAX_DEPTH): oltre, rifiuto.
 *   - stringhe: tutti gli escape JSON; \uXXXX diventa UTF-8, coppie
 *     surrogate comprese (da M5, codice preso da ddbb). Rifiuto per surrogati
 *     spaiati, \u0000 e caratteri di controllo non escapati. I byte >= 0x80
 *     passano come sono: chi vuole UTF-8 valido lo controlla.
 *   - numeri: grammatica JSON completa letta come double; dove serve un
 *     intero si controlla is_int (nessun '.', nessun esponente) e il range
 *     int64. Un numero frazionario li' e' rifiuto.
 *   - chiavi duplicate nello stesso oggetto: NON rilevate (limite
 *     dichiarato; nella validazione vince la prima occorrenza, jm_obj_get).
 *   - dopo la radice JSON qualsiasi byte residuo e' rifiuto ("spazzatura"):
 *     jm_parse lo controlla.
 *   - le allocazioni vivono nell'arena del chiamante (jm_arena): un solo
 *     giro di free con jm_arena_free, anche in caso di errore di parsing.
 *   - jm_slurp legge file di dimensione ragionevole (usa _fseeki64 su
 *     Windows, come safetensors.c: scelta dichiarata li' e qui).
 *
 * La DOM e' pubblica (struct in header) perche' i consumatori (loader
 * safetensors, config del forward, banco S2) la ispezionano direttamente;
 * le funzioni di parsing restano statiche in json_min.c.
 */

#ifndef WWRR_JSON_MIN_H
#define WWRR_JSON_MIN_H

#include <stddef.h>
#include <stdint.h>

#define JM_MAX_DEPTH 32

enum { JM_NULL, JM_BOOL, JM_NUM, JM_STR, JM_ARR, JM_OBJ };

typedef struct jm_val jm_val;

typedef struct {
    char *key;
    jm_val *val;
} jm_pair;

struct jm_val {
    int type;
    double num;      /* JM_NUM */
    int64_t inum;    /* JM_NUM, valido se is_int */
    int is_int;      /* JM_NUM */
    int boolean;     /* JM_BOOL */
    char *str;       /* JM_STR (arena) */
    jm_val **items;  /* JM_ARR (arena) */
    size_t n_items;
    size_t cap_items;
    jm_pair *pairs;  /* JM_OBJ (arena) */
    size_t n_pairs;
    size_t cap_pairs;
};

typedef struct jm_ablock {
    struct jm_ablock *next;
    size_t used;
    size_t cap;
    unsigned char data[];
} jm_ablock;

typedef struct {
    jm_ablock *head;
} jm_arena;

/* Libera tutti i blocchi dell'arena e azzera head. */
void jm_arena_free(jm_arena *a);

/* Parsa il documento JSON in buf[0..len). Ritorna la radice (in arena) o
 * NULL con err compilato. Controlla anche la spazzatura dopo la radice.
 * L'arena deve essere inizializzata dal chiamante (head = NULL). */
jm_val *jm_parse(const char *buf, size_t len, jm_arena *a,
                 char *err, size_t errcap);

/* Prima occorrenza della chiave in un oggetto JM_OBJ; NULL se assente o
 * se obj non e' un oggetto. */
jm_val *jm_obj_get(jm_val *obj, const char *key);

/* Legge un file intero in un buffer malloc'd NUL-terminato (il chiamante
 * libera con free). Ritorna NULL con err compilato su errore I/O.
 * len_out, se non NULL, riceve la lunghezza in byte (senza il NUL). */
char *jm_slurp(const char *path, size_t *len_out, char *err, size_t errcap);

#endif /* WWRR_JSON_MIN_H */
