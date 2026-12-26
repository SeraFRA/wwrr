/*
 * tokenizer.h — BPE a byte di Qwen2 in C11 puro (M5, docs/M5.md).
 *
 * Testo UTF-8 -> token e ritorno. Non conosce il motore e il motore non
 * conosce lui: li mette insieme chi chiama (src/wwrr.c).
 *
 * IL CAMMINO, uguale al riferimento (transformers 5.27.1, Qwen2Tokenizer):
 *   1. normalizzazione NFC;
 *   2. taglio in pezzi con la regola fissa di Qwen2 (vedi taglia());
 *   3. fusione dei byte a coppie, dalla piu' prioritaria di merges.txt.
 *
 * CHI CHIAMA DICHIARA: di default «<|im_end|>» dentro un testo e' testo
 * come un altro. Diventa un token speciale solo con TOK_SPECIALI: una nota
 * di memoria non deve poter dare comandi al modello.
 *
 * POSIZIONI: ogni token porta [inizio, fine) in byte nel testo ORIGINALE.
 * Se il testo e' gia' NFC l'intervallo contiene esattamente i byte del token
 * (un token puo' essere mezzo carattere). Se NFC ha fuso o riordinato piu'
 * caratteri, i token nati da li' hanno tutti l'intervallo del gruppo intero.
 *
 * LIMITI DICHIARATI: solo il tokenizer di Qwen2; testo UTF-8 valido, altrimenti
 * rifiuto con la posizione del byte sbagliato; token aggiunti con opzioni
 * lstrip/rstrip/single_word/normalized attive: rifiuto al caricamento.
 */

#ifndef WWRR_TOKENIZER_H
#define WWRR_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

typedef struct tokenizer tokenizer;

typedef struct {
    int64_t *id;     /* n token */
    size_t *inizio;  /* byte nel testo originale */
    size_t *fine;
    size_t n;
    size_t cap;
} tok_lista;

#define TOK_SPECIALI 1u /* riconosce i token aggiunti dentro il testo */

/* Legge vocab.json, merges.txt e tokenizer_config.json da `dir`.
 * Ritorna NULL con err compilato su ogni incoerenza. */
tokenizer *tok_carica(const char *dir, char *err, size_t errcap);
void tok_libera(tokenizer *t);

/* Accoda a `l` (inizializzata a {0}) i token di testo[0..len).
 * Ritorna 0 ok, -1 con err compilato: in quel caso `l` resta liberabile. */
int tok_codifica(const tokenizer *t, const char *testo, size_t len,
                 unsigned opzioni, tok_lista *l, char *err, size_t errcap);
void tok_lista_libera(tok_lista *l);

/* Byte di un token (NON e' detto che siano UTF-8 da soli). NULL se l'id non
 * esiste nel vocabolario. */
const unsigned char *tok_byte(const tokenizer *t, int64_t id, size_t *len);

/* Id del token aggiunto che si scrive esattamente cosi', -1 se non c'e'. */
int64_t tok_speciale(const tokenizer *t, const char *contenuto);

/*
 * Flusso: trasforma i byte dei token in testo stampabile man mano. Trattiene
 * i caratteri a meta' finche' non sono completi; un byte che non puo' far
 * parte di UTF-8 diventa U+FFFD, come nel riferimento.
 */
typedef struct {
    unsigned char attesa[4];
    size_t n;
} tok_flusso;

/* Scrive in out i caratteri completi; servono almeno 3 * (len + 4) byte.
 * Ritorna i byte scritti. */
size_t tok_flusso_aggiungi(tok_flusso *f, const unsigned char *b, size_t len,
                           char *out);
/* Fine del testo: un carattere rimasto a meta' diventa U+FFFD. */
size_t tok_flusso_chiudi(tok_flusso *f, char *out);

#endif /* WWRR_TOKENIZER_H */
