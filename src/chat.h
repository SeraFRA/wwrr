/*
 * chat.h — una conversazione con un modello Instruct (M6, docs/M6.md).
 *
 * Sta sopra tokenizer.h e decode.h, che tra loro non si conoscono.
 *
 * LA STORIA E' UNA SOLA: `storia` contiene tutti i token della conversazione,
 * nell'ordine in cui il modello li deve vedere. La cache ne ha gia' letti i
 * primi c.len; ogni turno legge solo storia[c.len..n) e poi genera. Niente si
 * rilegge e niente si toglie: quando non c'e' piu' posto, chat_turno lo dice.
 *
 * CHI SCRIVE NON DA' COMANDI: il testo dei messaggi si codifica senza token
 * speciali. «<|im_end|>» scritto dall'utente resta testo.
 *
 * SCELTA DEL TOKEN: il piu' probabile, dopo la penalita' sulle ripetizioni di
 * generation_config.json (1,1 per Qwen). Nessuna casualita'. La penalita' vale
 * per ogni token gia' presente nella storia, come in transformers.
 *
 * LIMITI DICHIARATI: solo il formato ChatML di Qwen2.5, senza strumenti.
 */

#ifndef WWRR_CHAT_H
#define WWRR_CHAT_H

#include "decode.h"
#include "forward.h"
#include "tokenizer.h"

#include <stddef.h>
#include <stdint.h>

#define CHAT_FINE_MAX 8

/* quello che il modello usa se nessuno da' istruzioni (chat_template) */
#define CHAT_SISTEMA \
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

typedef struct {
    fw_model *m;             /* prestati: li libera chi li ha creati */
    const tokenizer *t;
    fw_kvcache c;
    int64_t *storia;         /* c.cap posti */
    size_t n;
    unsigned char *visto;    /* un segno per ogni id gia' nella storia */
    float penalita;
    int64_t fine[CHAT_FINE_MAX]; /* token che chiudono una risposta */
    size_t n_fine;
    int64_t im_start, im_end;
    int aperto;              /* 1: l'ultima risposta e' ancora da chiudere */
} chat;

/* Prepara una conversazione vuota: al massimo `contesto` token in tutto.
 * Legge generation_config.json da `dir`. 0 ok, -1 con err compilato. */
int chat_apri(chat *h, fw_model *m, const tokenizer *t, const char *dir,
              size_t contesto, char *err, size_t errcap);
void chat_chiudi(chat *h);

/* Dimentica tutto e ricomincia. */
void chat_azzera(chat *h);

/* Accoda un messaggio intero, come il chat_template del modello. `ruolo` e'
 * "system", "user" o "assistant". 0 ok, -1 errore, 1 non c'e' posto: la storia
 * resta com'era. */
int chat_messaggio(chat *h, const char *ruolo, const char *testo, size_t len,
                   char *err, size_t errcap);

/* Accoda l'inizio della risposta: da qui in poi parla il modello. */
int chat_apri_risposta(chat *h, char *err, size_t errcap);

typedef struct {
    size_t letti;     /* token elaborati prima della risposta */
    size_t generati;  /* token della risposta, senza quello di fine */
    int finito;       /* 1 chiuso dal modello, 0 fermato da n_max o da emetti */
    dec_times tempi;
} chat_esito;

/* Un turno: messaggio dell'utente, poi risposta di al massimo n_max token,
 * consegnati a `emetti` (il token di fine no). Se la storia e' vuota mette
 * prima CHAT_SISTEMA.
 * 0 ok, -1 errore, 1 conversazione piena: il messaggio non e' entrato. */
int chat_turno(chat *h, const char *testo, size_t len, size_t n_max,
               dec_emetti emetti, void *ctx, chat_esito *esito,
               char *err, size_t errcap);

#endif /* WWRR_CHAT_H */
