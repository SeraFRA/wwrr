# DESIGN — wwrr: motore di inferenza C11 per SLM su CPU

*Design doc della vertical slice. Stato: **scheletro, nessun codice
ancora**. Le soglie in sezione (b) sono **preregistrate e APPROVATE dall'umano**
(26-12-2026): approvate dall'umano prima del primo commit di codice e da quel
momento sono un impegno — non si ritoccano dopo aver visto i numeri.
Nessun numero qui è inventato: i numeri di ddbb citati in sezione (d)
sono misure vere del suo spike 2, riportate con le riserve dichiarate.*

## (a) Metafora e meccanica della vertical slice

**Metafora.** «Follow the white rabbit»: possedere la pipeline invece di
affittarla. Il Bianconiglio è sempre in ritardo: la missione è la
**latenza** — spremere SLM su computer scarsi. La meccanica è il più
piccolo sistema completo che fa inference: un loader, un forward pass,
un decodatore greedy, in C11 puro.

**Perimetro della slice** (una riga per dimensione):

- **UN modello**: Qwen2.5-0.5B, in formato safetensors. Gli iperparametri
  si leggono dal `config.json` del modello: nessun numero di architettura
  scritto a mano nel codice.
- **UNA precision**: i pesi reali di Qwen2.5-0.5B sono **BF16**
  (290/290 tensori, verificato il 26-12-2026: la prima stesura di
  questo doc diceva fp16 e la discrepanza e' dichiarata qui). Il
  forward converte BF16→fp32 e accumula in fp32. La soglia S2=0,1
  RESTA quella approvata: se in M2 viene superata si pubblica la
  divergenza e si decide con un commit PRIMA di qualsiasi ritocco.
  La quantizzazione viene DOPO: e' un capitolo separato, con le
  sue soglie preregistrate.
- **CPU**, single-thread nella slice: il multithreading è un capitolo
  separato. Prima si misura onestamente il singolo thread.
- **Decoding greedy** (argmax): null'altro nel perimetro della slice.
- **Loader safetensors minimo**: header JSON, tensori, nient'altro.
- **Forward pass completo** di un prompt breve: embedding → strati
  transformer → lm head → logits. Il contesto didattico non scusa
  finestre tagliate.

## (b) Soglie preregistrate — APPROVATE il 26-12-2026

Regola madre (dal metodo, intatta): **stampare non è bloccare** — ogni
soglia è un gate che esce con **EXIT != 0** quando non è rispettata; e
**un numero scritto a mano è un derivato senza gate** — ogni numero
pubblicato vive in un estratto committato che un gate ricalcola.

| # | Soglia (approvata) | Gate |
|---|---|---|
| S1 | **Loader**: numero di tensori caricati == numero di tensori dichiarati nell'header safetensors, shape corrispondenti; file troncato o corrotto rifiutato ad alta voce, non accettato in silenzio | EXIT != 0 |
| S2 | **Correttezza del forward** contro riferimento **transformers** (stesso modello, versione pinnata in M0): top-1 del prossimo token **identico su tutti i prompt della fixture** (8 prompt brevi, fissati e committati in M0); tolleranza numerica dichiarata — scostamento massimo assoluto sui logits ≤ 0,1 (approvato) (nostri fp16 contro riferimento fp32; il valore definitivo si fissa col riferimento pinnato, PRIMA del codice) | EXIT != 0 |
| S3 | **Velocità**: tok/s della slice (prompt breve + N token greedy, con N fissato nella fixture) contro **llama.cpp sulla STESSA macchina**, baseline dichiarata (llama.cpp a 1 thread, `-t 1`, per parità di perimetro con la slice single-thread). Soglia approvata: **≥ 20% (1/5) dei tok/s della baseline**. **Publication obbligatoria anche in caso di sconfitta**: il rapporto si pubblica col suo estratto committato, verde o rosso che sia | EXIT != 0 + estratto committato ricalcolato da un gate |
| S4 | **Memoria**: picco RSS durante il forward ≤ 1,5× il peso dei parametri in fp16 (0,5B parametri × 2 byte ≈ 1 GB: aritmetica sul nome del modello, non una misura) | EXIT != 0 |

Note di onestà:

- **S3 è fissata prima di avere un solo tok/s di wwrr**: è
  preregistrazione, non pronostico. Se la slice perde, si pubblica la
  sconfitta e si decide col numero in mano. Il 20% è stato approvato dall'umano il 26-12-2026:
  non si cambia dopo la misura.
- Ogni misura **dichiara** modello di CPU, sistema operativo, compilatore,
  flag e versione del riferimento. Il confronto tok/s vale solo sullo
  **STESSO hardware**.
- La tolleranza di S2 si fissa sui numeri del **riferimento pinnato**,
  non sui nostri: se fp16 e fp32 divergono di più, si dichiara la
  divergenza e si sceglie la soglia prima del codice, non dopo.

## (c) Obitorio — cosa NON faremo

1. **Non competere sul tok/s grezzo con ggml/llama.cpp.** Ci si misura
   contro di loro (S3), con publication obbligatoria anche in sconfitta;
   non si insegue la corona a costo di perdere la leggibilità del C11.
2. **Non supportare ogni modello.** Pochi modelli, uno alla volta: ogni
   nuovo modello si guadagna con un gate, non con una promessa. La slice
   ne usa uno.
3. **No GPU.** Il perimetro di questo progetto è la CPU. Se un giorno
   servirà altro, sarà un progetto fratello con le sue soglie.
4. **Niente esotico prima dello standard.** No Dory con le sue op
   esotiche (loop ricorrenti, manopola di profondità) prima che il
   transformer standard funzioni e sia misurato; e nel perimetro della
   slice nessuna generazione di testo oltre il **greedy**.

## (d) Perché possedere la pipeline

Il finding dello **spike 2 di ddbb** (26-12, ramo
`sperimentale-semantico-hnsw`; preregistro `f135424`, spike `619991d`,
post-mortem `9673056`): l'idea di usare gli hidden states dell'SLM come
retrieval semantico è stata **falsificata così com'era formulata**.
Numeri veri, sulla stessa fixture [P13] (Qwen2.5-0.5B, CPU, 160 forward,
0,138 s/forward): pooling last-token **r@1 1/20, r@3 2/20**; il pooling
migliore (echo2-mean) **r@1 2/20, r@3 4/20** — contro lo spike 1 con
e5-small (r@1 0/20, r@3 12/20) e contro l'associato [P13] **20/20**.

Il **modo di fallire** è ciò che conta per wwrr: non «entità non
nominata», ma **anisotropia a cono stretto** — pochi **hub di rumore**
dominano il ranking (coseni last-token compressi in [0,645; 0,870],
media 0,776; top-1 su soli 3 hub su 10 domande; diagnostica **post-hoc**,
dichiarata tale). Riserve dello spike, dichiarate: un solo LM, un solo
formato di prompt, nessuna generation nel loop; **prompt istruito e
pooling addestrato NON misurati**.

La conseguenza è l'argomento di wwrr: correggere l'anisotropia (pooling
addestrato, prompt istruiti) è possibile **solo dentro il motore** —
cioè possedendo la pipeline: loader, forward, hidden states nativi. E
gli hidden states nativi sono il **canale** per il prefill semantico di
ddbb: ddbb resta engine-agnostic e riceve i vettori da chi chiama (come
il lessico [P13]: chi chiama dichiara), wwrr li espone. Integrazione per
contratto, non per codice condiviso.

## (e) Milestones M0–M3, con criteri di uscita misurabili

- **M0 — Contratto e banco.** Uscita: soglie S1–S4 **approvate**
  dall'umano (un commit lo dichiara); ambiente di riferimento **pinnato**
  (versione transformers, build di llama.cpp, hardware dichiarato);
  fixture di prompt fissata e committata; gate caratteri PULITO.
- **M1 — Loader safetensors minimo.** Uscita: gate **S1 verde** (tutti i
  tensori caricati, shape corrette, rifiuto ad alta voce dei file
  corrotti); compila pulito con `-Wall -Wextra -Wpedantic -Werror`.
- **M2 — Forward pass completo.** Uscita: gate **S2 verde** — top-1
  identico al riferimento transformers su tutta la fixture e tolleranza
  numerica rispettata; un prompt breve attraversa embedding → strati →
  lm head senza finestre tagliate.
- **M3 — Greedy + misura.** Uscita: gate **S3 misurato e pubblicato**
  (tok/s contro llama.cpp sullo stesso hardware, estratto committato,
  **anche in sconfitta**); S4 misurata; ogni bug trovato sta in
  `didattica/post-mortem.md` con lo sha del fix.

*Dopo M3 si decide coi numeri in mano: quantizzazione, multithreading,
secondo modello — ognuno il suo capitolo, con soglie preregistrate.
Nulla di tutto questo è promesso oggi.*
