# M7a: i vettori di Dory aiutano il prefetch di ddbb?

*Progetto del 26-12-2026. Soglie approvate da fra lo stesso giorno, prima di
scrivere codice e di misurare qualunque cosa.*

## In breve

Prima si estraggono i vettori su Kaggle con il codice di riferimento di NVIDIA
e si provano in ddbb. Il ramo di wwrr per le GPU si scrive **solo se i vettori
servono**. Così, se la risposta è no, costa una corsa e non un motore.

**Il limite da sapere subito.** Le note si possono trasformare in vettori su
Kaggle, una volta sola. La domanda no: arriva durante la conversazione, e
Kaggle non è un servizio sempre acceso. Sul PC di fra Dory impiegherebbe, a
stima, circa 14 secondi per una domanda di 20 token con un giro e circa 33 con
quattro. Quindi un esito buono direbbe che i vettori *sanno* trovare la nota,
non ancora che si possono usare a ogni turno.

## Cosa sappiamo già

Stesso compito, 20 domande e 60 note, già misurato in ddbb:

| Chi cerca | Nota giusta al 1° posto | Entro le prime 3 |
|---|---|---|
| Prefetch attuale, per somiglianza delle lettere | 0 su 20 in tutto il pacchetto proposto | |
| Stati interni di Qwen2.5-0.5B, variante migliore per colonna | 2 su 20 | 5 su 20 |
| e5-small, modello piccolo fatto per questo | 0 su 20 | 12 su 20 |
| Associazione imparata dall'uso | 20 su 20 nel pacchetto proposto | |

Gli stati interni di un modello che scrive testo, presi così come sono, cercano
male. La mia previsione è che Dory batta il prefetch attuale ma non e5-small.
La scrivo ora perché si possa smentire.

## Dove gira

- **Kaggle, 2 GPU T4 da 16 GB**. La P100 è stata ritirata il 15 settembre 2026.
  Circa 30 ore a settimana, 12 al massimo per corsa (fonte di terzi).
- **Pesi in fp32 divisi sulle due GPU**: circa 16,5 GB. Evita il BF16, che le T4
  non accelerano. Una nostra corsa in BF16 era già fallita all'avvio.
- **Codice: NeMo AutoModel**, attenzione `sdpa`. Per il Gated DeltaProduct ci
  sono due strade, `fla` (veloce) e `torch` (il riferimento, lento).
  **Da verificare per prima cosa** se funzionano su una T4: la documentazione
  non lo dice.
- **Tetto: 3 ore di GPU.** Se non bastano, ci si ferma e si riferisce.

## I testi

Il corpus di oggi è troppo piccolo: una domanda in più sposta il risultato di
5 punti. Se ne scrive uno nuovo, in italiano, con fatti inventati:

| Famiglia | Domande | A cosa serve |
|---|---|---|
| **P, parafrasi** | 200 | la nota risponde con parole diverse dalla domanda: qui i vettori possono vincere |
| **T, trappola** | 100 | un'altra nota nomina la stessa persona ma non risponde |
| **L, legame** | 40 | la risposta non si ricava dal testo: nessun lettore di contenuto deve riuscirci |

Più 400 note di disturbo. Uno script rifiuta le domande P che hanno parole in
comune con la nota giusta. Metà di P e T serve a **scegliere** la variante,
l'altra metà a **misurarla**, e si guarda una volta sola.

## Cosa si confronta

Tutti propongono **4 note**, quante ne propone oggi il prefetch.

1. Il prefetch attuale di ddbb, rieseguito davvero.
2. **Dory**: lo stato dopo l'ingresso e dopo ognuno dei 4 giri, ultimo token o
   media dei token, con e senza togliere la media delle note. Sono 20 varianti.
   La media si calcola solo sulle note, mai sulle domande.
3. Dory chiamato con **un giro solo**. Va fatto a parte: ogni strato sa quanti
   giri restano, quindi non equivale al primo giro di quattro.
4. e5-small, 384 numeri per vettore contro i 3072 di Dory.
5. Qwen2.5-0.5B, lo stesso della prova precedente.

## Soglie

**Prima: la misura è sana?** Se una salta, il resto non si legge.

| | Soglia |
|---|---|
| **D1** | Gli stati estratti sono quelli veri: ripartendo dallo stato del 4° giro si riottengono i logits del modello, scarto massimo 1e-3 |
| **D2** | Se la domanda è il testo esatto di una nota, quella nota esce prima nel 100% dei casi |
| **D3** | Il corpus è difficile: il prefetch attuale trova al massimo il 30% di P |
| **D4** | Su L nessun lettore supera il 10%. Se succede, la risposta trapela dal testo |

**Poi: i vettori servono?** Sulla metà di misura.

| | Soglia | Se salta |
|---|---|---|
| **D5** | Dory trova almeno **20 punti** in più del prefetch attuale su P, con test di McNemar p < 0,01 | i vettori non servono a ddbb: ci si ferma |
| **D6** | Su P e T insieme, Dory non sta più di **5 punti** sotto e5-small | a ddbb conviene il modello piccolo: niente ramo GPU |
| **D7** | Quattro giri battono un giro solo di almeno **5 punti** su P e T | i giri non aggiungono niente alla ricerca: basta un giro |

**Controprova.** Tre guasti messi apposta devono far diventare rosso il
controllo giusto: giro sbagliato (D1), vettori azzerati (D2), risposta copiata
nella domanda L (D4).

## Cosa succede dopo

| Esito | Passo proposto |
|---|---|
| D5 e D6 verdi | si progetta il ramo di wwrr per le T4, con soglie sue |
| D5 verde, D6 rosso | si valuta e5-small in ddbb, che è un'altra proposta |
| D5 rosso | risultato negativo documentato, come per HNSW |

In ogni caso si pubblica **quanto si sposta lo stato a ogni giro**, la curiosità
da cui è partito tutto. Non ha soglia: è un'osservazione.

## Cosa non misura

- Se il modello poi risponde meglio: qui conta solo trovare la nota.
- Il tempo per domanda sul PC: la stima sopra resta una stima.
- Le conversazioni vere: le domande sono scritte per la prova.

ddbb non cambia: riceve vettori da chi lo chiama e non carica modelli.

## Cosa serve da fra

L'approvazione delle soglie e il permesso di usare la quota Kaggle del suo
account. Le corse partirebbero dal PC, dove Kaggle è già stato usato.

## Fonti

- [GPU di Kaggle nel 2026](https://fastero.com/blog/kaggle-gpu) (terzi) e
  [avviso sul ritiro della P100](https://www.kaggle.com/discussions/product-announcements/735239), letto solo tramite la prima
- NeMo AutoModel: [modello](https://docs.nvidia.com/nemo/automodel/v0.5/nemo-automodel/nemo_automodel/components/models/dory2/model),
  [Gated DeltaProduct](https://docs.nvidia.com/nemo/automodel/v0.5/nemo-automodel/nemo_automodel/components/models/dory2/gdp)
- Prove precedenti in ddbb: `banco/semantico-hnsw-DESIGN.md`,
  `strumenti/bench/verdetti/semantico-hiddenstates.json`
- lo studio di fattibilità di Dory, fatto prima di questo progetto

---

## Aggiunte del 27-12-2026, prima di estrarre i vettori

Nessuna soglia cambia. Si fissa quello che il progetto lasciava aperto.

- **Corpus**: `esperimenti/m7a/corpus.py` costruisce 340 domande e 880 note dai
  tre file accanto, e rifiuta le domande P e T con una parola in comune con la
  nota giusta. sha256 del risultato: `d309bf03fc5dded843a0572bba4017f1221902ae0b5a9f067e729ff5c4101bd1`.
- **D3 è già misurabile**, perché non riguarda i vettori: il prefetch di ddbb
  al commit `5209edc`, rieseguito, trova la nota giusta in 3 domande P su 200,
  2 T su 100 e 0 L su 40. Il corpus è difficile.
- **Cosa ne segue per D5**: il prefetch parte quasi da zero, quindi 20 punti in
  più dicono solo che i vettori portano *qualcosa*. La domanda seria è **D6**,
  il confronto con e5-small.
- **Il prefetch guarda solo le chiavi**, i vettori leggono chiave e valore. È il
  confronto fra ciò che ddbb fa oggi e ciò che farebbe, non fra due metodi a
  parità di informazione.
- **Risposte di L**: note di disturbo abbinate a sorte. Il nesso nel testo non
  c'è per costruzione.
- **Scelta della variante**: su P e T insieme, metà «scelta». A parità di
  somiglianza la nota giusta conta come ultima, mai come prima.
- **D7**: per il giro solo conta lo stato dopo quel giro, non quello
  d'ingresso, che è lo stesso per tutti.
- **D2**: le note si rileggono in lotti diversi, con lo stesso prefisso delle
  note. Serve a scoprire vettori rotti, non a giudicare il lettore.
- **Precisione**: fp32 e Gated DeltaProduct `torch`, il riferimento. `fla` in
  fp32 passerebbe dal BF16, che le T4 non hanno.
- **e5-small** usa la media dei token, come vuole la sua scheda. Qwen usa lo
  strato 12 e l'ultimo, come nella prova precedente.

---

## Risultato del 27-12-2026: negativo

**I vettori di Dory, presi così, non servono al prefetch di ddbb.** La misura è
sana, D1-D4 verdi. Le tre soglie sull'utilità sono rosse. Numeri in
`esperimenti/m7a/estratto.txt`.

| Chi cerca | P | T | P e T insieme |
|---|---|---|---|
| Prefetch di oggi | 3% | 4% | 3,3% |
| Qwen2.5-0.5B | 2% | 0% | 1,3% |
| Dory, un giro | 7% | 4% | 6,0% |
| Dory, quattro giri | 12% | 4% | 9,3% |
| **e5-small** | **33%** | **8%** | **24,7%** |

*Quante volte la nota giusta è fra le 4 proposte, su 100 domande P e 50 T.*

| | Serviva | Misurato |
|---|---|---|
| D5, Dory contro il prefetch | +20 punti, p < 0,01 | **+9 punti, p = 0,035** |
| D6, Dory contro e5-small | non più di 5 punti sotto | **15,3 punti sotto** |
| D7, quattro giri contro uno | +5 punti | **+3,3 punti** |

**La previsione si è avverata**: Dory sopra il prefetch, sotto e5-small. Come
scritto nel progetto, ci si ferma: niente ramo di wwrr per le GPU.

### Come cambia lo stato a ogni giro

| Giro | Quanto si sposta, rispetto alla sua lunghezza | Coseno col giro prima |
|---|---|---|
| 1 | 29,5 volte | 0,17 |
| 2 | 0,14 | 0,99 |
| 3 | 0,37 | 0,92 |
| 4 | 0,86 | 0,52 |

Il primo giro stravolge lo stato, il secondo lo lascia quasi fermo, il terzo e
il quarto lo muovono sempre di più. Lo stato non si assesta. Il perché non è
stato misurato: è un'osservazione, non una spiegazione.

### Limiti

- Vale per lo stato grezzo, letto come ultimo token o come media. Un piccolo
  strato addestrato sopra quei vettori potrebbe andare meglio: non provato.
- Nemmeno e5-small risolve il problema: trova una parafrasi su tre e 4 trappole
  su 50.
- Le controprove di D2 (vettori azzerati) e D4 (risposta copiata nella domanda)
  sono state viste rosse su vettori finti, non su quelli veri. Quella di D1 sui
  pesi veri.
- Costo: 26 minuti di GPU sui 180 concessi.

**Precisazione del 28-12-2026.** Il «prefetch di oggi» misurato qui è il cammino
usato dall'hook di Vibe, `prefetch_predici_da_chiavi`. Il verbo `prefill` di
ddbb, che serve Claude Code, applica anche la decisione relativa [P12] e propone
molto meno. Qui non è stato misurato.
