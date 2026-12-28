# Post mortem — wwrr

*Registro dei bug, in italiano, come da metodo (AGENTS.md): ogni bug si
scrive (a) nel punto esatto del codice dove viveva, (b) qui, con la storia
completa; il commit che lo ripara lo dichiara in inglese in una riga, col
suo sha in questo registro. La credibilità si paga in post mortem, non in
promesse.*

---

## 2026-12-26 — M1 — Il generatore di mutanti sostituiva fuori bersaglio: un rosso per il motivo sbagliato

**Dove viveva**: `strumenti/crea_mutanti.py`, creazione del mutante 3
«offset oltre EOF».

**Il bug**. Il mutante 3 doveva traslare gli `data_offsets` di
`model.norm.weight` di +100000 (entrambi gli estremi, stessa lunghezza in
cifre, così l'header resta invariato e la regola R4 — coherence
shape/offset — resta valida: l'unica violazione deve essere R5, offset
oltre la sezione dati). Il codice faceva:

```python
h3 = header.replace(vecchio_begin, nuovo_begin).replace(vecchio_end, nuovo_end)
```

cioè un rimpiazzo **globale** su tutto l'header. Ma gli offset dei tensori
safetensors sono **contigui**: la fine di un tensore è l'inizio del
successivo. La sequenza di cifre `988063744` era sia la fine di
`model.layers.9.self_attn.v_proj.weight` **sia** l'inizio di
`model.norm.weight`. Il replace globale ha modificato anche
`v_proj.weight`, che si è ritrovato con 100000 byte in più dichiarati:
violazione di R4 su un tensore che non c'entrava.

**Come si è visto**. Durante la dimostrazione del rosso, il rifiuto ad
alta voce del loader nominava un tensore **diverso** da quello dichiarato
e una regola **diversa**:

```
RIFIUTO AD ALTA VOCE: .../offset_oltre_eof.safetensors
  -> tensore 'model.layers.9.self_attn.v_proj.weight': shape e offset
     incoerenti (nelements=114688 x 2 byte = 229376, ma data_offsets dice
     329376 byte)
```

invece di `model.norm.weight` con R5. Il loader funzionava (rifiuto, EXIT
!= 0), ma **un rosso per il motivo sbagliato non prova il cammino
dichiarato**: lo strumento di prova era buggato. Lezione doppia: (1) un
messaggio di rifiuto ad alta voce è anche il modo in cui il banco parla —
leggerlo è parte del gate, non un dettaglio; (2) le asserzioni dello
script controllavano il bersaglio (`norm.weight` patchato, R4 valida,
end > data_size) ma non i **danni collaterali**.

**Il fix** (commit `6ed495930492074b858e30d93b5f054b2e3a1c83`, commit M1
che contiene la versione corretta dello strumento — il bug è stato
catturato durante la dimostrazione del rosso, prima che il file finisse in
un commit qualunque):

- rimpiazzo **mirato**: si ritaglia la sola entry di `model.norm.weight`
  (`header[:start] + nuova_entry + header[end:]`) invece di `replace`
  globale;
- asserzione che il diff byte-per-byte tra header originale e mutante è
  **confinato** nell'entry bersaglio;
- asserzione che **ogni altro tensore** è identico prima/dopo (confronto
  dei JSON parsati);
- restanti asserzioni di prima (R4 valida, end > data_size, stessa
  lunghezza dell'header).

**Verifica del fix**: il mutante 3 rigenerato viene rifiutato con il
messaggio dichiarato, che isola R5:

```
RIFIUTO AD ALTA VOCE: .../offset_oltre_eof.safetensors
  -> tensore 'model.norm.weight': data_offsets oltre la sezione dati
     (end=988165536 > data_size=988065536): file troncato o offset corrotto
```

EXIT=1. Gate S1 completo verde: file reale verde, 3 mutanti tutti rossi
per il motivo dichiarato.

---

## 2026-12-26 — M1 — Trappole catturate a tavolino (in revisione, prima della prima compilazione)

Non sono bug visti da un gate: sono trappole prese nella rilettura del
codice appena scritto, registrate qui perché il metodo le conta («otto
trappole catturate a tavolino valgono più di otto run di debug»).

1. **`arr_push`/`obj_push` senza campo capacità** (prima stesura di
   `src/safetensors.c`): la crescita riallocava l'array a **ogni** push
   (O(n²) copie e spreco d'arena). Riscritto con `cap_items`/`cap_pairs` e
   crescita solo quando pieno, raddoppiando.
2. **`parse_number` troppo permissivo**: `strtod` accetta «-.5», che JSON
   non ammette. Aggiunta la grammatica stretta con `scan_digits` (cifre
   obbligatorie prima del '.', dopo il '.' e nell'esponente).
3. **Identificatore `mode-singola`** con il trattino al posto dell'underscore
   in `prove/prova_loader.c`: errore di compilazione certo, preso in
   rilettura prima di compilare.

## Limiti dichiarati di M1 (non scoperti in produzione)

- **Nessuna passata ASan/UBSan**: il gcc MSYS2 pinnato (16.1.0) non ha
  libasan/libubsan (`cannot find -lasan`): la correttezza della memoria del
  loader non è verificata da un sanitizer. Dichiarato qui e nel rapporto.
- **`_fseeki64`/`_ftelli64`** (estensioni MS CRT di `<stdio.h>`, nessuna
  libreria esterna) su Windows, perché `long` è a 32 bit e i file dei
  modelli superano i 2 GB: scelta dichiarata in testa a `safetensors.h`.
- **Parser JSON**: chiavi duplicate non rilevate (vince la prima),
  `\uXXXX` solo per codice < 0x80, profondità max 32, header max 100 MiB:
  tutti i limiti in testa a `src/safetensors.c`.

---

## 2026-12-26 — M2 — Heap overflow nel workspace del forward: un conto di buffer sbagliato

**Dove viveva**: `src/forward.c`, `fw_forward`, formula di `nfloats`
(dimensione del workspace delle attivazioni).

**Il bug**. Il workspace e' un solo `malloc` tagliato in buffer con una
macro `CARVE`. La formula allocava `seq*(2*H + 2*QD + 2*KVD + 2*I + 2*D + 2) + H`
ma i buffer di dimensione `seq*H` sono **tre** (x, xnorm, proj), non due:
mancava all'appello un intero buffer `seq*H` (per seq=7: 6.272 float =
~25 KB). Il `carve` scriveva oltre la fine del blocco heap durante il
primo forward.

**Come si e' visto**. Nel build `-O2` il processo moriva con SIGSEGV senza
output (buffering pieno perso nel crash); nel build `-O0 -g` sotto gdb il
heap validator di Windows (`RtlValidateHeap`) segnalava
«Heap block ... modified ... past requested size of 5e838» — e 0x5e838 =
387.128 byte e' ESATTAMENTE la dimensione del workspace calcolata con la
formula sbagliata: il numero nel messaggio di errore era la prova del
conto errato. Backtrace: corruzione emersa al `free(ws)` di `fw_forward`.

**Il fix** (commit `00513bc`, lo stesso che introduce il file: il bug e'
stato catturato durante lo shakedown, prima del commit):

- formula corretta in `seq*(3*H + 2*QD + 2*KVD + 2*I + 2*D + 2) + H`, con
  il conto dei buffer scritto in commento;
- **invariante runtime**: dopo il `carve`, `if (off != nfloats)` rifiuta
  ad alta voce («bug di progetto») invece di scrivere oltre — un conteggio
  sbagliato non puo' piu' diventare un overflow silenzioso;
- controllo anti-overflow grossolano sulla moltiplicazione.

**Lezione**: un workspace «a mano» con macro di carve e' un derivato senza
gate finche' nessun controllo verifica che la somma delle parti uguagli il
totale. L'invariante `off == nfloats` e' il gate di quel derivato.

## 2026-12-26 — M2 — Stack overflow in `main` del banco: EXIT 127 senza nessun output

**Dove viveva**: `prove/prova_forward.c`, `main`, dichiarazione
`rif_prompt prompts[RIF_MAX_PROMPTS]` (64 prompt × `int64_t ids[4096]`
ciascuno ≈ **2,2 MB** di frame dello stack).

**Il bug**. Lo stack di default di Windows ha reserve ~1 MB: il frame di
`main` superava la reserve e il processo moriva **prima di eseguire
main** — nessun output, nemmeno il messaggio d'uso. Bash riportava EXIT
127 (che qui NON era «command not found»: era il mapping di uno stato di
crash di Windows), fuorviando la diagnosi verso una DLL mancante.

**Come si e' visto**. `ldd` mostrava solo DLL di sistema, un programma
minimo con `clock()` girava, il loader M1 girava: la differenza era la
size del frame. Conferma empirica: spostato l'array in storage statico,
il processo partiva all'istante.

**Il fix** (commit `00513bc`): `static rif_prompt prompts[RIF_MAX_PROMPTS]`
(BSS, ~2 MB) con commento che dichiara il perche'; i buffer grandi
(logits, workspace del forward) erano gia' su heap.

**Lezione**: su Windows «EXIT 127 senza output» non significa necessariamente
DLL mancante; e un array locale grande in `main` e' una bomba a orologeria
che esplode prima del primo `printf` — quindi senza traccia.

## 2026-12-26 — M2 — Use-after-free dell'arena JSON nel banco S2

**Dove viveva**: `prove/prova_forward.c`, `parse_riferimento`.

**Il bug**. La funzione parsava `fixture/riferimento.json` in un'arena
locale e la liberava prima di ritornare (`jm_arena_free` nel ramo
`fine:`), ma i puntatori `testo`/`top1_testo`/`top5_testo` dei prompt
ritornati puntavano **dentro** l'arena. Risultato: la tabella del gate
stampava spazzatura al posto dei testi dei prompt (caratteri a caso) —
un use-after-free visibile solo nell'output, non un crash.

**Il fix** (commit `00513bc`): l'arena e' del **chiamante**
(`jm_arena ar_rif` in `main`), `parse_riferimento` la riceve come
parametro e NON la libera; `main` la libera a OGNI uscita dopo il
parsing. Il commento in testa alla funzione dichiara il contratto di
vita delle stringhe.

**Lezione**: chi restituisce puntatori dentro un'arena deve dichiarare
chi possiede l'arena e quando muore; «libera tutto prima di ritornare» e'
corretto solo se niente di cio' che ritorni vive nell'arena.

## 2026-12-26 — M2 — Due bug nello strumento di sonda (catturati al primo run)

**Dove viveva**: `strumenti/sonda_m2.py` (strumento di misura/debug
dichiarato, non parte del gate).

1. **Shadowing di `out`**: la variabile `out` (Path della directory di
   output) veniva riassegnata con `out = model(ids0)` (l'output del
   modello) → `TypeError: unsupported operand ... CausalLMOutputWithPast
   and 'str'` al primo dump. Fix: rinominata in `model_out`.
2. **Tensore fuori `no_grad`**: `norm_last` calcolato fuori dal blocco
   `torch.no_grad()` → `RuntimeError: Can't call numpy() on Tensor that
   requires grad` al dump. Fix: `t.detach()` within `dump()`.

Entrambi catturati da eccezioni Python **al primo run**, prima che
producessero un solo numero: nessun dato sbagliato e' mai stato guardato.
Fix nel commit `00513bc`. Registrati lo stesso: la credibilità si paga in
post mortem, anche per gli strumenti.

## 2026-12-26 — M2 — Trappole catturate a tavolino (in revisione, prima della compilazione)

Come in M1, non sono bug visti da un gate: sono trappole prese nella
rilettura del codice appena scritto.

1. **Identificatore `j-id`** con il trattino in `prova_forward.c`
   (errore di compilazione certo), preso in rilettura.
2. **Sign-compare** `fallimenti > 0u` con `fallimenti` int: preso da
   `-Werror` alla prima compilazione del banco.
3. **Invasioni di alfabeto nei commenti** — esattamente il motivo per cui
   il gate caratteri e' una WHITELIST: in `forward.c` era sfuggito
   «attese» scritto in **Devanagari**, in `forward.h` «kepala"
   (indonesiano) al posto di «head», in `json_min.c` un carattere
   **cinese** in un messaggio d'errore. Intercettati dal gate caratteri
   perl e dalla rilettura prima di ogni commit; corretti. Il gate e'
   passato PULITO su tutti i file prima di ogni commit di M2.

---

## 2026-12-26 — M3 — Invasione di alfabeto in un commento di `src/decode.h` (catturata in revisione)

**Dove viveva**: `src/decode.h`, commento del prototipo `dec_greedy`.

**Il bug**. Nella prima stesura il commento conteneva due caratteri
**cinesi** al posto di «riceve» e un frammento di ragionamento rimasto
nel testo («se non NULL... no: tm DEVE essere valido»). Esattamente la
trappola per cui il gate caratteri e' una WHITELIST: alfabeto che non
c'entra nell'italiano del codice che altri leggono.

**Come si e' visto**: nella rilettura del file appena scritto, **prima
di compilare** (le trappole catturate a tavolino si contano, come in
M1/M2); il gate caratteri perl l'avrebbe intercettata a ogni commit.

**Il fix** (commit `ebbb2f5`, lo stesso che introduce il file: catturata
prima del commit): commento riscritto in italiano pulito. Nessun numero
prodotto col testo sbagliato.

## 2026-12-26 — M3 — Il runner stampava «EXIT=0» per mutanti rossi: `$?` catturato dopo il `fi`

**Dove viveva**: `prove/gate_m3.sh`, loop dei mutanti (passo 4/6).

**Il bug**. Il codice catturava il codice di uscita del mutante DOPO il
blocco `if ... fi`:

```bash
if "$d/prova_decode.exe" ... ; then
    echo "VERDE -> GATE ROSSO"; fail=1; continue
fi
rc=$?     # qui $? vale 0: e' lo stato del `if` stesso, non del mutante
```

In bash un `if` con condizione falsa e senza `else` ritorna 0: il log
del primo run stampava «MUTANTE rope_pos_sbagliata: EXIT=0 (rosso
atteso)» mentre l'output del mutante, nello stesso log, diceva «ESITO
M3: ROSSO ... EXIT 1». Un **numero falso nel log del gate** — esattamente
cio' che il metodo vieta («numeri solo da esecuzioni vere»).

**Come si e' visto**: leggendo l'output del run (lezione M1: l'output
del banco e' parte del gate, non un dettaglio) — la riga del runner
contraddiceva la riga del banco sottostante.

**Impatto**: il verdetto del gate NON era sbagliato (il ramo «mutante
verde» settava `fail=1` comunque, e le firme si verificavano sul testo
dell'output), ma il codice di uscita stampato mentiva.

**Il fix** (commit `0d570ba`): cattura dentro il ramo `else`, dove `$?`
e' ancora lo stato del comando in condizione — lo stesso idioma gia'
usato da `prove/gate_s2.sh`. Verificato nel run canonico successivo:
«MUTANTE ... EXIT=1 (rosso atteso)».

**Lezione**: in bash `$?` va letto nel ramo giusto; e un log che si
contraddice da solo e' un bug da prendere sul serio quanto un gate
rosso.

## 2026-12-26 — M3 — Le ancore del generatore di mutanti M2 sono diventate ambigue con l'aggiunta M3

**Dove viveva**: `strumenti/crea_mutanti_m2.py`, ancora del mutante
`residual_mancante`.

**Il bug**. L'ancora (le due righe `matmul_bf16_seq(L->o_w, ...)` +
`add_inplace(x, proj, seq * H)`) occorrenza una volta in M2; in M3
`fw_forward_cached` ripete **volontariamente** quelle righe (stessa
numerica del prefill, verificata bit-identica dal gate [M3.2]). Il
generatore M2 asserisce occorrenza unica su tutto il file: con due
occorrenze refusava la creazione e `prove/gate_s2.sh` andava ROSSO
(«CREAZIONE MUTANTI FALLITA») — un gate rosso per un motivo di
**strumento**, non di numerica.

**Come si e' visto**: dal passo delle regressioni del run canonico di
`prove/gate_m3.sh` («gate S2: ROSSO»). Aprendo il log S2: il banco M2
sul codice vero era **verde** (8/8 top-1, delta max 3.8147e-05 —
identico al valore di M2: prova che la refactor
`rope_tabelle`→`rope_tabelle_da` e' numericamente identica); il rosso
veniva solo dal generatore di mutanti.

**Il fix** (commit `0d570ba`): le ancore si applicano alla sola regione
M2 di `src/forward.c` (prima del banner della sezione M3; marker
dichiarato nello strumento, refusal ad alta voce se il marker manca).
Verificato nel run canonico successivo: gate S2 VERDE con i tre mutanti
M2 di nuovo rossi per i motivi dichiarati.

**Lezione**: un'ancora di patch e' un derivato del sorgente — quando il
sorgente cresce, le ancore vanno circoscritte per regione/funzione, non
lasciate globali «perche' prima erano uniche».

## 2026-12-26 — M3 — Limiti dichiarati di M3 (non bug, ma stato onesto del capitolo)

- **S3 non misurato**: non esiste un GGUF ufficiale del modello base
  Qwen2.5-0.5B (verificato via API HF); come prescrive il task, il
  limite e' dichiarato in `docs/AMBIENTE.md` sez. 5-bis con la procedura
  di completamento proposta e verificata come fattibilita' (non usata
  per misure). Nessun numero S3 inventato; `prove/gate_m3.sh` esce
  INCOMPLETO (EXIT 2) finche' S3 non viene misurato.
- Il riferimento di generazione usa l'API `past_key_values` deprecata
  della transformers pinnata 5.27.1 (FutureWarning, rimozione annunciata
  in 5.40): ancora pienamente funzionante nella versione pinnata,
  dichiarato in `docs/M3.md`.

## 2026-12-26 — M3 — Procedura S3 sbagliata su due fronti, presa dalla validazione pre-misura dichiarata

**Dove viveva**: `strumenti/misura_s3.py` (prima stesura, commit
`7cc4abd`) e l'invocazione della baseline in `prove/gate_m3.sh`.

**Il bug (doppio)**. La validazione pre-misura — dichiarata «parser non
validato» in `docs/M3.md` e richiesta esplicitamente dall'umano prima di
misurare — ha mostrato che la procedura S3 sarebbe stata sbagliata su due
fronti:

1. **Formato di output inesistente**. Il parser aspettava le righe
   «prompt eval time = X ms / Y tokens (Z tokens per second)» di
   llama-cli: la build b13721 in mode default stampa solo la riga
   compatta «[ Prompt: X t/s | Generation: Y t/s ]». Le righe dettagliate
   (ms, token, t/s per fase) escono da `llama-completion` con `--perf`
   (righe `common_perf_print`). Senza la validazione il primo run sarebbe
   uscito EXIT 2 «nessun numero inventato» — oppure, peor e, con un
   parser piu' permissivo scritto alla cieca, numeri pescati male.
2. **Perimetro sbagliato (il piu' grave)**: sia llama-cli sia
   llama-completion, trovando un chat template nel GGUF, abilitano di
   default il **conversation mode** e avvolgono il prompt nel template
   («List two primary colors.», 5 token, ne diventa 13 con
   `<|im_start|>user\n...`; il log lo dice esplicitamente: «chat template
   is available, enabling conversation mode»). La baseline avrebbe
   misurato un prompt diverso dai nostri input_ids: confronto non
   valido. `llama-cli` non accetta `-no-cnv`; `llama-completion` si'.

**Come si e' visto**: smoke run dichiarate (non misure S3) sulla build
reale b13721 con il GGUF auto-convertito: conteggio token di prompt
(13 invece di 5), riga di log del conversation mode, formato delle righe
di timing. Il controllo automatico di parita' (token di prompt di
llama.cpp vs nostri n_ids) e' ora nello strumento: ogni divergenza va
nell'estratto ad alta voce.

**Il fix** (commit `81a83df`, prima della misura canonica): parser
riscritto sulle righe reali `common_perf_print` (verificato su output
vero, incluse le spaziature di allineamento «runs   (« che la prima
regex non catturava); baseline spostata su `llama-completion -no-cnv
--perf --no-warmup` (stessa release b13721, stesso backend, `-t 1`;
prompt grezzo = nostri token, verificato live); `--no-warmup` per
parita' con il nostro run cold dichiarato; runner riordinato con S3
subito dopo il banco per la sessione unica ravvicinata.

**Lezione**: una procedura di misura non validata sulla build reale e'
una procedura sbagliata finche' non e' provata contraria — dichiararla
«non validata» e validarla PRIMA di misurare e' esattamente il metodo che
dovrebbe evitare di pubblicare numeri belli ma senza senso.

**Bug minore nello stesso strumento** (commit `58039e0`): `RAW_DIR`
scritto come path POSIX («/c/tmp/...») fa scrivere a Python Windows in
`C:\c\tmp\...` (path radicato sul drive corrente); solo dump grezzi,
nessun numero toccato. Fix: path Windows esplicito.

## 2026-12-26 — M4 — `clock()` su Windows non misura il tempo di CPU

**Dove viveva**: `src/decode.h`, `docs/M3.md` sez. 2 e 4, e i commenti dei
banchi.

**Il bug**. I tempi di M2 e M3 sono dichiarati «secondi CPU». Lo dice lo
standard C, ma la libreria di Microsoft no: la sua documentazione scrive che
`clock()` restituisce il tempo reale passato dall'avvio del processo e che
in questo non segue l'ISO C. Le misure sono state fatte su Windows.

**Impatto**. I numeri restano veri, ma sono tempi reali: un altro programma
che occupa il processore li peggiora. Puo' spiegare una parte
dell'escursione di ~1,6 volte vista in M3; quanta, non e' stato misurato.

**Come si e' visto**: rileggendo il codice prima di M4 e controllando la
documentazione di Microsoft. Nessun gate l'avrebbe preso.

**Il fix**: etichette corrette in `src/decode.h` e in `docs/M3.md`. In M4 le
misure si alternano nella stessa sessione, tre giri, e se i giri differiscono
di oltre 1,25 volte il risultato e' «non conclusivo».

## 2026-12-26 — M6 — una prova tarata su un vocabolario finto

**Dove viveva**: `strumenti/prova_chat_programma.py`, controllo della
conversazione piena.

**Il bug**. La prova dava 60 posti alla conversazione e si aspettava che il
terzo «Ciao» non entrasse. Il numero era stato scelto sul modello finto usato
nel cloud, dove «Ciao» si spezza in piu' token. Col vocabolario vero tre turni
occupano 58 posti: il terzo entra, e il programma fa bene a non avvisare.

**Impatto**. Il gate M6 e' uscito rosso sul PC con la chat corretta. Nessuna
soglia di `docs/M6.md` e' cambiata.

**Come si e' visto**: alla prima corsa coi pesi veri. Rifatto a mano, il
messaggio compare a 57 posti e non a 58.

**Il fix**: la prova controlla il bordo esatto da entrambi i lati, 58 senza
avviso e 57 con un avviso solo. Prima bastava che la parola «piena» comparisse
da qualche parte.

## 2026-12-27 — M7a — un collaudo che non poteva mordere, e uno cieco

**Dove viveva**: `esperimenti/m7a/estrai.py`, collaudo su CPU con un modello
minuscolo.

**Il primo bug**. Il guasto messo apposta per D1 scambiava lo stato del giro 3
con quello del giro 4, e il risultato non cambiava. NVIDIA azzera all'inizio
le teste che regolano i giri: in un modello appena creato i giri dopo il
primo non muovono niente, quindi i due stati erano identici. Ora il collaudo
le accende con valori a caso.

**Il secondo bug**. Il modello intero, 15,3 GiB in fp32, passava tutto dalla
prima GPU da 15 GiB prima di essere diviso in due. Il collaudo non poteva
vederlo, perche' su CPU i due dispositivi sono lo stesso.

**Come si e' visto**: il primo perche' il gate pretende di vedere il rosso, il
secondo rileggendo il codice prima di spendere quota GPU.

**Lezione**: un collaudo in piccolo dice solo quello che il piccolo contiene.
Conviene scrivere accanto che cosa non puo' vedere.

## 2026-12-27 — M7b — una controprova pensata per un solo tipo di lettore

**Dove viveva**: `esperimenti/m7b/misura.py`, controprova di S5.

**Il bug**. S5 controlla che la risposta non trapeli dal testo. La controprova
la copia nella domanda e pretende di vederla trovata, anche da Dory tradotto.
Quel lettore pero' legge solo l'ultimo token e, a quanto pare, tiene il senso
della richiesta e non le parole: la risposta copiata la trova nel 5% dei casi.

**Impatto**. Misura non valida, con 1,67 ore di GPU gia' spese. I numeri di
T1-T4 restano osservazioni. Nessuna soglia e' stata cambiata dopo.

**Come si e' visto**: `misura.py` e' uscito con 1. Il collaudo su vettori finti
non poteva vederlo: li' ogni lettore era la nota giusta piu' del rumore, quindi
la copia la trovavano tutti.

**Lezione**: una controprova va provata su un lettore vero prima di dipenderne.
Qui bastavano le 40 domande «copia», lette in coda al collaudo, senza guardare
la raccolta di misura.

## 2026-12-28 — M7c — il controllo pretendeva proprio cio' che M7b aveva messo in dubbio

**Dove viveva**: `docs/M7C.md`, soglia C2.

**Il bug**. C2 doveva sostituire la controprova difettosa di M7b con domande
facili. Le domande pero' erano facili solo per chi tiene nomi e oggetti: fra 400
note quasi uguali cambiano soltanto quelli. M7b faceva gia' sospettare che Dory
tradotto li perdesse. Il controllo ha misurato quel limite, non la salute della
misura.

**Impatto**. Nessun risultato sulle parafrasi e circa 8 minuti di GPU. Le 400
domande nuove non sono state aperte. Le soglie non sono cambiate.

**Come si e' visto**: `giudica.py` e' uscito con 1. Ha funzionato l'ordine:
prima i controlli, poi le domande.

**Lezione**: quella di M7b era gia' scritta, e non e' stata seguita. Provare il
controllo su un lettore vero, con dati gia' consumati, prima di metterlo fra le
soglie. Qui gli stati veri si potevano leggere in una corsa di pochi minuti.

## 2026-12-28 — M8 — una soglia fissata senza calcolare il caso

**Dove viveva**: `docs/M8.md`, controllo C3.

**Il bug**. C3 pretendeva che mescolando le note le risposte giuste scendessero
almeno a metà. In 11 casi su 65 le note vive erano al massimo 4: proporne 4
indovina sempre, anche mescolando. A sorte si arriva al 41,1%, quindi per passare
Qwen + e5 doveva superare l'82%.

**Impatto**. Nessun verdetto su V1-V4 e un'ora di calcolo sul PC. Le soglie non
sono cambiate.

**Come si e' visto**: `misura_vere.py` e' uscito con 1. La prova su dati finti
non poteva vederlo: li' nessun caso aveva meno di 9 note.

**Lezione**: e' il terzo controllo di fila sbagliato nel progetto e non nel
codice, dopo M7b e M7c. Il livello del caso si calcola dai soli conteggi, prima
di fissare una soglia: qui si sapeva gia' che le note vive partivano da zero. E i
confronti piu' semplici, come le note piu' recenti, vanno messi per primi.
