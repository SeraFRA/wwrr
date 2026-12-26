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
