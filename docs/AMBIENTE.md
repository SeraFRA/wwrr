# AMBIENTE — riferimento pinnato di wwrr

*Data del rilievo: **2026-12-26** (UTC). Ogni misura futura di questo repo
dichiara questi dati; il confronto tok/s (S3) vale solo sullo **stesso
hardware**. Nessun numero qui è scritto a mano: hardware e versioni sono
rilevati con i comandi indicati, gli sha256 calcolati con `sha256sum`.*

## 1. Hardware e sistema (rilevati il 2026-12-26)

| Voce | Valore | Come rilevato |
|---|---|---|
| CPU | 13th Gen Intel(R) Core(TM) i7-13620H | `wmic cpu get name` |
| RAM | 16.857.817.088 byte (15,70 GiB) | `Get-CimInstance Win32_ComputerSystem` |
| OS | Microsoft Windows 11 Home, versione 10.0.26300 (build 26300) | `Get-CimInstance Win32_OperatingSystem` |
| Compilatore C | gcc.exe (Rev5, Built by MSYS2 project) **16.1.0** | `gcc --version` |
| Flag C del progetto | `-Wall -Wextra -Wpedantic -Werror -std=c11` | contratto AGENTS.md |

## 2. Pesi del modello — PINNATI

- **Modello**: `Qwen/Qwen2.5-0.5B` (Hugging Face)
- **Revision pinnata** (sha del commit del repo HF, da `refs/main` della
  cache): **`060db6499f32faf8b98477b0a26969ef7d8b9987`**
- **Provenienza**: riusata la cache `/c/tmp/hf-cache` dello spike 2 di ddbb
  (snapshot già presente e completo), copiata in `weights/` (gitignored).
  Nessun download effettuato in M0.
- **File in `weights/`** (dimensioni e sha256 calcolati con `sha256sum`):

| File | Byte | sha256 |
|---|---|---|
| `model.safetensors` | 988.097.824 | `88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342` |
| `config.json` | 681 | `479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b` |

  In `weights/` ci sono anche i file del tokenizer (`tokenizer.json`,
  `tokenizer_config.json`, `vocab.json`, `merges.txt`,
  `generation_config.json`), copiati dalla stessa snapshot pinnata.

- **Fatti sull'header safetensors** (letti dal file reale, verificati due
  volte: parser JSON proprio + libreria `safetensors`):
  - **290 tensori**, tutti dtype **BF16**;
  - **totale parametri dalle shape: 494.032.768**;
  - controllo di coerenza: 494.032.768 × 2 byte (BF16) = 988.065.536 byte
    di dati = dimensione file − 8 (header length) − 32.280 (header JSON).
    Torna al byte.

- **Dichiarazioni di discrepanza** (onestà, non si tacciono):
  1. `docs/DESIGN.md` sezione (a) dice «fp16 nei pesi»: il file reale di
     Qwen2.5-0.5B su HF è **BF16** (lo dice anche `config.json`:
     `"torch_dtype": "bfloat16"`). Conseguenza per M2: il forward C
     lavorera' su BF16 (2 byte, come S4 assume) e la conversione
     BF16→fp32 va dichiarata nel codice. La soglia S4 (×2 byte) resta
     valida.
  2. Il task M0 indicava «~954 MB» e «494.032.384 parametri»: i numeri
     **veri** misurati sul file sono 988.097.824 byte e **494.032.768**
     parametri (conteggio rifatto dalle shape, non fidandosi del task).

## 3. Riferimento transformers — PINNATO

Riuso del venv `/c/tmp/ddbb-venv` (già funzionante con transformers+torch
CPU); versioni lette con `python -c "import transformers, torch; ..."`:

| Voce | Versione pinnata |
|---|---|
| Python | 3.12.16 |
| transformers | **5.27.1** |
| torch | **2.16.0+cpu** (CUDA non disponibile: solo CPU) |

- Script: `strumenti/riferimento.py` — carica il modello da `weights/`
  in **fp32** su CPU (`dtype=torch.float32`) e produce
  `fixture/riferimento.json`.
- Estratto salvato (dichiarato anche dentro il JSON): per ciascuno degli
  8 prompt, **input_ids**, **top-1** del next token (id+testo) e **top-5
  logits sulla sola posizione del next token** (id, testo, valore). I
  logits completi (151.936 float per posizione) non sono salvati:
  dimensione contenuta. È questo estratto il riferimento di S2 in M2.

## 4. Fixture

- `fixture/prompts.json`: 8 prompt brevi in inglese, ASCII puro, fissati
  (criterio dichiarato nel file: tipi di richiesta vari — domanda
  fattuale, traduzione, aritmetica, codice, senso comune, spiegazione,
  elenco, completamento).
- `fixture/riferimento.json`: estratto del riferimento (7.833 byte),
  generato da `strumenti/riferimento.py` il 2026-12-26.

## 5. Baseline llama.cpp — PINNATA (nessun benchmark ancora: S3 è M3)

- **Release**: tag **`b13721`** su `github.com/ggml-org/llama.cpp`
  (release "latest" al 2026-12-26; la tag `v1.2.0` è solo un marker di
  nightly, gli asset stanno su `b13721`).
- **Asset**: `llama-b13721-bin-win-cpu-x64.zip`, 27.791.359 byte,
  sha256 `70a96c31253011ed1950834ecb530e59a69054539a57d09ac87f83ca1ceea9a4`
  (calcolato con `sha256sum`).
- **Posizione**: `tools/llama.cpp/` (gitignored), estratta con
  `Expand-Archive`; binario `llama-cli.exe`.
- **Verifica di funzionamento** (solo `--version`, nessun benchmark):
  `version: 1.2.0-dev (build 13721, commit 9835ebd03)`,
  `built with Clang 22.1.8 for Windows x86_64`, EXIT=0.
- Per S3 (M3): baseline a **1 thread** (`-t 1`), per parità di perimetro
  con la slice single-thread, come preregistrato in DESIGN.md.

## 6. Limiti dichiarati di M0

- Nessun benchmark eseguito (S3 è M3): la baseline è scaricata, pinnata e
  verificata che parte, non misurata.
- Il venv di riferimento è riusato da `/c/tmp/ddbb-venv` invece di essere
  creato dentro il progetto: versioni pinnate e dichiarate sopra; se il
  venv cambia, questo documento va aggiornato nello stesso commit che
  cambia il riferimento.
