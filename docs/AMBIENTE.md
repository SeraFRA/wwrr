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

## 2-bis. Pesi Instruct, per la chat (M6)

- **Modello**: `Qwen/Qwen2.5-0.5B-Instruct`, licenza Apache-2.0.
- **Revision pinnata**: `7ae557604adf67be50417f59c2c2f167def9a775`
- Scaricati il 26-12-2026 in `weights/instruct/` (gitignored). Gli sha256
  sono gli stessi sul PC e nella CI, scaricati separatamente.

| File | Byte | sha256 |
|---|---|---|
| `model.safetensors` | 988.097.824 | `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe` |
| `config.json` | 659 | `18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45` |
| `generation_config.json` | 242 | `e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6` |
| `tokenizer_config.json` | 7.305 | `5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583` |
| `tokenizer.json` | 7.031.645 | `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539` |
| `vocab.json` | 2.776.833 | `ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910` |
| `merges.txt` | 1.671.839 | `599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3` |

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

## 5-bis. GGUF per la baseline S3 (M3) — limite dichiarato e procedura proposta

*Rilievo del 2026-12-26.*

- **Limite (dichiarato, come prescrive il task M3 per questo caso)**: non
  esiste su HF un GGUF **ufficiale** del modello base `Qwen/Qwen2.5-0.5B`.
  Verificato via API HF il 2026-12-26: nell'org `Qwen` esiste solo
  `Qwen/Qwen2.5-0.5B-Instruct-GGUF`, che e' il modello **instruct**
  (pesi diversi dal nostro base pinnato: la sua variante fp16
  `qwen2.5-0.5b-instruct-fp16.gguf` non e' il nostro modello). I GGUF del
  base model presenti su HF sono di terze parti (QuantFactory,
  mradermacher, ...), non ufficiali: non usati.
- **Conseguenza (superata il 2026-12-26)**: il limite e' stato dichiarato
  in M3 e poi **l'umano ha autorizzato l'opzione (a)** — la misura S3 e'
  stata eseguita con il GGUF auto-convertito qui sotto (vedi nota di
  sessione in fondo a questa sezione). Esito in `docs/M3.md` sez. 4.4.
- **Procedura proposta per completare S3** (eseguita come verifica di
  fattibilita', **non usata per alcuna misura**, in attesa del via
  dell'umano): convertire i NOSTRI pesi pinnati in GGUF **fp16** con il
  converter ufficiale di llama.cpp tag **`b13721`** — la stessa release
  del binary baseline (commit `9835ebd`, verificato con `git log` sul
  clone `/c/tmp/llama-cpp-b13721`). Perche' fp16: parita' di precision
  con il nostro BF16→fp32, nessuna quantizzazione (niente Q4, come
  prescrive il task); la conversione BF16→fp16 risulta **esatta** su
  tutti i pesi (verifica sotto).
  - Comando (da `/c/tmp/llama-cpp-b13721`):
    `PYTHONPATH="/c/tmp/llama-cpp-b13721/gguf-py:/c/tmp/wwrr-py-libs" /c/tmp/ddbb-venv/Scripts/python.exe convert_hf_to_gguf.py <repo>/weights --outfile <repo>/weights/qwen2.5-0.5b-fp16.gguf --outtype f16`
  - Nota di procedura: `sentencepiece` e' installato in
    `/c/tmp/wwrr-py-libs` (**mai** nel venv pinnato) solo perche' il
    converter prova prima il cammino sentencepiece e, non trovando
    `tokenizer.model` nel nostro snapshot, solleva `FileNotFoundError`
    e ripiega su `_set_vocab_gpt2` (vocab.json + merges.txt, il formato
    del nostro snapshot).
  - Esito della verifica di fattibilita': file
    `weights/qwen2.5-0.5b-fp16.gguf` (gitignored), **994.156.288 byte**,
    sha256
    `142b78f2836fa57fff979aa2d0729c88c66ea73a0a193a5d3242a3fb49117141`,
    290 tensori. Il converter esporta i pesi in F16 e **norme e bias in
    F32** (pratica ggml standard, qui dichiarata).
  - **Parita' di precision verificata**
    (`strumenti/verifica_precision_pesi.py`, lettura diretta del
    safetensors pinnato): max |peso| = 214, **0** valori fuori dal range
    fp16 (65504), **0** non finiti su 494.032.768 elementi → BF16→fp16
    esatta ovunque (mantissa BF16 7 bit ≤ fp16 10 bit).
  - **Parita' di tokenizzazione verificata**: `llama-tokenize.exe` sul
    GGUF riproduce gli **stessi input_ids** del riferimento HF su tutti
    gli 8 prompt (8/8, nessun BOS aggiunto): la disparita' dichiarata in
    `docs/M3.md` («llama.cpp tokenizza il testo da se'») non si
    manifesta su questa fixture.
  - Per eseguire la misura S3 vera (dopo il via):
    `WWRR_GGUF=weights/qwen2.5-0.5b-fp16.gguf bash prove/gate_m3.sh`
    → `strumenti/misura_s3.py` scrive `prove/estratto_s3.tsv` (estratto
    committato) ed esce != 0 se il mediano dei rapporti e' sotto la
    soglia approvata del 20%.

- **Nota di sessione della misura S3 eseguita** (2026-12-26,
  18:15:03–18:28:27 UTC, log `/c/tmp/wwrr-m3-gate4.txt`): sha256 del GGUF
  **riverificato identico** prima del run; runner riordinato (commit
  `81a83df`) con S3 **subito dopo il banco** per la sessione unica
  ravvicinata dichiarata; baseline = `llama-completion.exe` b13721 con
  `-t 1 -n 32 --ignore-eos --top-k 1 --perf --no-warmup -no-cnv -co off`
  (scelta e flag corretti durante la validazione pre-misura, commit
  `81a83df`: `-no-cnv` toglie il chat template che altrimenti avvolge il
  prompt; `--perf` serve per le righe dettagliate `common_perf_print`;
  `--no-warmup` per parita' con il nostro run cold). Processo fresco per
  prompt, load (~0,5–0,75 s) escluso dai tempi di fase. Controllo di
  parita' automatico: token di prompt di llama.cpp == nostri input_ids
  su 8/8. Esito: `docs/M3.md` sez. 4.4 (mediano 21,33% ≥ 20%, VERDE,
  con le fragilità dichiarate).

## 6. Limiti dichiarati di M0

- Nessun benchmark eseguito (S3 è M3): la baseline è scaricata, pinnata e
  verificata che parte, non misurata.
- Il venv di riferimento è riusato da `/c/tmp/ddbb-venv` invece di essere
  creato dentro il progetto: versioni pinnate e dichiarate sopra; se il
  venv cambia, questo documento va aggiornato nello stesso commit che
  cambia il riferimento.
