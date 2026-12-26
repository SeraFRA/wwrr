#!/usr/bin/env python3
"""Riferimento di GENERAZIONE greedy per il gate M3.1 di wwrr (docs/M3.md).

Carica Qwen2.5-0.5B in fp32 su CPU con la transformers PINNATA in
docs/AMBIENTE.md (venv /c/tmp/ddbb-venv) e, per ciascuno degli 8 prompt di
fixture/riferimento.json, genera in greedy ESATTAMENTE n_tokens=32 token
partendo dagli STESSI input_ids del file (letti dal file, non ritokenizzati:
il nostro motore C parte da quei id, senza tokenizer C in M3).

Metodo (dichiarato, come vuole docs/M3.md sez. 1):
  - loop greedy MANUALE con use_cache=True: prefill del prompt, poi
    argmax sui logits -> token, forward del solo token con la cache,
    argmax -> ... per esattamente N token;
  - NESSUNO stop su EOS (si generano N token anche se argmax produce
    l'id EOS), nessun logits processor, torch.no_grad;
  - attention implementation: quella di DEFAULT della transformers
    pinnata (la stessa metodologia con cui e' stata generata la fixture
    M2); si registra in output quale e' stata usata;
  - argmax di torch su CPU; si conta a ogni passo quanti logits sono
    esattamente pari al massimo (pari merito esatti): se capita si
    urla, perche' il nostro argmax C usa la regola "id piu' basso".

Output: fixture/generazione_riferimento.json — per ogni prompt: testo,
input_ids, esito del check tokenizer, i N id generati e il testo
decodificato (informativo). QUESTO FILE E' IL RIFERIMENTO DI CORRETTEZZA
DEL DECODING: non si ritocca dopo aver visto i numeri del motore C.

Uso:  python strumenti/generazione_riferimento.py
Dipendenze: il venv pinnato (docs/AMBIENTE.md). Nessun numero scritto a
mano: tutto viene ricalcolato a ogni esecuzione.
"""

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

RADICE = Path(__file__).resolve().parent.parent
WEIGHTS = RADICE / "weights"
RIF = RADICE / "fixture" / "riferimento.json"
OUT = RADICE / "fixture" / "generazione_riferimento.json"

REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"  # pin HF, docs/AMBIENTE.md
N_TOKENS = 32  # fissata in docs/M3.md sez. 0 PRIMA di misurare


def main() -> int:
    import transformers

    rif_doc = json.loads(RIF.read_text(encoding="utf-8"))
    prompts = rif_doc["prompt"]

    tokenizer = AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        WEIGHTS,
        dtype=torch.float32,  # riferimento in fp32, come da contratto M0
        local_files_only=True,
    )
    model.eval()
    attn_impl = getattr(model.config, "_attn_implementation", "?")

    estratto = {
        "modello": "Qwen/Qwen2.5-0.5B",
        "revision": REVISION,
        "riferimento": {
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "python": sys.version.split()[0],
            "dtype": "float32",
            "device": "cpu",
            "attn_implementation": attn_impl,
        },
        "metodo": (
            "greedy manuale con use_cache=True: prefill del prompt poi argmax "
            "sui logits e forward del solo token con la cache, per esattamente "
            "n_tokens token per prompt; nessuno stop su EOS; nessun logits "
            "processor; torch.no_grad; si parte dagli input_ids di "
            "fixture/riferimento.json (letti dal file, non ritokenizzati); "
            "attention implementation di default della transformers pinnata; "
            "argmax di torch su CPU con conteggio dei pari merito esatti "
            "(regola del motore C: id piu' basso; i pari merito esatti in "
            "fp32 non si aspettano)"
        ),
        "n_tokens": N_TOKENS,
        "prompt": [],
    }

    max_tie = 1
    for idx, p in enumerate(prompts):
        testo = p["testo"]
        ids = list(p["input_ids"])

        # check di coerenza: il tokenizer della snapshot pinnata deve
        # ritokenizzare lo stesso testo negli STESSI id (altrimenti il
        # riferimento non parte dagli id dichiarati: refusal ad alta voce)
        ids_tok = tokenizer(testo, return_tensors="pt").input_ids[0].tolist()
        check_tok = ids_tok == ids
        if not check_tok:
            print(
                "REFUSAL: prompt %d tokenizer diverge dagli input_ids del "
                "riferimento M2: %r vs %r" % (idx, ids_tok, ids),
                flush=True,
            )
            return 2

        t0 = time.time()
        with torch.no_grad():
            inp = torch.tensor([ids], dtype=torch.long)
            out = model(inp, use_cache=True)
            past = out.past_key_values
            logits = out.logits[0, -1, :]
            generati = []
            for step in range(N_TOKENS):
                mx = logits.max()
                tie = int((logits == mx).sum().item())
                if tie > max_tie:
                    max_tie = tie
                nxt = int(logits.argmax().item())
                generati.append(nxt)
                if step < N_TOKENS - 1:
                    out = model(
                        torch.tensor([[nxt]], dtype=torch.long),
                        past_key_values=past,
                        use_cache=True,
                    )
                    past = out.past_key_values
                    logits = out.logits[0, -1, :]
        dt = time.time() - t0

        testo_gen = tokenizer.decode(generati)
        estratto["prompt"].append(
            {
                "testo": testo,
                "input_ids": ids,
                "tokenizer_check": check_tok,
                "generati": generati,
                "generati_testo": testo_gen,
            }
        )
        print(
            "prompt %d/%d (%d id in, %.1fs): %r"
            % (idx + 1, len(prompts), len(ids), dt, testo_gen),
            flush=True,
        )
        print("   ids: %s" % generati, flush=True)

    if max_tie > 1:
        print(
            "ATTENZIONE: osservati pari merito esatti sui logits (max tie=%d): "
            "la regola di tie-break va dichiarata e verificata" % max_tie,
            flush=True,
        )
    estratto["max_pari_merito_osservato"] = max_tie

    OUT.write_text(
        json.dumps(estratto, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
    )
    print("scritto", OUT, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
