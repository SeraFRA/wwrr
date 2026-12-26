#!/usr/bin/env python3
"""Riferimento transformers PINNATO per il gate S2 di wwrr.

Carica Qwen2.5-0.5B in fp32 su CPU con la transformers pinnata in
docs/AMBIENTE.md e, per ogni prompt di fixture/prompts.json, salva in
fixture/riferimento.json:

  - input_ids del prompt (il forward C di M2 partira' da questi id,
    senza dipendere dal tokenizer);
  - top-1 del next token (id + testo decodificato);
  - top-5 logits sulla SOLA posizione del next token (ultima posizione),
    con id, testo e valore del logit.

Perche' solo top-5 e solo sull'ultima posizione: i logits completi sono
151936 float per posizione; l'estratto.top5 e' abbastanza per il gate S2
(top-1 identico + scostamento massimo assoluto sui logits dei top-5 del
riferimento, soglia 0.1 preregistrata). Dichiarato qui e in
fixture/riferimento.json, come vuole il metodo: i limiti si dichiarano in
testa al file.

Uso:  python strumenti/riferimento.py
Dipendenze: il venv pinnato (vedi docs/AMBIENTE.md). Nessun numero scritto
a mano: tutto viene ricalcolato a ogni esecuzione.
"""

import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

RADICE = Path(__file__).resolve().parent.parent
WEIGHTS = RADICE / "weights"
PROMPTS = RADICE / "fixture" / "prompts.json"
OUT = RADICE / "fixture" / "riferimento.json"

REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"  # pin HF, vedi docs/AMBIENTE.md
TOPK = 5


def main() -> int:
    import transformers

    prompts_doc = json.loads(PROMPTS.read_text(encoding="utf-8"))
    prompts = prompts_doc["prompt"]

    tokenizer = AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        WEIGHTS,
        dtype=torch.float32,  # riferimento in fp32, come da contratto M0
        local_files_only=True,
    )
    model.eval()

    estratto = {
        "modello": "Qwen/Qwen2.5-0.5B",
        "revision": REVISION,
        "riferimento": {
            "transformers": transformers.__version__,
            "torch": torch.__version__,
            "python": sys.version.split()[0],
            "dtype": "float32",
            "device": "cpu",
        },
        "estratto": (
            "top-%d logits sulla sola posizione del next token (ultima "
            "posizione della sequenza), con id e testo; piu' top-1 id+testo "
            "e input_ids del prompt. I logits completi (151936 per "
            "posizione) non sono salvati: dimensione contenuta, dichiarato."
            % TOPK
        ),
        "topk": TOPK,
        "prompt": [],
    }

    for testo in prompts:
        ids = tokenizer(testo, return_tensors="pt").input_ids
        with torch.no_grad():
            out = model(ids)
        logits = out.logits[0, -1, :]  # solo posizione del next token
        top = torch.topk(logits, TOPK)
        voci = []
        for val, idx in zip(top.values.tolist(), top.indices.tolist()):
            voci.append(
                {
                    "id": idx,
                    "testo": tokenizer.decode([idx]),
                    "logit": val,
                }
            )
        top1_id = top.indices[0].item()
        estratto["prompt"].append(
            {
                "testo": testo,
                "input_ids": ids[0].tolist(),
                "top1": {"id": top1_id, "testo": tokenizer.decode([top1_id])},
                "top5": voci,
            }
        )
        print(
            "prompt %r -> top1 id=%d testo=%r logit=%.6f"
            % (testo, top1_id, tokenizer.decode([top1_id]), top.values[0].item())
        )

    OUT.write_text(
        json.dumps(estratto, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
    )
    print("scritto", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
