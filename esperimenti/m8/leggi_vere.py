"""Vettori di e5 e stati di Qwen per M8, sul PC, senza GPU e senza rete.

Come m7c/leggi.py, con i modelli presi da cartelle locali. Rilegge anche le 400
domande di M7d, che servono al controllo C1.

Uso: python leggi_vere.py CASI.json E5 QWEN USCITA
Scrive m7d.npz, casi.npz (messaggi, e note senza ripetizioni) e tempi.json.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI.parent / "m7c"))
import domande  # noqa: E402
import stati  # noqa: E402  (da m7b)

sys.path.insert(0, str(QUI))
from casi import carica, nota  # noqa: E402


@torch.inference_mode()
def main():
    casi, uscita = carica(sys.argv[1]), Path(sys.argv[4])
    uscita.mkdir(parents=True, exist_ok=True)
    dati, errori = domande.costruisci()
    if errori:
        raise SystemExit("domande rifiutate")

    def apri(cartella):
        return (AutoTokenizer.from_pretrained(cartella, local_files_only=True),
                AutoModel.from_pretrained(cartella, dtype=torch.float32,
                                          local_files_only=True).eval())

    tok, modello = apri(sys.argv[2])

    def e5(testo):
        x = tok(testo, return_tensors="pt", truncation=True, max_length=512)
        return modello(**x).last_hidden_state[0].mean(0).numpy()

    vere = sorted({nota(n) for c in casi for n in c["note"]})
    messaggi = [c["messaggio"] for c in casi]
    prove = [v["domanda"] for v in dati["domande"]["nuove"]["voci"]]
    m7d = {"note": np.stack([e5(nota(n)) for n in dati["note"]["nuove"]]),
           "e5": np.stack([e5("query: " + t) for t in prove])}
    reali = {"note": np.stack([e5(t) for t in vere])}
    tempi = {}

    def cronometra(nome, f, testi):
        righe, durate = [], []
        for t in testi:
            inizio = time.perf_counter()
            righe.append(f(t))
            durate.append(time.perf_counter() - inizio)
        tempi[nome] = {"p50": float(np.percentile(durate, 50)),
                       "p90": float(np.percentile(durate, 90))}
        return np.stack(righe)

    reali["e5"] = cronometra("e5", e5, ["query: " + t for t in messaggi])
    print("e5 fatto", flush=True)
    del tok, modello
    tok, modello = apri(sys.argv[3])

    def qwen(testo):
        x = tok(stati.RICHIESTA % testo, return_tensors="pt")
        return modello(**x, output_hidden_states=True) \
            .hidden_states[-1][0, -1].numpy()

    m7d["qwen"] = np.stack([qwen(t) for t in prove])
    reali["qwen"] = cronometra("qwen", qwen, messaggi)
    np.savez(uscita / "m7d.npz", **m7d)
    np.savez(uscita / "casi.npz", **reali)
    (uscita / "tempi.json").write_text(json.dumps(tempi, indent=1))
    print("Qwen fatto", tempi)
    return 0


if __name__ == "__main__":
    sys.exit(main())
