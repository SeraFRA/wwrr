"""Legge gli stati e i vettori di M7c (docs/M7C.md). Niente allenamento.

Usa i lettori di M7b, uguali. Gli insiemi di controllo e le domande nuove
finiscono in file separati: giudica.py apre i secondi solo se i controlli sono
verdi.

Uso: python leggi.py prova|dory NEMO USCITA PESI
     python leggi.py altri      -    USCITA
Scrive controlli-*.npz, nuove-*.npz, note.npz, frasi.json, rapporto.json.
EXIT 0 verde, 1 rosso.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import domande
import stati  # noqa: E402  (da m7b)
import estrai  # noqa: E402  (da m7a)

CONTROLLI = ("facili", "vecchie", "legami")


def testi_di(dati, insieme):
    return [v["domanda"] for v in dati["domande"][insieme]["voci"]]


def salva(uscita, lettore, per_insieme):
    np.savez(uscita / ("controlli-%s.npz" % lettore),
             **{i: per_insieme[i] for i in CONTROLLI})
    np.savez(uscita / ("nuove-%s.npz" % lettore), nuove=per_insieme["nuove"])


def dory(modo, dati, nemo, uscita, pesi):
    from tokenizers import Tokenizer
    prova = modo == "prova"
    tok = Tokenizer.from_file(str(pesi / "tokenizer.json"))

    def ids(testo):
        return tok.encode(testo, add_special_tokens=False).ids

    rapporto = {"modo": modo, "torch": torch.__version__}
    dove = ("cpu", "cpu") if prova else ("cuda:0", "cuda:1")
    if prova:
        torch.manual_seed(7)
    lettore = stati.Lettore(nemo, estrai.configura(nemo, pesi, prova), dove)
    if not prova:
        rapporto["pesi_caricati"] = lettore.carica(pesi)
        logits, _ = lettore.leggi([ids("The capital of France is")], 4)
        rapporto["capitale"] = tok.decode([int(logits[0].argmax())])
        if rapporto["capitale"].strip() != "Paris":
            raise SystemExit("il modello non risponde Paris")
    inizio, per_insieme, frasi = time.time(), {}, {}
    for insieme in CONTROLLI + ("nuove",):
        righe = [ids(stati.RICHIESTA % t) for t in testi_di(dati, insieme)]
        if prova:
            righe = righe[:4]
        letti, scritti = lettore.con_richiesta(
            righe, 2 if prova else stati.FRASE_MAX,
            lambda n: "\n" in tok.decode(n).lstrip())
        per_insieme[insieme] = letti["giro4 ultimo"]
        frasi[insieme] = [tok.decode(n).strip().split("\n")[0].strip()
                          for n in scritti]
        rapporto["secondi_" + insieme] = round(time.time() - inizio, 1)
        print(insieme, "a", rapporto["secondi_" + insieme], "s", flush=True)
    salva(uscita, "dory", per_insieme)
    (uscita / "frasi.json").write_text(
        json.dumps(frasi, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    (uscita / "rapporto.json").write_text(json.dumps(rapporto, indent=1))
    return 0


@torch.inference_mode()
def altri(dati, uscita):
    from transformers import AutoModel, AutoTokenizer
    dove = "cuda" if torch.cuda.is_available() else "cpu"
    frasi = json.loads((uscita / "frasi.json").read_text(encoding="utf-8"))

    def carica(nome, **altro):
        return (AutoTokenizer.from_pretrained(nome, **altro),
                AutoModel.from_pretrained(nome, dtype=torch.float32,
                                          **altro).to(dove).eval())

    tok, modello = carica(estrai.E5)

    def e5(elenco):
        return np.stack([
            modello(**tok(t, return_tensors="pt", truncation=True,
                          max_length=512).to(dove))
            .last_hidden_state[0].mean(0).float().cpu().numpy()
            for t in elenco])

    np.savez(uscita / "note.npz", **{
        nome: e5(["passage: %s: %s" % (n["chiave"], n["valore"])
                  for n in note]) for nome, note in dati["note"].items()})
    tutti = CONTROLLI + ("nuove",)
    salva(uscita, "e5", {i: e5(["query: " + t for t in testi_di(dati, i)])
                         for i in tutti})
    salva(uscita, "frasi", {i: e5(["query: " + t for t in frasi[i]])
                            for i in tutti})
    print("e5 fatto", flush=True)
    tok, modello = carica(stati.QWEN, revision=stati.QWEN_REV)

    def qwen(testo):
        x = tok(stati.RICHIESTA % testo, return_tensors="pt").to(dove)
        # L'ultimo strato, dopo la norma: la variante «fine» di M7b.
        return (modello(**x, output_hidden_states=True).hidden_states[-1][0, -1]
                .float().cpu().numpy())

    salva(uscita, "qwen", {i: np.stack([qwen(t) for t in testi_di(dati, i)])
                           for i in tutti})
    print("Qwen fatto", flush=True)
    return 0


def main():
    modo, nemo, uscita = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    uscita.mkdir(parents=True, exist_ok=True)
    dati, errori = domande.costruisci()
    if errori:
        raise SystemExit("domande rifiutate: %s" % errori[:3])
    if modo == "altri":
        return altri(dati, uscita)
    return dory(modo, dati, nemo, uscita, Path(sys.argv[4]))


if __name__ == "__main__":
    sys.exit(main())
