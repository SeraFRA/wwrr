"""Allena il traduttore di M7b e calcola i ranghi (docs/M7B.md).

Il traduttore e' un solo strato lineare: dallo stato della domanda al vettore
di e5 della nota giusta, lontano da quelli delle altre (InfoNCE). Si allena solo
su SQuAD-it. Da qui escono i ranghi di TUTTE le varianti; scegliere e giudicare
tocca a misura.py.

Uso: python traduci.py USCITA [passate]
Legge dory.npz, qwen.npz, e5.npz. Scrive ranghi.json e traduttori.npz.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

import testi

from misura import trovate  # noqa: E402  (da m7a, come testi dispone)

PASSATE = (3, 10, 30)
LOTTO, TAU, PASSO, SEME = 500, 0.05, 1e-3, 20261228
INSIEMI = ("tenute", "scelta", "misura", "copia")


def allena(stati, bersagli, passate, dove):
    """{passate: (W, b)} lungo un solo allenamento."""
    torch.manual_seed(SEME)
    x = torch.as_tensor(stati, dtype=torch.float32, device=dove)
    y = torch.nn.functional.normalize(
        torch.as_tensor(bersagli, dtype=torch.float32, device=dove), dim=1)
    media, scala = x.mean(0), x.std(0) + 1e-6
    x = (x - media) / scala
    strato = torch.nn.Linear(x.shape[1], y.shape[1]).to(dove)
    ottimo = torch.optim.AdamW(strato.parameters(), lr=PASSO,
                               weight_decay=0.01)
    lotto, fuori = min(LOTTO, len(x)), {}
    for giro in range(1, max(passate) + 1):
        ordine = torch.randperm(len(x), device=dove)
        for da in range(0, len(x) - lotto + 1, lotto):
            qui = ordine[da:da + lotto]
            q = torch.nn.functional.normalize(strato(x[qui]), dim=1)
            perdita = torch.nn.functional.cross_entropy(
                q @ y[qui].T / TAU, torch.arange(lotto, device=dove))
            ottimo.zero_grad()
            perdita.backward()
            ottimo.step()
        if giro in passate:
            # Media e scala entrano nello strato: resta una sola matrice.
            w = strato.weight.detach() / scala
            b = strato.bias.detach() - w @ media
            fuori[giro] = (w.cpu().numpy(), b.cpu().numpy())
    return fuori


def main():
    uscita = Path(sys.argv[1])
    passate = (tuple(int(p) for p in sys.argv[2].split(","))
               if len(sys.argv) > 2 else PASSATE)
    dove = "cuda" if torch.cuda.is_available() else "cpu"
    e5 = np.load(uscita / "e5.npz")
    raccolte = testi.costruisci()
    giuste = {}
    for nome, r in raccolte.items():
        posto = {n["chiave"]: i for i, n in enumerate(r["note"])}
        giuste[nome] = np.array([posto[d["giusta"]] for d in r["domande"]])
    giuste["copia"] = np.array(
        [g for g, d in zip(giuste["scelta"], raccolte["scelta"]["domande"])
         if d["famiglia"] == "L"])
    giuste["tenute"] = np.arange(len(e5["note-tenute"]))
    ranghi, matrici = {}, {}

    def segna(lettore, variante, insieme, domande, note, centra=False):
        ranghi.setdefault(lettore, {}).setdefault(variante, {})[insieme] = (
            trovate(note, domande, giuste[insieme], centra).tolist())

    def note_e5(insieme):
        return e5["note-scelta" if insieme == "copia" else "note-" + insieme]

    def traduttori(lettore, variante, impara, letti, altri=()):
        """letti e altri: {insieme: stati}. altri = (lettore, letti) in piu'."""
        bersagli = e5["note-impara"]
        rimescolo = np.random.default_rng(SEME).permutation(len(bersagli))
        for nome, mira in ((lettore, bersagli),
                           (lettore + " mescolato", bersagli[rimescolo])):
            for p, (w, b) in allena(impara, mira, passate, dove).items():
                v = "%s, %d passate" % (variante, p)
                coppie = [(nome, letti)]
                if nome == lettore:
                    matrici["%s|%s|W" % (lettore, v)] = w
                    matrici["%s|%s|b" % (lettore, v)] = b
                    coppie += altri
                for chi, stati in coppie:
                    for insieme, s in stati.items():
                        segna(chi, v, insieme, s @ w.T + b, note_e5(insieme))
        sorte = np.random.default_rng(SEME)
        w = sorte.standard_normal((bersagli.shape[1], impara.shape[1]))
        for insieme, s in letti.items():
            segna(lettore + " non allenato", variante, insieme,
                  (s - impara.mean(0)) / (impara.std(0) + 1e-6) @ w.T,
                  note_e5(insieme))

    # Dory grezzo, come in M7a: note e domande lette da Dory.
    d = np.load(uscita / "dory.npz")
    for v in sorted(k[len("note-misura|"):] for k in d.files
                    if k.startswith("note-misura|")):
        for centra in (False, True):
            for insieme in ("scelta", "misura", "copia"):
                pool = "scelta" if insieme == "copia" else insieme
                segna("dory grezzo", v + (" centrata" if centra else ""),
                      insieme, d["%s|%s" % (insieme, v)],
                      d["note-%s|%s" % (pool, v)], centra)
    # e5 sul testo, ed e5 sulla frase scritta da Dory.
    del_testo = {i: e5[i] for i in INSIEMI}
    della_frase = {i: e5["frasi-" + i] for i in ("scelta", "misura", "copia")}
    for lettore, letti in (("e5", del_testo), ("dory scrive", della_frase)):
        for insieme, x in letti.items():
            for centra in (False, True):
                segna(lettore, "senza traduttore" +
                      (" centrata" if centra else ""), insieme, x,
                      note_e5(insieme), centra)
    traduttori("e5", "tradotto", e5["impara"], del_testo,
               [("dory scrive", della_frase)])
    print("e5 fatto", flush=True)
    for lettore in ("dory", "qwen"):
        d = np.load(uscita / (lettore + ".npz"))
        for v in sorted(k[len("impara|"):] for k in d.files
                        if k.startswith("impara|")):
            traduttori(lettore, v, d["impara|" + v],
                       {i: d["%s|%s" % (i, v)] for i in INSIEMI})
            print(lettore, v, "fatto", flush=True)
    (uscita / "ranghi.json").write_text(json.dumps(ranghi) + "\n")
    np.savez(uscita / "traduttori.npz", **matrici)
    return 0


if __name__ == "__main__":
    sys.exit(main())
