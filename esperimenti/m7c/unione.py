"""Esplorazione per il passo dopo M7c: due lettori insieme.

Usa solo domande gia' consumate: le 40 facili, le 200 parafrasi di M7b e le 40
legami. I file delle domande nuove non si aprono.
Unioni: «ranghi» somma 1/(60+posto); «punti» somma le somiglianze, dopo aver
tolto a ogni domanda la media e diviso per lo scarto sulle note.

Uso: python unione.py CARTELLA TRADUTTORI.npz
"""

import sys
from pathlib import Path

import numpy as np

import domande
from giudica import LETTORI
from misura import K, mcnemar

COPPIE = [("dory", "e5"), ("dory", "e5 tradotto"), ("qwen", "e5"),
          ("qwen", "e5 tradotto"), ("e5", "e5 tradotto"),
          ("dory scrive", "e5"), ("dory scrive", "e5 tradotto")]


def main():
    cartella, matrici = Path(sys.argv[1]), np.load(sys.argv[2])
    dati, _ = domande.costruisci()
    vettori = np.load(cartella / "note.npz")

    def somiglianze(lettore, insieme):
        nome, traduttore, centra = LETTORI[lettore]
        x = np.load(cartella / ("controlli-%s.npz" % nome))[insieme]
        n = vettori[dati["domande"][insieme]["note"]]
        if traduttore:
            x = x @ matrici[traduttore + "|W"].T + matrici[traduttore + "|b"]
        if centra:
            x, n = x - n.mean(0), n - n.mean(0)
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        return x @ (n / np.linalg.norm(n, axis=1, keepdims=True)).T

    def ranghi(s):
        return 1 / (61 + np.argsort(np.argsort(-s, axis=1), axis=1))

    def punti(s):
        return (s - s.mean(1, keepdims=True)) / s.std(1, keepdims=True)

    insiemi = ("facili", "vecchie", "legami")
    esiti = {}
    for insieme in insiemi:
        dove = dati["domande"][insieme]
        posto = {n["chiave"]: i
                 for i, n in enumerate(dati["note"][dove["note"]])}
        giuste = np.array([posto[v["giusta"]] for v in dove["voci"]])

        def colpi(s):
            propria = s[np.arange(len(s)), giuste]
            return (s >= propria[:, None]).sum(1) <= K

        s = {l: somiglianze(l, insieme) for l in LETTORI}
        for l in LETTORI:
            esiti.setdefault(l, {})[insieme] = colpi(s[l])
        for a, b in COPPIE:
            for nome, f in (("ranghi", ranghi), ("punti", punti)):
                esiti.setdefault("%s + %s, %s" % (a, b, nome), {})[insieme] = \
                    colpi(f(s[a]) + f(s[b]))
    print("%-34s %7s %7s %7s  p su e5 tradotto, parafrasi" % (
        ("lettore",) + insiemi))
    for nome, e in esiti.items():
        print("%-34s %7.1f %7.1f %7.1f  %.2g" % (
            (nome,) + tuple(100 * e[i].mean() for i in insiemi)
            + (mcnemar(e["vecchie"], esiti["e5 tradotto"]["vecchie"]),)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
