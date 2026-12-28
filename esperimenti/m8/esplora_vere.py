"""Esplorazione dopo C3 rosso: i lettori accanto al caso. Nessun verdetto.

Per ogni caso si calcola anche quanto si indovina proponendo 4 note a sorte, che
dipende da quante note vive e aperte ci sono. Stampa solo percentuali.

Uso: python esplora_vere.py CASI.json VETTORI TRADUTTORI.npz PREFETCH
"""

import sys
from math import comb
from pathlib import Path

import numpy as np

from misura_vere import (K, LETTORI, carica, mcnemar, nota, piu_lette,
                         prefetch, punti)

MOLTE = 20


def main():
    casi, matrici = carica(sys.argv[1]), np.load(sys.argv[3])
    v = np.load(Path(sys.argv[2]) / "casi.npz")
    riga = {t: i for i, t in enumerate(sorted(
        {nota(n) for c in casi for n in c["note"]}))}

    def traduci(lettore, x):
        t = LETTORI[lettore][1]
        return x @ matrici[t + "|W"].T + matrici[t + "|b"]

    te, tq = traduci("e5 tradotto", v["e5"]), traduci("qwen", v["qwen"])
    presi, sorte = {}, []
    for i, c in enumerate(casi):
        chiavi = [n["chiave"] for n in c["note"]]
        n = v["note"][[riga[nota(x)] for x in c["note"]]]
        pe, pq = punti(te[i:i + 1], n)[0], punti(tq[i:i + 1], n)[0]

        def ordine(s):
            return [chiavi[j] for j in np.argsort(-s, kind="stable")]

        unione, lette = ordine(pe + pq), piu_lette(c)
        elenchi = {
            "prefetch": prefetch(sys.argv[4], c), "e5 tradotto": ordine(pe),
            "qwen": ordine(pq), "qwen + e5": unione,
            "scritte piu' di recente": chiavi, "piu' lette": lette,
            "2 piu' lette + 2 di qwen + e5":
                lette[:2] + [k for k in unione if k not in lette[:2]],
            "2 piu' lette + 2 recenti":
                lette[:2] + [k for k in chiavi if k not in lette[:2]]}
        for l, p in elenchi.items():
            presi.setdefault(l, []).append(
                bool(set(p[:K]) & set(c["aperte"])))
        altre = len(chiavi) - len(c["aperte"])
        sorte.append(1 - comb(altre, K) / comb(max(len(chiavi), K), K))
    presi = {l: np.array(p) for l, p in presi.items()}
    molte = np.array([len(c["note"]) >= MOLTE for c in casi])
    print("%-32s %7s %18s" % ("lettore", "tutti", "%d note o piu'" % MOLTE))
    for l, p in [("a sorte", np.array(sorte))] + list(presi.items()):
        print("%-32s %7.1f %18.1f" % (l, 100 * p.mean(), 100 * p[molte].mean()))
    print("casi: %d, con %d note o piu' %d" % (len(casi), MOLTE, molte.sum()))
    print("p (tutti i casi): qwen + e5 su piu' lette %.2g, su prefetch %.2g" % (
        mcnemar(presi["qwen + e5"], presi["piu' lette"]),
        mcnemar(presi["qwen + e5"], presi["prefetch"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
