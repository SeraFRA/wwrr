"""Esplorazione dopo C2 rosso: che cosa trova un lettore al posto della nota.

Legge solo i controlli, mai le domande nuove. Non cambia nessun verdetto.
Le domande facili hanno la forma «dove si trova OGGETTO di PERSONA?».

Uso: python esplora.py CARTELLA TRADUTTORI.npz
"""

import sys
from pathlib import Path

import numpy as np

import domande
from giudica import LETTORI
from misura import K


def main():
    cartella, matrici = Path(sys.argv[1]), np.load(sys.argv[2])
    dati, _ = domande.costruisci()
    note = dati["note"]["nuove"]
    vettori = np.load(cartella / "note.npz")["nuove"]
    print("%-12s %7s %7s %7s %7s %7s  %s" % (
        "lettore", "giusta", "oggetto", "persona", "oggetti/", "mediana",
        "somiglianza media fra le domande"))
    for lettore, (nome, traduttore, centra) in LETTORI.items():
        x = np.load(cartella / ("controlli-%s.npz" % nome))["facili"]
        if traduttore:
            x = x @ matrici[traduttore + "|W"].T + matrici[traduttore + "|b"]
        n = vettori
        if centra:
            x, n = x - n.mean(0), n - n.mean(0)
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        ordine = np.argsort(-(x @ n.T), axis=1)
        conta, posti = np.zeros(4), []
        for riga, voce in zip(ordine, dati["domande"]["facili"]["voci"]):
            oggetto, persona = voce["domanda"][:-1].rsplit(" di ", 1)
            oggetto = oggetto.split()[-1]
            primi = [note[i] for i in riga[:K]]
            testi = [p["chiave"] + " " + p["valore"] for p in primi]
            conta += [any(p["chiave"] == voce["giusta"] for p in primi),
                      any(oggetto in t for t in testi),
                      any(persona in t for t in testi),
                      any(p["chiave"].startswith("oggetti/") for p in primi)]
            posti.append([note[i]["chiave"] for i in riga].index(
                voce["giusta"]) + 1)
        fra = (x @ x.T)[~np.eye(len(x), dtype=bool)].mean()
        print("%-12s %6.1f%% %6.1f%% %6.1f%% %7.1f%% %7.0f  %.2f" % (
            (lettore,) + tuple(100 * conta / len(x))
            + (np.median(posti), fra)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
