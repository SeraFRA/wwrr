"""Misura M7a: chi trova la nota giusta fra le 4 proposte? (docs/M7A.md)

Ingresso: corpus.json (corpus.py), le proposte del prefetch di ddbb
(prefetch_ddbb.c) e una cartella di vettori .npz, uno per lettore. Ogni .npz ha
per ogni variante due matrici, "VARIANTE|note" e "VARIANTE|domande", nell'ordine
del corpus. "auto|VARIANTE" (facoltativa) sono note rilette come domande: D2.

La variante di ogni lettore si sceglie sulla meta' "scelta" (P e T insieme, a
parita' vince la prima in ordine di nome) e si misura UNA volta sull'altra.

Uso: python misura.py CORPUS PROPOSTE CARTELLA [USCITA.json]
EXIT 0 misura sana (D2-D4), 1 no. D5-D7 sono risultati, non guasti.
"""

import json
import sys
from math import comb
from pathlib import Path

import numpy as np

K = 4


def normali(m):
    m = np.asarray(m, dtype=np.float64)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    # Un vettore nullo o non finito e' un guasto, non un pareggio.
    if not np.isfinite(m).all() or (n == 0).any():
        raise ValueError("vettori nulli o non finiti")
    return m / n


def trovate(note, domande, giuste, centra):
    if centra:
        media = np.asarray(note, dtype=np.float64).mean(axis=0)
        note, domande = note - media, domande - media
    s = normali(domande) @ normali(note).T
    # Rango pessimista: a parita' di somiglianza la nota giusta sta dietro.
    propria = s[np.arange(len(giuste)), giuste]
    return (s >= propria[:, None]).sum(axis=1)


def mcnemar(a, b):
    """p a due code, esatto, sulle sole domande in cui a e b discordano."""
    solo_a, solo_b = int((a & ~b).sum()), int((b & ~a).sum())
    n = solo_a + solo_b
    if n == 0:
        return 1.0
    coda = sum(comb(n, i) for i in range(min(solo_a, solo_b) + 1)) / 2 ** n
    return min(1.0, 2 * coda)


def main():
    corpus = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    righe = Path(sys.argv[2]).read_text(encoding="utf-8").splitlines()
    posto = {n["chiave"]: i for i, n in enumerate(corpus["note"])}
    domande = corpus["domande"]
    giuste = np.array([posto[d["giusta"]] for d in domande])
    famiglia = np.array([d["famiglia"] for d in domande])
    uso = np.array([d["uso"] for d in domande])
    if len(righe) != len(domande):
        raise SystemExit("proposte: %d righe, domande: %d"
                         % (len(righe), len(domande)))
    pt = famiglia != "L"
    scelta, misura = pt & (uso == "scelta"), pt & (uso == "misura")
    p_mis = misura & (famiglia == "P")

    colpi = {"prefetch": np.array([d["giusta"] in r.split("\t")[:K]
                                   for d, r in zip(domande, righe)])}
    varianti, scelte, auto, rotti = {}, {}, {}, []
    for f in sorted(Path(sys.argv[3]).glob("*.npz")):
        dati = np.load(f)
        nomi = sorted(k[:-5] for k in dati.files if k.endswith("|note"))
        tutte = {}
        for v in nomi:
            for centra in (False, True):
                nome = v + (" centrata" if centra else "")
                try:
                    tutte[nome] = trovate(dati[v + "|note"],
                                          dati[v + "|domande"], giuste, centra)
                    if "auto|" + v in dati.files:
                        r = trovate(dati[v + "|note"], dati["auto|" + v],
                                    np.arange(len(posto)), centra)
                        auto["%s: %s" % (f.stem, nome)] = float((r == 1).mean())
                except ValueError as e:
                    rotti.append("%s %s: %s" % (f.stem, nome, e))
        if not tutte:
            continue
        migliore = max(sorted(tutte),
                       key=lambda v: (tutte[v] <= K)[scelta].mean())
        scelte[f.stem] = migliore
        colpi[f.stem] = tutte[migliore] <= K
        varianti[f.stem] = {
            v: {"scelta": float((r <= K)[scelta].mean()),
                "primo_posto": float((r == 1)[scelta].mean())}
            for v, r in tutte.items()}

    def quota(nome, dove):
        return 100.0 * float(colpi[nome][dove].mean())

    tabella = {nome: {"P": quota(nome, p_mis),
                      "T": quota(nome, misura & (famiglia == "T")),
                      "P+T": quota(nome, misura),
                      "L": quota(nome, famiglia == "L"),
                      "variante": scelte.get(nome, "")} for nome in colpi}
    print("%-14s %6s %6s %6s %6s  variante" % ("lettore", "P", "T", "P+T", "L"))
    for nome, r in tabella.items():
        print("%-14s %6.1f %6.1f %6.1f %6.1f  %s" % (
            nome, r["P"], r["T"], r["P+T"], r["L"], r["variante"]))

    sana = True

    def soglia(nome, ok, testo, guasto=True):
        nonlocal sana
        sana = sana and (ok or not guasto)
        print("  [%s] %s %s" % ("OK" if ok else "ROSSO", nome, testo))

    for r in rotti:
        print("  guasto:", r)
    peggio = min(auto.values(), default=0.0)
    soglia("D2", not rotti and peggio == 1.0,
           "una nota cercata col suo testo esce prima: %.2f%%" % (100 * peggio))
    p_tutte = quota("prefetch", famiglia == "P")
    soglia("D3", p_tutte <= 30, "prefetch su tutte le P: %.1f%%" % p_tutte)
    peggio_l = max(r["L"] for r in tabella.values())
    soglia("D4", peggio_l <= 10, "migliore su L: %.1f%%" % peggio_l)
    p = None
    if "dory4" in colpi:
        guadagno = quota("dory4", p_mis) - quota("prefetch", p_mis)
        p = mcnemar(colpi["dory4"][p_mis], colpi["prefetch"][p_mis])
        soglia("D5", guadagno >= 20 and p < 0.01,
               "Dory su prefetch, P: %+.1f punti, p=%.2g" % (guadagno, p), False)
        if "e5" in colpi:
            d = quota("dory4", misura) - quota("e5", misura)
            soglia("D6", d >= -5, "Dory su e5-small, P+T: %+.1f" % d, False)
        if "dory1" in colpi:
            d = quota("dory4", misura) - quota("dory1", misura)
            soglia("D7", d >= 5, "4 giri su 1, P+T: %+.1f" % d, False)
    if len(sys.argv) > 4:
        Path(sys.argv[4]).write_text(json.dumps(
            {"tabella": tabella, "varianti": varianti, "auto": auto,
             "mcnemar_p": p, "sana": sana}, indent=1) + "\n", encoding="utf-8")
    print("MISURA: %s" % ("SANA" if sana else "NON VALIDA"))
    return 0 if sana else 1


if __name__ == "__main__":
    sys.exit(main())
