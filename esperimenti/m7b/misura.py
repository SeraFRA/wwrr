"""Misura M7b: soglie S1-S5 e T1-T4 di docs/M7B.md.

La variante di ogni lettore si sceglie sulla raccolta «scelta»: media fra la
quota trovata su P e T e quella su C, a parita' la prima in ordine di nome. La
raccolta «misura» si guarda UNA volta, con la variante gia' scelta.

Uso: python misura.py CARTELLA PROPOSTE-SCELTA PROPOSTE-MISURA [USCITA.json]
CARTELLA contiene ranghi.json e rapporto.json; le PROPOSTE sono quelle del
prefetch di ddbb (esperimenti/m7a/prefetch_ddbb.c).
EXIT 0 misura sana (S1-S5 e controprove), 1 no. T1-T4 sono risultati.
"""

import json
import sys
from pathlib import Path

import numpy as np

import testi

# Da m7a, che testi mette davanti nel percorso: stessi conti di M7a.
from misura import K, mcnemar  # noqa: E402

LETTORI = ("dory grezzo", "dory", "dory scrive", "e5", "qwen")


def main():
    cartella = Path(sys.argv[1])
    ranghi = json.loads((cartella / "ranghi.json").read_text())
    s1 = json.loads((cartella / "rapporto.json").read_text())["s1"]
    raccolte = testi.costruisci()
    famiglia = {n: np.array([d["famiglia"] for d in r["domande"]])
                for n, r in raccolte.items()}

    def quota(colpi, dove=slice(None)):
        return 100.0 * float(np.asarray(colpi)[dove].mean())

    def colpi(lettore, variante, insieme):
        return np.array(ranghi[lettore][variante][insieme]) <= K

    vecchie = np.isin(famiglia["scelta"], ("P", "T"))
    nuove = famiglia["scelta"] == "C"
    legami = famiglia["scelta"] == "L"
    scelte = {}
    for lettore in LETTORI:
        def voto(v):
            c = colpi(lettore, v, "scelta")
            return quota(c, vecchie) + quota(c, nuove)
        scelte[lettore] = max(sorted(ranghi[lettore]), key=voto)

    presi = {l: colpi(l, scelte[l], "misura") for l in LETTORI}
    sui_legami = {l: quota(colpi(l, scelte[l], "scelta"), legami)
                  for l in LETTORI}
    for nome, percorso in (("scelta", sys.argv[2]), ("misura", sys.argv[3])):
        righe = Path(percorso).read_text(encoding="utf-8").splitlines()
        domande = raccolte[nome]["domande"]
        if len(righe) != len(domande):
            raise SystemExit("proposte %s: %d righe" % (nome, len(righe)))
        c = np.array([d["giusta"] in r.split("\t")[:K]
                      for d, r in zip(domande, righe)])
        if nome == "misura":
            presi["prefetch"] = c
        else:
            sui_legami["prefetch"] = quota(c, legami)
    p, c = famiglia["misura"] == "P", famiglia["misura"] == "C"

    print("%-12s %6s %6s %6s %6s  variante" % ("lettore", "P", "C", "P+C",
                                               "L"))
    tabella = {}
    for l in ("prefetch",) + LETTORI:
        r = tabella[l] = {"P": quota(presi[l], p), "C": quota(presi[l], c),
                          "P+C": quota(presi[l]), "L": sui_legami[l],
                          "variante": scelte.get(l, "")}
        print("%-12s %6.1f %6.1f %6.1f %6.1f  %s" % (
            l, r["P"], r["C"], r["P+C"], r["L"], r["variante"]))

    sana, esiti = True, {}

    def soglia(nome, ok, testo, guasto=True):
        nonlocal sana
        sana = sana and (ok or not guasto)
        esiti[nome] = {"verde": bool(ok), "testo": testo}
        print("  [%s] %s %s" % ("OK" if ok else "ROSSO", nome, testo))

    peggio = max(s1["scarto"], s1["scarto_dal_riferimento"])
    soglia("S1", peggio <= 1e-3, "scarto %.2g" % peggio)
    soglia("S1 controprova", s1["scarto_giro_sbagliato"] > 1e-3,
           "col giro sbagliato %.2f" % s1["scarto_giro_sbagliato"])
    imparato = quota(colpi("dory", scelte["dory"], "tenute"))
    soglia("S2", imparato >= 50, "coppie mai viste: %.1f%%" % imparato)
    acerbo = quota(colpi("dory non allenato",
                         scelte["dory"].rsplit(", ", 1)[0], "tenute"))
    soglia("S2 controprova", acerbo < 50, "non allenato: %.1f%%" % acerbo)
    for l in ("dory", "qwen"):
        caso = quota(colpi(l + " mescolato", scelte[l], "misura"))
        soglia("S3 " + l, caso <= 3, "coppie mescolate: %.1f%%" % caso)
    pre = quota(presi["prefetch"])
    soglia("S4", pre <= 30, "prefetch: %.1f%%" % pre)
    alto = max(sui_legami.values())
    soglia("S5", alto <= 10, "migliore sui legami: %.1f%%" % alto)
    for l in ("dory", "e5"):
        copiata = quota(colpi(l, scelte[l], "copia"))
        soglia("S5 controprova " + l, copiata > 10,
               "risposta copiata: %.1f%%" % copiata)

    def confronto(a, b, dove):
        return (quota(presi[a], dove) - quota(presi[b], dove),
                mcnemar(presi[a][dove], presi[b][dove]))

    d1, p1 = confronto("dory", "dory grezzo", p)
    soglia("T1", d1 >= 10 and p1 < 0.05,
           "P, Dory tradotto su grezzo: %+.1f, p=%.2g" % (d1, p1), False)
    d2, p2 = confronto("dory", "e5", p)
    soglia("T2", d2 >= -5, "P, Dory tradotto su e5: %+.1f, p=%.2g" % (d2, p2),
           False)
    da, pa = confronto("dory", "dory scrive", c)
    db, pb = confronto("dory", "e5", c)
    soglia("T3", min(da, db) >= 10 and max(pa, pb) < 0.05,
           "C, Dory tradotto su Dory che scrive: %+.1f, p=%.2g; su e5: %+.1f, "
           "p=%.2g" % (da, pa, db, pb), False)
    d4, p4 = confronto("qwen", "e5", p | c)
    soglia("T4", d4 >= -5, "P+C, Qwen tradotto su e5: %+.1f, p=%.2g"
           % (d4, p4), False)
    if len(sys.argv) > 4:
        tenute = {l: quota(colpi(l, scelte[l], "tenute"))
                  for l in ("dory", "e5", "qwen")}
        Path(sys.argv[4]).write_text(json.dumps(
            {"tabella": tabella, "esiti": esiti, "tenute": tenute,
             "sana": sana}, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8")
    print("MISURA: %s" % ("SANA" if sana else "NON VALIDA"))
    return 0 if sana else 1


if __name__ == "__main__":
    sys.exit(main())
