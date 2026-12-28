"""Giudica M7d: due lettori insieme (docs/M7D.md).

Prima i controlli C1-C3 su domande gia' consumate; solo se sono verdi si aprono
le 400 domande nuove, una volta sola, per V1-V3.

Uso: python misura_unione.py CARTELLA TRADUTTORI.npz PROPOSTE.tsv [USCITA.json]
CARTELLA: uscita di m7c/leggi.py. PROPOSTE: m7c/proposte-nuove.tsv.
EXIT 0 controlli verdi e risultati letti, 1 controlli rossi.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "m7c"))
import domande  # noqa: E402
from giudica import DOMANDE, IMPRONTA, LETTORI  # noqa: E402
from misura import K, mcnemar  # noqa: E402

E5 = ("e5", "e5 tradotto", "e5 + e5 tradotto")
UNIONI = ("dory + e5 tradotto", "qwen + e5 tradotto",
          "dory scrive + e5 tradotto")
TUTTI = tuple(LETTORI) + UNIONI + E5[2:]
# Da esperimenti/m7c/estratto.txt: facili, parafrasi di M7b, legami.
ATTESI = {
    "dory": (7.5, 31.5, 0), "dory scrive": (77.5, 17, 0),
    "e5": (100, 11.5, 0), "e5 tradotto": (100, 23.5, 0),
    "qwen": (2.5, 19, 0), "dory + e5 tradotto": (100, 29.5, 0),
    "qwen + e5 tradotto": (100, 26.5, 0),
    "dory scrive + e5 tradotto": (100, 24, 0),
    "e5 + e5 tradotto": (100, 21, 0)}


def main():
    cartella, pesi = Path(sys.argv[1]), Path(sys.argv[2])
    if hashlib.sha256(pesi.read_bytes()).hexdigest() != IMPRONTA:
        raise SystemExit("traduttori diversi da quelli di M7b")
    matrici = np.load(pesi)
    dati, errori = domande.costruisci()
    testo = json.dumps(dati, ensure_ascii=False, indent=1) + "\n"
    if errori or hashlib.sha256(testo.encode()).hexdigest() != DOMANDE:
        raise SystemExit("domande diverse da quelle fissate")
    vettori = np.load(cartella / "note.npz")

    def punti(lettore, insieme, n):
        """Somiglianza con ogni nota, senza media e divisa per lo scarto."""
        nome, traduttore, centra = LETTORI[lettore]
        gruppo = "nuove" if insieme == "nuove" else "controlli"
        x = np.load(cartella / ("%s-%s.npz" % (gruppo, nome)))[insieme]
        if traduttore:
            x = x @ matrici[traduttore + "|W"].T + matrici[traduttore + "|b"]
        if centra:
            x, n = x - n.mean(0), n - n.mean(0)
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        s = x @ (n / np.linalg.norm(n, axis=1, keepdims=True)).T
        return (s - s.mean(1, keepdims=True)) / s.std(1, keepdims=True)

    def colpi(insieme, mescola=False):
        """Per ogni lettore e unione, se la nota giusta e' fra le K."""
        dove = dati["domande"][insieme]
        posto = {n["chiave"]: i
                 for i, n in enumerate(dati["note"][dove["note"]])}
        giuste = np.array([posto[v["giusta"]] for v in dove["voci"]])
        n = vettori[dove["note"]]
        if mescola:
            n = np.random.default_rng(domande.SEME).permutation(n)
        s = {l: punti(l, insieme, n) for l in LETTORI}
        presi = {}
        for nome in TUTTI:
            somma = sum(s[l] for l in nome.split(" + "))
            if somma.shape != (len(giuste), len(posto)):
                raise SystemExit("%s %s: forma %s" % (nome, insieme,
                                                      somma.shape))
            propria = somma[np.arange(len(giuste)), giuste]
            presi[nome] = (somma >= propria[:, None]).sum(1) <= K
        return presi

    def quota(c):
        return 100.0 * float(np.mean(c))

    esiti = {}

    def soglia(nome, ok, testo):
        esiti[nome] = {"verde": bool(ok), "testo": testo}
        print("  [%s] %s %s" % ("OK" if ok else "ROSSO", nome, testo))
        return bool(ok)

    def scrivi():
        if len(sys.argv) > 4:
            Path(sys.argv[4]).write_text(json.dumps(
                esiti, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    usate = [colpi(i) for i in ("facili", "vecchie", "legami")]
    rotte = colpi("facili", mescola=True)
    controlli = []
    for l in TUTTI:
        letti = tuple(round(quota(c[l]), 1) for c in usate)
        controlli.append(soglia("C1 " + l, letti == ATTESI[l],
                                "%s, attesi %s" % (letti, ATTESI[l])))
    for l in UNIONI + E5[:2]:
        q, r = quota(usate[0][l]), quota(rotte[l])
        controlli.append(soglia("C2 " + l, q >= 50, "facili: %.1f%%" % q))
        controlli.append(soglia("C2 controprova " + l, r < 50,
                                "note mescolate: %.1f%%" % r))
    for l in TUTTI:
        q = quota(usate[2][l])
        controlli.append(soglia("C3 " + l, q <= 10, "legami: %.1f%%" % q))
    if not all(controlli):
        scrivi()
        print("CONTROLLI ROSSI: le domande nuove non sono state aperte")
        return 1

    voci = dati["domande"]["nuove"]["voci"]
    righe = Path(sys.argv[3]).read_text(encoding="utf-8").splitlines()
    if len(righe) != len(voci):
        raise SystemExit("proposte: %d righe" % len(righe))
    presi = colpi("nuove")
    presi["prefetch"] = np.array([v["giusta"] in r.split("\t")[:K]
                                  for v, r in zip(voci, righe)])
    autore = np.array([v["autore"] for v in voci])
    print("%-26s %7s %7s %7s" % ("lettore", "tutte", "claude", "mistral"))
    esiti["tabella"] = {}
    for l, c in presi.items():
        r = [quota(c)] + [quota(c[autore == a]) for a in ("claude", "mistral")]
        esiti["tabella"][l] = r
        print("%-26s %7.1f %7.1f %7.1f" % ((l,) + tuple(r)))

    def sopra(nome, a, contro):
        prove = [(b, quota(presi[a]) - quota(presi[b]),
                  mcnemar(presi[a], presi[b])) for b in contro]
        soglia(nome, all(d >= 4 and p < 0.01 for _, d, p in prove),
               a + ": " + "; ".join("su %s %+.1f, p=%.2g" % x for x in prove))

    sopra("V1", UNIONI[0], E5)
    sopra("V2", UNIONI[0], UNIONI[2:])
    sopra("V3", UNIONI[1], E5)
    scrivi()
    print("CONTROLLI VERDI, risultati letti una volta")
    return 0


if __name__ == "__main__":
    sys.exit(main())
