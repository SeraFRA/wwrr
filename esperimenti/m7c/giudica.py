"""Giudica M7c: controlli C1-C4 e, solo se verdi, risultati V1-V3.

I traduttori sono quelli di M7b, congelati: qui si applicano e basta. Le
varianti sono scritte in docs/M7C.md e non si scelgono.

Uso: python giudica.py CARTELLA TRADUTTORI.npz PROPOSTE.tsv [USCITA.json]
CARTELLA: uscita di leggi.py. PROPOSTE: prefetch di ddbb sulle domande nuove,
una riga per domanda, nell'ordine di domande.py.
EXIT 0 controlli verdi e risultati letti, 1 controlli rossi: le domande nuove
non sono state aperte.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import domande
from misura import K, mcnemar, trovate  # noqa: E402  (da m7a)

IMPRONTA = "e563081c337fc50578b1ceeaa6c9066b0c0b6f59ec86546f6de1513a710794b0"
DOMANDE = "33379c20302ad3fcdc410326e2bb288a5c77b3d78bb8fe813bfa11af8ebc8535"
# lettore: (file, traduttore o None, centrata)
LETTORI = {
    "dory": ("dory", "dory|richiesta giro4 ultimo, 3 passate", False),
    "dory scrive": ("frasi", None, False),
    "e5": ("e5", None, True),
    "e5 tradotto": ("e5", "e5|tradotto, 30 passate", False),
    "qwen": ("qwen", "qwen|richiesta fine ultimo, 10 passate", False)}


def main():
    cartella, pesi = Path(sys.argv[1]), Path(sys.argv[2])
    if hashlib.sha256(pesi.read_bytes()).hexdigest() != IMPRONTA:
        raise SystemExit("traduttori diversi da quelli di M7b")
    matrici = np.load(pesi)
    dati, errori = domande.costruisci()
    testo = json.dumps(dati, ensure_ascii=False, indent=1) + "\n"
    if errori or hashlib.sha256(testo.encode()).hexdigest() != DOMANDE:
        raise SystemExit("domande diverse da quelle fissate")
    vettori_note = np.load(cartella / "note.npz")

    def colpi(lettore, insieme, acerbo=False):
        nome, traduttore, centra = LETTORI[lettore]
        gruppo = "nuove" if insieme == "nuove" else "controlli"
        x = np.load(cartella / ("%s-%s.npz" % (gruppo, nome)))[insieme]
        if traduttore:
            w = matrici[traduttore + "|W"]
            if acerbo:
                w = np.random.default_rng(domande.SEME).permutation(
                    w.ravel()).reshape(w.shape)
            x = x @ w.T + matrici[traduttore + "|b"]
        dove = dati["domande"][insieme]
        posto = {n["chiave"]: i
                 for i, n in enumerate(dati["note"][dove["note"]])}
        giuste = np.array([posto[v["giusta"]] for v in dove["voci"]])
        if len(x) != len(giuste):
            raise SystemExit("%s %s: %d righe" % (lettore, insieme, len(x)))
        return trovate(vettori_note[dove["note"]], x, giuste, centra) <= K

    def quota(c):
        return 100.0 * float(np.mean(c))

    esiti, verde = {}, True

    def soglia(nome, ok, testo, controllo=True):
        nonlocal verde
        verde = verde and (bool(ok) or not controllo)
        esiti[nome] = {"verde": bool(ok), "testo": testo}
        print("  [%s] %s %s" % ("OK" if ok else "ROSSO", nome, testo))

    def scrivi():
        if len(sys.argv) > 4:
            Path(sys.argv[4]).write_text(json.dumps(
                esiti, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    rifatto = quota(colpi("dory", "vecchie"))
    soglia("C1", abs(rifatto - 31.5) <= 1.0,
           "Dory tradotto sulle parafrasi di M7b: %.1f%%, era 31,5" % rifatto)
    for l in ("dory", "qwen", "e5", "e5 tradotto"):
        q = quota(colpi(l, "facili"))
        soglia("C2 " + l, q >= 50, "domande facili: %.1f%%" % q)
    for l in ("dory", "qwen"):
        q = quota(colpi(l, "facili", acerbo=True))
        soglia("C2 controprova " + l, q < 50,
               "traduttore rimescolato: %.1f%%" % q)
    for l in LETTORI:
        q = quota(colpi(l, "legami"))
        soglia("C3 " + l, q <= 10, "legami: %.1f%%" % q)
    voci = dati["domande"]["nuove"]["voci"]
    righe = Path(sys.argv[3]).read_text(encoding="utf-8").splitlines()
    if len(righe) != len(voci):
        raise SystemExit("proposte: %d righe" % len(righe))
    prefetch = np.array([v["giusta"] in r.split("\t")[:K]
                         for v, r in zip(voci, righe)])
    soglia("C4", quota(prefetch) <= 30, "prefetch: %.1f%%" % quota(prefetch))
    if not verde:
        scrivi()
        print("CONTROLLI ROSSI: le domande nuove non sono state aperte")
        return 1

    presi = {l: colpi(l, "nuove") for l in LETTORI}
    presi["prefetch"] = prefetch
    autore = np.array([v["autore"] for v in voci])
    print("%-12s %7s %7s %7s" % ("lettore", "tutte", "claude", "mistral"))
    esiti["tabella"] = {}
    for l, c in presi.items():
        r = [quota(c)] + [quota(c[autore == a]) for a in ("claude", "mistral")]
        esiti["tabella"][l] = r
        print("%-12s %7.1f %7.1f %7.1f" % ((l,) + tuple(r)))

    def contro(a, b):
        return quota(presi[a]) - quota(presi[b]), mcnemar(presi[a], presi[b])

    prove = {b: contro("dory", b) for b in ("e5", "e5 tradotto")}
    soglia("V1", all(d >= 5 and p < 0.01 for d, p in prove.values()),
           "; ".join("Dory su %s: %+.1f, p=%.2g" % (b, d, p)
                     for b, (d, p) in prove.items()), False)
    d, p = contro("dory", "dory scrive")
    soglia("V2", d >= 5 and p < 0.01,
           "Dory su Dory che scrive: %+.1f, p=%.2g" % (d, p), False)
    migliore = max(("e5", "e5 tradotto"), key=lambda l: quota(presi[l]))
    d, p = contro("qwen", migliore)
    soglia("V3", d >= -5, "Qwen su %s: %+.1f, p=%.2g" % (migliore, d, p),
           False)
    scrivi()
    print("CONTROLLI VERDI, risultati letti una volta")
    return 0


if __name__ == "__main__":
    sys.exit(main())
