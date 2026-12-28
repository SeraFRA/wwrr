"""Il formato dei casi di M8 e i suoi controlli (docs/M8.md).

I casi restano sul PC di fra: contengono messaggi e note veri. casi.json e' una
lista in ordine di tempo; ogni caso ha
  messaggio  il testo scritto da fra
  note       [{"chiave", "valore"}], le note vive prima del messaggio, dalla
             scritta piu' di recente alla piu' vecchia
  aperte     le chiavi aperte prima del messaggio dopo, solo se gia' vive
  lette      [chiave, ...] una per lettura, tutte quelle avvenute prima del
             messaggio, in ordine di tempo

Uso: python casi.py CASI.json      stampa solo conteggi. EXIT 1 se non validi.
"""

import json
import sys
from pathlib import Path
from statistics import median

K = 4
MINIMO = 60


def carica(percorso):
    casi = json.loads(Path(percorso).read_text(encoding="utf-8"))
    prima = []
    for i, c in enumerate(casi):
        chiavi = [n["chiave"] for n in c["note"]]
        giusto = (c["messaggio"].strip() and c["aperte"]
                  and len(set(chiavi)) == len(chiavi)
                  and set(c["aperte"]) <= set(chiavi)
                  and not any(set("\t\r\n") & set(k) for k in chiavi)
                  and c["lette"][:len(prima)] == prima)
        if not giusto:
            raise SystemExit("caso %d non valido" % i)
        prima = c["lette"]
    return casi


def nota(n):
    """La nota come la legge e5, uguale a M7d."""
    return "passage: %s: %s" % (n["chiave"], n["valore"])


def piu_lette(caso):
    """Tutte le note vive, dalla piu' letta fin li' alla meno letta."""
    lette = caso["lette"]
    ultima = {k: i for i, k in enumerate(lette)}
    chiavi = [n["chiave"] for n in caso["note"]]
    return sorted(chiavi, key=lambda k: (-lette.count(k), -ultima.get(k, -1),
                                         chiavi.index(k)))


def main():
    casi = carica(sys.argv[1])
    print("casi %d, soglia %d" % (len(casi), MINIMO))
    print("messaggi diversi %d" % len({c["messaggio"] for c in casi}))
    print("note vive: mediana %g, minimo %d, massimo %d" % (
        median(len(c["note"]) for c in casi),
        min(len(c["note"]) for c in casi), max(len(c["note"]) for c in casi)))
    print("casi con al massimo %d note vive: %d" % (
        K, sum(len(c["note"]) <= K for c in casi)))
    print("note aperte per caso: mediana %g, massimo %d" % (
        median(len(c["aperte"]) for c in casi),
        max(len(c["aperte"]) for c in casi)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
