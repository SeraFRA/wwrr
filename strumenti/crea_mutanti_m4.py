#!/usr/bin/env python3
"""Mutanti di M4 (docs/M4.md sez. 6), fuori dall'albero.

  coda_persa    salta gli elementi dopo l'ultimo gruppo di 32: rosso su V2
                (il modello vero non se ne accorge, vedi src/dot.h);
  corsia_persa  somma 31 parziali su 32: rosso su V2 e sui 256 token.

Uso: python strumenti/crea_mutanti_m4.py DIR
"""

import shutil
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent

MUTANTI = [
    ("coda_persa",
     "    for (; k < n; k++) {\n        s += a[k] * b[k];\n    }\n",
     "    /* MUTANTE coda_persa */\n"),
    ("corsia_persa",
     "    for (z = 0; z < FW_CORSIE; z++) {\n        s += corsia[z];",
     "    for (z = 1; z < FW_CORSIE; z++) { /* MUTANTE corsia_persa */\n"
     "        s += corsia[z];"),
]


def main():
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    dest = Path(sys.argv[1])
    originale = (RADICE / "src/dot.h").read_text(encoding="utf-8")
    for nome, vecchio, nuovo in MUTANTI:
        if originale.count(vecchio) != 1:
            print("ERRORE: ancora di '%s' non unica in src/dot.h" % nome)
            return 1
        d = dest / nome
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(RADICE / "src", d / "src")
        shutil.copytree(RADICE / "prove", d / "prove")
        (d / "src/dot.h").write_text(originale.replace(vecchio, nuovo),
                                     encoding="utf-8")
        print("mutante %s creato" % nome)
    return 0


if __name__ == "__main__":
    sys.exit(main())
