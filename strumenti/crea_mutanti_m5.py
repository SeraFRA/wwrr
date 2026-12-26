#!/usr/bin/env python3
"""Mutanti di M5 (docs/M5.md sez. 7), fuori dall'albero.

  senza_nfc      salta la normalizzazione: rosso su V2 e V3;
  prima_coppia   fonde la prima coppia, non la piu' prioritaria: rosso su V3;
  spazio_finale  l'ultimo spazio non resta alla parola: rosso su V3;
  posizioni_nfc  posizioni contate sul testo normalizzato: rosso su V5.

Uso: python strumenti/crea_mutanti_m5.py DIR
"""

import shutil
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent

MUTANTI = [
    ("senza_nfc",
     [("        if (push_scomposto(&s, c, p, p + (size_t)k) != 0) {",
       "        if ((c == UINT32_MAX ? push_scomposto(&s, c, p, p + (size_t)k)\n"
       "                             : segni_push(&s, c, p, p + (size_t)k)) != 0) {"),
      ("    if (nfc(&s) != 0) {\n        goto memoria;\n    }\n",
       "    if (p > a && nfc(&s) != 0) { /* MUTANTE senza_nfc */\n"
       "        goto memoria;\n    }\n")]),
    ("prima_coppia",
     [("    return a->rango != b->rango ? a->rango < b->rango : a->pos < b->pos;",
       "    return a->pos < b->pos; /* MUTANTE prima_coppia */")]),
    ("spazio_finale",
     [("    if (j < n && j - i > 1u) {\n        return j - 1u;\n    }\n",
       "    /* MUTANTE spazio_finale */\n")]),
    ("posizioni_nfc",
     [("    classi = (unsigned char *)malloc(s.n + 1u);\n",
       "    for (i = 0, p = da; i < s.n; i++) { /* MUTANTE posizioni_nfc */\n"
       "        unsigned char u[4];\n"
       "        s.v[i].da = p;\n"
       "        p += scrivi_utf8(u, s.v[i].c);\n"
       "        s.v[i].a = p;\n"
       "    }\n"
       "    classi = (unsigned char *)malloc(s.n + 1u);\n"),
      # il testo NFC puo' essere piu' lungo: non si legge oltre la fine
      ("g->a - g->da == len &&\n", "g->a - g->da == len && g->a <= a &&\n")]),
]


def main():
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    originale = (RADICE / "src/tokenizer.c").read_text(encoding="utf-8")
    for nome, cambi in MUTANTI:
        testo = originale
        for vecchio, nuovo in cambi:
            if testo.count(vecchio) != 1:
                print("ERRORE: ancora di '%s' non unica in tokenizer.c" % nome)
                return 1
            testo = testo.replace(vecchio, nuovo)
        d = Path(sys.argv[1]) / nome
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(RADICE / "src", d / "src")
        shutil.copytree(RADICE / "prove", d / "prove")
        (d / "src/tokenizer.c").write_text(testo, encoding="utf-8")
        print("mutante %s creato" % nome)
    return 0


if __name__ == "__main__":
    sys.exit(main())
