#!/usr/bin/env python3
"""Mutanti di M6 (docs/M6.md sez. 5), fuori dall'albero.

  turno_aperto     la risposta non si chiude prima del turno dopo: rosso su
                   C4 e C5;
  penalita_monca   la penalita' ignora i messaggi: rosso su C4;
  speciali_accesi  i token speciali valgono anche nei messaggi: rosso su C2;
  turno_da_capo    la cache si svuota a ogni turno: rosso su C4 e C5.

Uso: python strumenti/crea_mutanti_m6.py DIR
"""

import shutil
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent

MUTANTI = [
    ("turno_aperto",
     "    return h->aperto ? fisso(h, \"<|im_end|>\\n\", l, err, errcap) : 0;",
     "    return h->aperto ? fisso(h, \"\", l, err, errcap) : 0; /* MUTANTE */"),
    ("penalita_monca",
     "        h->storia[h->n++] = l->id[i];\n        h->visto[l->id[i]] = 1u;",
     "        h->storia[h->n++] = l->id[i]; /* MUTANTE penalita_monca */"),
    ("speciali_accesi",
     "tok_codifica(h->t, b, nr + 1u + len, 0u, l, err, errcap)",
     "tok_codifica(h->t, b, nr + 1u + len, TOK_SPECIALI, l, err, errcap)"),
    ("turno_da_capo",
     "    esito->letti = h->n - h->c.len;\n",
     "    esito->letti = l.n; /* MUTANTE turno_da_capo */\n"
     "    h->c.len = 0u;\n"),
]


def main():
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    originale = (RADICE / "src/chat.c").read_text(encoding="utf-8")
    for nome, vecchio, nuovo in MUTANTI:
        if originale.count(vecchio) != 1:
            print("ERRORE: ancora di '%s' non unica in src/chat.c" % nome)
            return 1
        testo = originale.replace(vecchio, nuovo)
        if nome == "turno_da_capo":
            # si legge solo il messaggio nuovo, ma con la memoria svuotata
            testo = testo.replace("h->storia + h->c.len, esito->letti",
                                  "h->storia + h->n - l.n, esito->letti")
        d = Path(sys.argv[1]) / nome
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(RADICE / "src", d / "src")
        shutil.copytree(RADICE / "prove", d / "prove")
        (d / "src/chat.c").write_text(testo, encoding="utf-8")
        print("mutante %s creato" % nome)
    return 0


if __name__ == "__main__":
    sys.exit(main())
