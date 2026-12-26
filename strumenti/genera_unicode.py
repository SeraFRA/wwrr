#!/usr/bin/env python3
"""Genera src/unicode_tab.h: le tabelle Unicode del tokenizer (docs/M5.md).

Le tabelle si ricavano dalla libreria di RIFERIMENTO (tokenizers), non da una
versione di Unicode scelta da noi, perche' il riferimento ne usa due: per
lettere e numeri una recente, per la normalizzazione NFC una piu' vecchia, che
non conosce la classe dei segni aggiunti dopo. Con le tabelle ufficiali di una
versione sola i token verrebbero diversi.

Python fornisce i candidati (classi combinanti e scomposizioni); ogni voce
entra solo se il riferimento la conferma, e alla fine tutto si ricontrolla.

Uso: python strumenti/genera_unicode.py     (serve tokenizers 0.23.x)
"""

import sys
import unicodedata
from pathlib import Path

import tokenizers
from tokenizers import Regex, normalizers

USCITA = Path(__file__).resolve().parent.parent / "src/unicode_tab.h"
NFC = normalizers.NFC().normalize_str
NFD = normalizers.NFD().normalize_str
TUTTI = [c for c in range(0x110000) if not 0xD800 <= c < 0xE000]


def classe(regex):
    """Codici che il riferimento mette nella classe `regex`."""
    segna = normalizers.Replace(Regex(regex), "\x01").normalize_str
    dentro = []
    for i in range(0, len(TUTTI), 20000):
        blocco = TUTTI[i:i + 20000]
        esito = segna("".join("," + chr(c) for c in blocco))
        assert len(esito) == 2 * len(blocco)
        dentro += [c for c, x in zip(blocco, esito[1::2])
                   if x == "\x01" and c != 1]
    return dentro


def intervalli(codici):
    r = []
    for c in codici:
        if r and r[-1][1] == c - 1:
            r[-1][1] = c
        else:
            r.append([c, c])
    return r


def classi_combinanti():
    """Classe combinante, ma solo dove il riferimento riordina davvero."""
    r = {}
    for c in TUTTI:
        k = unicodedata.combining(chr(c))
        if k:
            prova = ("a" + chr(c) + "\u0334" if k > 1
                     else "a\u0345" + chr(c))
            if NFC(prova) != prova:
                r[c] = k
    return r


def scomposizioni():
    """Scomposizioni canoniche a un passo, sillabe coreane escluse."""
    r = {}
    for c in TUTTI:
        d = unicodedata.decomposition(chr(c))
        if (d and d[0] != "<" and not 0xAC00 <= c < 0xD7A4
                and NFD(chr(c)) != chr(c)):
            p = [int(x, 16) for x in d.split()]
            r[c] = (p[0], p[1] if len(p) > 1 else 0)
    return r


def controlla(ccc, scomp, comp):
    """Ordini e composizioni ricalcolati e confrontati col riferimento."""
    for c, (a, b) in scomp.items():
        assert NFC(chr(c)) == unicodedata.normalize("NFC", chr(c)), hex(c)
        if (a, b) in comp:
            assert NFC(chr(a) + chr(b)) == chr(c), hex(c)
    uno = {}
    for c, k in ccc.items():
        uno.setdefault(k, c)
    for c, k in ccc.items():
        for k2, d in uno.items():
            if c in scomp or d in scomp:
                continue
            attesa = "\u4e00" + (chr(d) + chr(c) if k2 < k else chr(c) + chr(d))
            assert NFC("\u4e00" + chr(c) + chr(d)) == attesa, (hex(c), hex(d))


def main():
    lettere = intervalli(classe(r"\p{L}"))
    numeri = intervalli(classe(r"\p{N}"))
    spazi = intervalli(classe(r"\s"))
    ccc = classi_combinanti()
    scomp = scomposizioni()
    # composizione: solo dove il riferimento ricompone il carattere
    comp = {ab: c for c, ab in scomp.items() if ab[1] and NFC(chr(c)) == chr(c)}
    controlla(ccc, scomp, comp)

    righe = [
        "/* unicode_tab.h — GENERATO da strumenti/genera_unicode.py: non si",
        " * modifica a mano. Ricavato da tokenizers %s, il riferimento."
        % tokenizers.__version__,
        " * Lo controlla per intero il gate V2 (docs/M5.md). */",
        "", "#ifndef WWRR_UNICODE_TAB_H", "#define WWRR_UNICODE_TAB_H", "",
        "#include <stdint.h>", ""]

    def tabella(nome, larghezza, voci, nota):
        righe.append("/* %s */" % nota)
        righe.append("static const uint32_t %s[%d][%d] = {"
                     % (nome, len(voci), larghezza))
        testo = ["{%s}," % ",".join("0x%X" % x for x in v) for v in voci]
        linea = "   "
        for t in testo:
            if len(linea) + len(t) + 1 > 78:
                righe.append(linea)
                linea = "   "
            linea += " " + t
        righe.extend([linea, "};", ""])

    tabella("UT_LETTERE", 2, lettere, "intervalli \\p{L}, estremi compresi")
    tabella("UT_NUMERI", 2, numeri, "intervalli \\p{N}, estremi compresi")
    tabella("UT_SPAZI", 2, spazi, "intervalli \\s, estremi compresi")
    tabella("UT_CCC", 2, sorted(ccc.items()), "codice, classe combinante")
    tabella("UT_SCOMP", 3, sorted((c, a, b) for c, (a, b) in scomp.items()),
            "codice, primo pezzo, secondo pezzo (0 = nessuno)")
    tabella("UT_COMP", 3, sorted((a, b, c) for (a, b), c in comp.items()),
            "primo pezzo, secondo pezzo, codice composto")
    righe += ["#endif /* WWRR_UNICODE_TAB_H */", ""]
    USCITA.write_text("\n".join(righe), encoding="utf-8", newline="\n")
    print("lettere %d, numeri %d, spazi %d intervalli; ccc %d, scomp %d, comp %d"
          % (len(lettere), len(numeri), len(spazi), len(ccc), len(scomp),
             len(comp)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
