#!/usr/bin/env python3
"""Crea i mutanti SORGENTE del gate M3 di wwrr FUORI dall'albero
(default /c/tmp/wwrr-m3-mutanti).

Ogni mutante e' una copia di src/ + prove/ con UNA sola patch mirata
(a src/forward.c o src/decode.c). Regole (lezione del post-mortem M1,
registro didattico/post-mortem.md):
  - replacement ESATTO con asserzione che l'ancora occorra UNA sola volta
    (mai replace globali alla cieca: un rosso per il motivo sbagliato non
    prova il cammino dichiarato);
  - stampa del diff unified dell'hunk, confinato, per il record;
  - i pesi (988 MB) e la fixture NON si copiano: il runner prove/gate_m3.sh
    li passa per percorso relativo dalla radice del repo vero.

Mutanti (preregistrati in docs/M3.md sez. 3; ognuno deve far scattare
[M3.1] ROSSO con EXIT != 0 per il motivo dichiarato):
  1. rope_pos_sbagliata   — in fw_forward_cached le tavole RoPE si
                            calcolano sulle posizioni LOCALI (0..seq-1)
                            invece che assolute (pos0..pos0+seq-1):
                            prefill indistinguibile ([M3.2] verde, token
                            indice 0 sempre corretto), divergenza dal
                            decoding;
  2. cache_v_non_scritta  — le V si scrivono in cache solo quando
                            pos0==0 (prefill): in decoding restano a zero
                            (cache azzerata all'init) → l'attention legge
                            V nulle per le posizioni generate;
  3. cache_non_azzerata   — in dec_greedy manca l'azzeramento di c->len
                            all'ingresso: prompt 1 verde, dal secondo
                            prompt l'attention vede i K/V precedenti.

Uso:  python strumenti/crea_mutanti_m3.py [DIR]
"""

import difflib
import shutil
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent

MUTANTI = [
    (
        "rope_pos_sbagliata",
        "src/forward.c",
        "tavole RoPE su posizioni locali invece che assolute in fw_forward_cached",
        "    rope_tabelle_da(cfg, pos0, seq, cos_t, sin_t);",
        "    rope_tabelle_da(cfg, 0u, seq, cos_t, sin_t); /* MUTANTE rope_pos_sbagliata: posizioni locali invece che assolute */",
    ),
    (
        "cache_v_non_scritta",
        "src/forward.c",
        "le V si scrivono in cache solo in prefill (pos0==0); in decoding restano a zero",
        "        matmul_bf16_seq(L->v_w, L->v_b, KVD, H, xnorm, seq, vc, m->scratch, acc);",
        """        if (pos0 == 0u) {
            matmul_bf16_seq(L->v_w, L->v_b, KVD, H, xnorm, seq, vc, m->scratch, acc);
        }
        /* MUTANTE cache_v_non_scritta: le V si scrivono in cache solo in
         * prefill; in decoding le posizioni generate restano a zero */""",
    ),
    (
        "cache_non_azzerata",
        "src/decode.c",
        "manca l'azzeramento di c->len all'ingresso di dec_greedy",
        """    /* INVARIANTE atomica: ogni generazione riparte da cache vuota.
     * Lo stato si invalida qui, in un solo punto, prima di qualsiasi
     * lavoro (morte atomica). */
    c->len = 0u;""",
        """    /* MUTANTE cache_non_azzerata: manca l'azzeramento di c->len
     * all'ingresso — la generazione eredita lo stato della precedente */""",
    ),
]


def main() -> int:
    dest = Path(sys.argv[1] if len(sys.argv) > 1 else "/c/tmp/wwrr-m3-mutanti")

    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    for nome, file_rel, descrizione, old, new in MUTANTI:
        sorgente = RADICE / file_rel
        originale = sorgente.read_text(encoding="utf-8")
        n = originale.count(old)
        if n != 1:
            print("ERRORE: in %s l'ancora di '%s' occorrono %d volte (attesa 1): %r"
                  % (file_rel, nome, n, old[:60]))
            return 1
        mutato = originale.replace(old, new, 1)
        # il diff deve essere confinato all'hunk dichiarato
        diff = list(difflib.unified_diff(
            originale.splitlines(), mutato.splitlines(), lineterm="", n=1))
        cambiate = [l for l in diff if l.startswith(("+", "-"))
                    and not l.startswith(("+++", "---"))]
        if len(cambiate) > 24:
            print("ERRORE: mutante '%s': diff non confinato (%d righe)"
                  % (nome, len(cambiate)))
            return 1

        d = dest / nome
        shutil.copytree(RADICE / "src", d / "src")
        shutil.copytree(RADICE / "prove", d / "prove")
        (d / file_rel).write_text(mutato, encoding="utf-8", newline="\r\n")
        (d / "DESCRIZIONE.txt").write_text(
            "Mutante M3: %s\nFile: %s\n%s\n" % (nome, file_rel, descrizione),
            encoding="utf-8")
        print("mutante %-20s %s (%s)" % (nome, descrizione, file_rel))
        for l in diff:
            print("    " + l)

    print("mutanti creati in", dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
