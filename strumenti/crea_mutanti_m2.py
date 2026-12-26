#!/usr/bin/env python3
"""Crea i mutanti SORGENTE del gate S2 di wwrr FUORI dall'albero
(default /c/tmp/wwrr-m2-mutanti).

Ogni mutante e' una copia di src/ + prove/ con UNA sola patch mirata a
src/forward.c. Regole (lezione del post-mortem M1, registro
didattica/post-mortem.md):
  - replacement ESATTO con asserzione che l'ancora occorra UNA sola volta
    (mai replace globali alla cieca: un rosso per il motivo sbagliato non
    prova il cammino dichiarato);
  - le ancore si applicano alla sola regione M2 del file (prima del
    banner della sezione M3): in M3 fw_forward_cached ripete alcune righe
    di fw_forward (stessa numerica voluta) e un'ancora non scopata
    diventerebbe ambigua — bug visto in M3, registrato in
    didattica/post-mortem.md;
  - stampa del diff unified dell'hunk, confinato, per il record;
  - i pesi (988 MB) e la fixture NON si copiano: il runner prove/gate_s2.sh
    li passa per percorso assoluto dal repo vero.

Mutanti (ogni uno deve far scattare S2 ROSSO con EXIT != 0):
  1. rope_assente        — la rotazione RoPE e' un no-op (rope_applica_coppia
                           svuotata): attention senza pozizioni;
  2. residual_mancante  — manca il residual post-attention (3e);
  3. bf16_approssimato  — conversione BF16->fp32 con mantissa troncata
                           (mask 0xFFF0: 3 bit su 7): calibrazione con
                           strumenti/sonda_m2.py = top-1 sbagliato su 3/8
                           prompt e delta_max ~2,0 (rosso robusto).

Uso:  python strumenti/crea_mutanti_m2.py [DIR]
"""

import difflib
import shutil
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent
SRC_FWD = RADICE / "src" / "forward.c"

# Banner della sezione M3 in src/forward.c: le ancore dei mutanti M2 si
# applicano solo alla regione PRIMA di questo marker (in M3
# fw_forward_cached ripete alcune righe di fw_forward — stessa numerica
# voluta — e un'ancora non ambito diventerebbe ambigua: bug visto in M3,
# registrato in didattica/post-mortem.md).
MARKER_M3 = "M3 — KV cache fp32"

MUTANTI = [
    (
        "rope_assente",
        "la rotazione RoPE e' un no-op (rope_applica_coppia svuotata)",
        """{
    size_t half = head_dim / 2u;
    size_t i;
    for (i = 0; i < half; i++) {
        float c = cos_t[i];
        float s = sin_t[i];
        float a = vec[i];
        float b = vec[half + i];
        vec[i] = a * c - b * s;
        vec[half + i] = b * c + a * s;
    }
}""",
        """{
    /* MUTANTE rope_assente: la rotazione RoPE e' un no-op */
    (void)vec;
    (void)cos_t;
    (void)sin_t;
    (void)head_dim;
}""",
    ),
    (
        "residual_mancante",
        "manca il residual post-attention (blocco 3e)",
        """        matmul_bf16_seq(L->o_w, NULL, H, QD, attn, seq, proj, m->scratch, acc);
        add_inplace(x, proj, seq * H);""",
        """        matmul_bf16_seq(L->o_w, NULL, H, QD, attn, seq, proj, m->scratch, acc);
        /* MUTANTE residual_mancante: manca il residual post-attention */""",
    ),
    (
        "bf16_approssimato",
        "conversione BF16->fp32 con mantissa troncata (mask 0xFFF0, 3 bit su 7)",
        "    uint32_t u = (uint32_t)b << 16;",
        "    uint32_t u = (uint32_t)(b & 0xFFF0u) << 16; /* MUTANTE bf16_approssimato */",
    ),
]


def main() -> int:
    dest = Path(sys.argv[1] if len(sys.argv) > 1 else "/c/tmp/wwrr-m2-mutanti")
    originale = SRC_FWD.read_text(encoding="utf-8")

    pos = originale.find(MARKER_M3)
    if pos < 0:
        print("ERRORE: marker della sezione M3 (%r) non trovato in src/forward.c"
              % MARKER_M3)
        return 1
    regione_m2, regione_m3 = originale[:pos], originale[pos:]

    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    for nome, descrizione, old, new in MUTANTI:
        n = regione_m2.count(old)
        if n != 1:
            print("ERRORE: nella regione M2 di forward.c l'ancora di '%s' "
                  "occorrono %d volte (attesa 1): %r"
                  % (nome, n, old[:60]))
            return 1
        mutato = regione_m2.replace(old, new, 1) + regione_m3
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
        (d / "src" / "forward.c").write_text(mutato, encoding="utf-8",
                                             newline="\r\n")
        (d / "DESCRIZIONE.txt").write_text(
            "Mutante S2: %s\n%s\n" % (nome, descrizione), encoding="utf-8")
        print("mutante %-20s %s" % (nome, descrizione))
        for l in diff:
            print("    " + l)

    print("mutanti creati in", dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
