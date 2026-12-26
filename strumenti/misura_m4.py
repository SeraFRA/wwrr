#!/usr/bin/env python3
"""Misura e verifica di M4 (docs/M4.md sez. 4-5): soglie V3 e V4.

  misura:    python strumenti/misura_m4.py --m3 EXE --m4 EXE --gguf FILE
             tre giri, alternando M3, M4 e llama.cpp; scrive
             prove/estratto_m4.tsv e la tabella dentro docs/M4.md.
  verifica:  python strumenti/misura_m4.py --verifica
             ricalcola tutto dall'estratto e lo confronta con docs/M4.md.

Per ogni prompt vale la mediana dei tre giri; il verdetto e' sulla mediana
dei rapporti degli 8 prompt. tok/s nostri = N / t_decode; tok/s llama.cpp =
quelli della sua fase «eval» (N-1 forward): ~3% a nostro favore, come in M3.

EXIT 0 verde; 1 soglia fallita, token diversi o documento non allineato;
2 errore di misura; 3 misura non conclusiva (giri troppo diversi).
"""

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import misura_s3

RADICE = Path(__file__).resolve().parent.parent
ESTRATTO = RADICE / "prove/estratto_m4.tsv"
DOC = RADICE / "docs/M4.md"
INIZIO = "<!-- tabella M4: generata da strumenti/misura_m4.py -->"
FINE = "<!-- fine tabella M4 -->"
MOTORI = ("m3", "m4", "llama")
GIRI = 3
N_PROMPT = 8
N_TOKEN = 32
# soglie APPROVATE in docs/M4.md sez. 4 e 5: non si ritoccano
V3_MINIMO = 2.0
V4_MINIMO = 0.40
ESCURSIONE_MAX = 1.25


def giro_nostro(exe):
    """Un giro del banco M3 con l'eseguibile dato: [(tok/s, token uguali)]."""
    p = subprocess.run(
        [str(exe), "weights/config.json", "weights/model.safetensors",
         "fixture/generazione_riferimento.json"],
        cwd=RADICE, capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=1800)
    if p.returncode not in (0, 1):
        misura_s3.fail2("ERRORE: %s EXIT=%d\n%s"
                        % (exe, p.returncode, p.stderr))
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "banco.txt"
        f.write_text(p.stdout, encoding="utf-8")
        righe = misura_s3.parse_banco(f)
    return [(r["n_tokens"] / r["t_decode"], r["match"]) for r in righe]


def misura(args):
    testi = json.loads((RADICE / "fixture/prompts.json")
                       .read_text(encoding="utf-8"))["prompt"]
    misura_s3.RAW_DIR = Path(tempfile.gettempdir()) / "wwrr-m4-llama-raw"
    righe = ["giro\tmotore\tprompt\ttok_s\ttoken_uguali"]
    for giro in range(1, GIRI + 1):
        for motore in MOTORI:
            if motore == "llama":
                esiti = []
                for i, testo in enumerate(testi):
                    fasi, _ = misura_s3.run_llama(args.llama, args.gguf,
                                                  testo, N_TOKEN, i)
                    esiti.append((fasi["eval_tok_s"], "-"))
            else:
                esiti = giro_nostro(args.m3 if motore == "m3" else args.m4)
            for i, (tok_s, uguali) in enumerate(esiti):
                righe.append("%d\t%s\t%d\t%.4f\t%s"
                             % (giro, motore, i + 1, tok_s, uguali))
            print("giro %d %-5s mediana %.2f tok/s"
                  % (giro, motore, statistics.median(e[0] for e in esiti)),
                  flush=True)
    ESTRATTO.write_text("\n".join(righe) + "\n", encoding="utf-8",
                        newline="\n")


def leggi_estratto():
    """{motore: {prompt: [tok/s per giro]}} e se i token sono tutti uguali."""
    dati = {m: {p: [] for p in range(1, N_PROMPT + 1)} for m in MOTORI}
    uguali = True
    for linea in ESTRATTO.read_text(encoding="utf-8").splitlines()[1:]:
        _, motore, prompt, tok_s, match = linea.split("\t")
        dati[motore][int(prompt)].append(float(tok_s))
        if motore != "llama" and int(match) != N_TOKEN:
            uguali = False
    for m in MOTORI:
        for p, v in dati[m].items():
            if len(v) != GIRI:
                misura_s3.fail2("ERRORE: estratto incompleto (%s, prompt %d)"
                                % (m, p))
    return dati, uguali


def calcola():
    """Ritorna (testo della tabella, codice di uscita)."""
    dati, uguali = leggi_estratto()
    med = {m: {p: statistics.median(v) for p, v in dati[m].items()}
           for m in MOTORI}
    escursioni = {}
    for m in MOTORI:
        per_giro = [statistics.median(dati[m][p][g] for p in dati[m])
                    for g in range(GIRI)]
        escursioni[m] = max(per_giro) / min(per_giro)
    prompt = range(1, N_PROMPT + 1)
    v3 = statistics.median(med["m4"][p] / med["m3"][p] for p in prompt)
    v4 = statistics.median(med["m4"][p] / med["llama"][p] for p in prompt)

    if not uguali:
        esito, rc = "ROSSO: token diversi dal riferimento", 1
    elif max(escursioni.values()) > ESCURSIONE_MAX:
        esito, rc = "NON CONCLUSIVO: giri troppo diversi, si ripete", 3
    elif v3 < V3_MINIMO or v4 < V4_MINIMO:
        esito, rc = "ROSSO: sconfitta pubblicata", 1
    else:
        esito, rc = "VERDE", 0

    t = ["| # | M3 tok/s | M4 tok/s | llama.cpp tok/s | M4/M3 | M4/llama.cpp |",
         "|---|---|---|---|---|---|"]
    for p in prompt:
        a, b, c = med["m3"][p], med["m4"][p], med["llama"][p]
        t.append("| %d | %.2f | %.2f | %.2f | %.2f | %.1f%% |"
                 % (p, a, b, c, b / a, 100 * b / c))
    t += ["",
          "- V3, M4/M3 mediano: **%.2f** (soglia %.1f)" % (v3, V3_MINIMO),
          "- V4, M4/llama.cpp mediano: **%.1f%%** (soglia %.0f%%)"
          % (100 * v4, 100 * V4_MINIMO),
          "- Escursione fra i giri: M3 %.2f, M4 %.2f, llama.cpp %.2f "
          "(massimo %.2f)" % (*(escursioni[m] for m in MOTORI),
                              ESCURSIONE_MAX),
          "- Esito: **%s**" % esito]
    return "\n".join(t), rc


def spezza_doc():
    testo = DOC.read_text(encoding="utf-8")
    if testo.count(INIZIO) != 1 or testo.count(FINE) != 1:
        misura_s3.fail2("ERRORE: marcatori della tabella assenti in docs/M4.md")
    prima, resto = testo.split(INIZIO)
    dentro, dopo = resto.split(FINE)
    return prima, dentro.strip(), dopo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verifica", action="store_true")
    ap.add_argument("--m3")
    ap.add_argument("--m4")
    ap.add_argument("--gguf")
    ap.add_argument("--llama", default=str(
        RADICE / "tools/llama.cpp/llama-completion.exe"))
    args = ap.parse_args()

    prima, dentro, dopo = spezza_doc()
    if not args.verifica:
        if not (args.m3 and args.m4 and args.gguf):
            ap.error("servono --m3, --m4 e --gguf (oppure --verifica)")
        misura(args)
    tabella, rc = calcola()
    print(tabella)
    if args.verifica:
        if dentro != tabella:
            print("ROSSO: docs/M4.md non corrisponde all'estratto")
            return 1
        print("docs/M4.md corrisponde all'estratto")
    else:
        DOC.write_text(prima + INIZIO + "\n" + tabella + "\n" + FINE + dopo,
                       encoding="utf-8", newline="\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
