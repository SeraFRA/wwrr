#!/usr/bin/env python3
"""Misura S3 di wwrr (docs/M3.md, meccanica preregistrata in sez. 2):
tok/s del decoding del nostro motore contro llama.cpp b13721 `-t 1`
sugli stessi 8 prompt, stessa macchina, stessa sessione.

Legge le righe «S3PROMPT» dall'output del banco M3 (prove/prova_decode.c,
run canonico di prove/gate_m3.sh) e lancia llama-cli per ciascuno degli
8 prompt in FORMA TESTUALE (llama.cpp tokenizza da se'; il nostro motore
parte dagli input_ids di riferimento — disparita' dichiarata in
docs/M3.md):

    llama-cli -m <gguf> -t 1 -n N --ignore-eos --top-k 1 -co off -p "<testo>"

  - `-t 1`: parita' di perimetro single-thread (DESIGN sez. b);
  - `--top-k 1`: campionamento greedy equivalente ad argmax;
  - `--ignore-eos`: parita' con la nostra politica «esattamente N token»;
  - `-co off`: niente colori, parsing pulito;
  - processo fresco per prompt; il load del modello e' escluso dai tempi
    stampati da llama.cpp (dichiarato).

Dal output di llama.cpp si parsano le fasi «prompt eval» ed «eval»
(tempi ms, token/runs, tok/s stampati da llama.cpp stesso; il formato esatto
trovato viene registrato nell'estratto). Confronto PRIMARIO
preregistrato: tok/s fase di decoding nostra (N / t_decode) vs tok/s fase
«eval» di llama.cpp; rapporto per prompt e MEDIANO dei rapporti; verdetto
sul mediano >= 20% (soglia APPROVATA in DESIGN, intoccabile). Secondario
informativo: tok/s di prefill ed end-to-end di entrambe le parti.

Scrive l'estratto committato --out (default prove/estratto_s3.tsv): la
tabella in docs/M3.md si COPIA da li', non si scrive a mano (un numero
scritto a mano e' un derivato senza gate). Gli output grezzi di
llama-cli vanno in /c/tmp/wwrr-m3-llama-raw/ (non committati).

EXIT 0 se mediana >= 20%; EXIT 1 se sotto soglia (SCONFITTA: l'estratto
si scrive in OGNI caso, publication obbligatoria); EXIT 2 per errori di
misura o parsing (nessun numero inventato).

STATO (dichiarato, docs/M3.md): strumento pronto ma NON ancora validato
contro l'output reale di llama-cli b13721 (la regex delle fasi e' scritta
sui formati noti; la validazione fa parte della prima esecuzione S3
autorizzata — se il parsing fallisce lo strumento esce 2 ad alta voce,
nessun numero inventato).

Uso: python strumenti/misura_s3.py --banco /c/tmp/wwrr-m3-banco.txt \
         --gguf /percorso/modello.gguf [--out prove/estratto_s3.tsv]
"""

import argparse
import re
import statistics
import subprocess
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent
SOGLIA = 0.20  # APPROVATA in docs/DESIGN.md sez. b: intoccabile
RAW_DIR = Path("/c/tmp/wwrr-m3-llama-raw")

RE_S3PROMPT = re.compile(
    r"^S3PROMPT\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s*$")
# formati llama.cpp possibili (si registra quale e' stato trovato):
#   "prompt eval time =   123.45 ms /    21 tokens (  170.12 tokens per second)"
#   "eval time       =   5678.90 ms /    31 runs   (   183.21 tokens per second)"
RE_FASE = re.compile(
    r"(prompt eval time|eval time|total time)\s*=\s*([\d.]+)\s*ms\s*/\s*"
    r"(\d+)\s*(tokens|runs)\s*\(\s*([\d.]+)\s*tokens per second\)")


def fail2(msg):
    """Errore di misura/parsing: EXIT 2 (nessun numero inventato)."""
    print(msg, file=sys.stderr)
    sys.exit(2)


def parse_banco(path):
    """Righe S3PROMPT -> lista di dict per prompt (indice, n_ids, tempi)."""
    righe = []
    for linea in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = RE_S3PROMPT.match(linea.strip())
        if m:
            righe.append({
                "idx": int(m.group(1)),
                "n_ids": int(m.group(2)),
                "t_prefill": float(m.group(3)),
                "t_decode": float(m.group(4)),
                "n_tokens": int(m.group(5)),
                "match": int(m.group(6)),
            })
    if not righe:
        fail2("ERRORE: nessuna riga S3PROMPT in %s" % path)
    righe.sort(key=lambda r: r["idx"])
    return righe


def run_llama(llama, gguf, testo, n_tokens, idx):
    """Lancia llama-cli su un prompt; ritorna (fasi parsate, output grezzo)."""
    cmd = [str(llama), "-m", str(gguf), "-t", "1", "-n", str(n_tokens),
           "--ignore-eos", "--top-k", "1", "-co", "off", "-p", testo]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          input="", timeout=1800)
    grezzo = proc.stdout + proc.stderr
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / ("prompt%d.txt" % idx)).write_text(grezzo, encoding="utf-8")
    fasi = {}
    for m in RE_FASE.finditer(grezzo):
        fasi[m.group(1)] = {
            "ms": float(m.group(2)),
            "n": int(m.group(3)),
            "unita": m.group(4),
            "tok_s_stampato": float(m.group(5)),
        }
    if proc.returncode != 0:
        fail2("ERRORE: llama-cli EXIT=%d sul prompt %d (output grezzo in %s)"
              % (proc.returncode, idx, RAW_DIR))
    if "prompt eval time" not in fasi or "eval time" not in fasi:
        fail2("ERRORE: parsing delle fasi llama.cpp fallito sul prompt %d "
              "(output grezzo in %s): nessun numero inventato" % (idx, RAW_DIR))
    return fasi, grezzo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True, help="output del banco M3 (righe S3PROMPT)")
    ap.add_argument("--gguf", required=True, help="modello GGUF per la baseline")
    ap.add_argument("--llama", default=str(RADICE / "tools/llama.cpp/llama-cli.exe"))
    ap.add_argument("--prompts", default=str(RADICE / "fixture/prompts.json"))
    ap.add_argument("--out", default=str(RADICE / "prove/estratto_s3.tsv"))
    args = ap.parse_args()

    import json
    prompts_doc = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    testi = prompts_doc["prompt"]

    nostre = parse_banco(args.banco)
    if len(nostre) != len(testi):
        fail2("ERRORE: banco ha %d prompt, prompts.json ne ha %d"
              % (len(nostre), len(testi)))

    righe = []
    for i, (nostro, testo) in enumerate(zip(nostre, testi)):
        if nostro["idx"] != i:
            fail2("ERRORE: indice S3PROMPT non sequenziale (%d != %d)"
                  % (nostro["idx"], i))
        n = nostro["n_tokens"]
        fasi, _ = run_llama(args.llama, args.gguf, testo, n, i)
        pe, ev = fasi["prompt eval time"], fasi["eval time"]

        ns_tok_s = n / nostro["t_decode"] if nostro["t_decode"] > 0 else 0.0
        ns_pre_tok_s = (nostro["n_ids"] / nostro["t_prefill"]
                        if nostro["t_prefill"] > 0 else 0.0)
        # tok/s fase eval di llama.cpp: quello stampato da llama.cpp stesso
        # (si registra anche il ricalcolo dai ms/token grezzi, per controllo)
        ll_tok_s = ev["tok_s_stampato"]
        ll_tok_s_ricalc = (ev["n"] / (ev["ms"] / 1000.0)) if ev["ms"] > 0 else 0.0
        ll_pre_tok_s = pe["tok_s_stampato"]
        rapporto = ns_tok_s / ll_tok_s if ll_tok_s > 0 else 0.0
        nostre_e2e = ((nostro["n_ids"] + n) /
                      (nostro["t_prefill"] + nostro["t_decode"])
                      if (nostro["t_prefill"] + nostro["t_decode"]) > 0 else 0.0)
        righe.append({
            "idx": i, "testo": testo, "n_ids": nostro["n_ids"], "n": n,
            "match": nostro["match"],
            "t_prefill": nostro["t_prefill"], "t_decode": nostro["t_decode"],
            "ns_tok_s": ns_tok_s, "ns_pre_tok_s": ns_pre_tok_s,
            "ns_e2e": nostre_e2e,
            "ll_n_prompt": pe["n"], "ll_prompt_ms": pe["ms"],
            "ll_pre_tok_s": ll_pre_tok_s,
            "ll_eval_n": ev["n"], "ll_eval_unita": ev["unita"],
            "ll_eval_ms": ev["ms"], "ll_tok_s": ll_tok_s,
            "ll_tok_s_ricalc": ll_tok_s_ricalc,
            "rapporto": rapporto,
        })
        print("prompt %d: nostri %.3f tok/s decode vs llama.cpp %.3f tok/s eval "
              "-> rapporto %.4f" % (i + 1, ns_tok_s, ll_tok_s, rapporto), flush=True)

    rapporti = [r["rapporto"] for r in righe]
    mediana = statistics.median(rapporti)
    verde = mediana >= SOGLIA

    # estratto committato (TSV): la tabella di docs/M3.md si copia da qui
    intest = ("prompt\tseq_in\tn_tokens\tmatch\tt_prefill_s\tt_decode_s\t"
              "nostri_tok_s_decode\tnostri_tok_s_prefill\tnostri_tok_s_e2e\t"
              "llama_n_prompt\tllama_prompt_ms\tllama_tok_s_prefill\t"
              "llama_eval_n\tllama_eval_unita\tllama_eval_ms\tllama_tok_s_eval\t"
              "llama_tok_s_eval_ricalc\trapporto_decode")
    linee = [intest]
    for r in righe:
        linee.append(
            "%d\t%d\t%d\t%d\t%.6f\t%.6f\t%.4f\t%.4f\t%.4f\t%d\t%.2f\t%.4f\t"
            "%d\t%s\t%.2f\t%.4f\t%.4f\t%.6f"
            % (r["idx"] + 1, r["n_ids"], r["n"], r["match"], r["t_prefill"],
               r["t_decode"], r["ns_tok_s"], r["ns_pre_tok_s"], r["ns_e2e"],
               r["ll_n_prompt"], r["ll_prompt_ms"], r["ll_pre_tok_s"],
               r["ll_eval_n"], r["ll_eval_unita"], r["ll_eval_ms"],
               r["ll_tok_s"], r["ll_tok_s_ricalc"], r["rapporto"]))
    linee.append("MEDIA\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t%.6f"
                 % (sum(rapporti) / len(rapporti)))
    linee.append("MEDIANA\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t%.6f" % mediana)
    linee.append("SOGLIA\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t%.2f" % SOGLIA)
    linee.append("VERDETTO\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t%s"
                 % ("VERDE" if verde else "ROSSO (sconfitta pubblicata)"))
    Path(args.out).write_text("\n".join(linee) + "\n", encoding="utf-8")

    print("")
    print("== tabella S3 (estratto: %s) ==" % args.out)
    print("prompt | nostri tok/s decode | llama.cpp tok/s eval | rapporto")
    for r in righe:
        print("  %d     | %12.3f          | %12.3f           | %.4f"
              % (r["idx"] + 1, r["ns_tok_s"], r["ll_tok_s"], r["rapporto"]))
    print("mediana dei rapporti: %.4f (soglia >= %.2f)" % (mediana, SOGLIA))
    print("verdetto S3: %s" % ("VERDE" if verde else "ROSSO — SCONFITTA "
          "pubblicata con il numero vero (publication obbligatoria)"))
    return 0 if verde else 1


if __name__ == "__main__":
    sys.exit(main())
