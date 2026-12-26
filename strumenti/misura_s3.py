#!/usr/bin/env python3
"""Misura S3 di wwrr (docs/M3.md, meccanica preregistrata in sez. 2):
tok/s del decoding del nostro motore contro **llama.cpp b13721 `-t 1`**
sugli stessi 8 prompt, stessa macchina, stessa sessione ravvicinata.

STRUMENTI E FLAG (corretti durante la validazione dichiarata pre-misura,
vedi sotto): si usa **llama-completion.exe** (frontend di raw completion
della STESSA release b13721, stesso backend ggml) con:

    llama-completion -m <gguf> -t 1 -n N --ignore-eos --top-k 1 \
        --perf --no-warmup -no-cnv -co off -p "<testo>"

  - `-t 1`: parita' di perimetro single-thread (DESIGN sez. b);
  - `--top-k 1`: campionamento greedy equivalente ad argmax (catena
    sampler: top-k 1 lascia un solo candidato; penalty di default a 0/1);
  - `--ignore-eos`: parita' con la nostra politica «esattamente N token»;
  - `-no-cnv`: **disattiva il conversation mode** — senza questo flag
    sia llama-cli sia llama-completion applica il chat template del GGUF
    avvolgendo il prompt (verificato: «List two primary colors.» da 5
    token ne diventa 13 con `<|im_start|>user\n...`; llama-cli non
    accetta `-no-cnv`, per questo si usa llama-completion). Con `-no-cnv`
    il prompt e' esattamente dei nostri token (verificato 8/8 con
    llama-tokenize);
  - `--perf`: stampa le righe dettagliate `common_perf_print` (tempi ms,
    token, t/s per fase) — senza, il CLI stampa solo la riga compatta
    «[ Prompt: X t/s | Generation: Y t/s ]»;
  - `--no-warmup`: parita' con il nostro run dichiarato cold (nessun
    warm-up); processo fresco per prompt, load del modello escluso dai
    tempi di fase stampati (riga «load time» separata);
  - `-co off`: niente colori; stdin chiuso (input="") per uscire puliti.

SEMANTICA DEI NUMERI STAMPATI (dichiarata): «prompt eval time = X ms /
P tokens (… Y tokens per second)» e' il prefill dei P token del prompt;
«eval time = X ms / R runs (… Y tokens per second)» e' la fase di
generazione: R = N−1 decode da un token per generare N token, e Y =
R / (eval time) — token VALUTATI al secondo (la nostra metrica
preregistrata e' N / t_decode, token EMESSI al secondo: asimmetria N vs
N−1 ~3% a N=32, dichiarata). «total time», «load time», «sampling time»
registrate come info.

Legge le righe «S3PROMPT» dall'output del banco M3 (prove/prova_decode.c,
run canonico di prove/gate_m3.sh) e lancia llama-completion per ciascuno
degli 8 prompt in FORMA TESTUALE. **Controllo di parita' automatico**: i
token di prompt processati da llama.cpp (P) vengono confrontati con i
nostri n_ids; ogni divergenza e' registrata ad alta voce nell'estratto
(la tokenizzazione e' stata verificata identica 8/8 in fase di
fattibilita').

Confronto PRIMARIO preregistrato: tok/s fase di decoding nostra
(N / t_decode) vs tok/s fase «eval» stampata da llama.cpp; rapporto per
prompt e MEDIANO dei rapporti; verdetto sul mediano >= 20% (soglia
APPROVATA in DESIGN, intoccabile). Secondario informativo: tok/s di
prefill ed end-to-end di entrambe le parti.

Scrive l'estratto committato --out (default prove/estratto_s3.tsv): la
tabella in docs/M3.md si COPIA da li', non si scrive a mano. Output
grezzi in /c/tmp/wwrr-m3-llama-raw/ (non committati).

EXIT 0 se mediana >= 20%; EXIT 1 se sotto soglia (SCONFITTA: l'estratto
si scrive in OGNI caso, publication obbligatoria); EXIT 2 per errori di
misura o parsing (nessun numero inventato).

STORIA DELLA VALIDAZIONE (dichiarata): la prima stesura parsava il
formato «prompt eval time = … tokens per second» di llama-cli e usava
llama-cli senza `-no-cnv`: la validazione pre-misura sulla build reale
b13721 ha mostrato (a) formato compatto senza dettagli senza `--perf -v`,
(b) chat template applicato di default (prompt avvolto, perimetro
sbagliato), (c) `-no-cnv` non accettato da llama-cli. Corretto in questo
commit prima della misura canonica; post-mortem in
didattica/post-mortem.md.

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
# path Windows esplicito: un path POSIX («/c/tmp/...») passato a Python
# Windows viene interpretato come radicato sul drive corrente (\c\tmp\...)
# — bug visto nel run canonico, registrato in didattica/post-mortem.md
RAW_DIR = Path("C:/tmp/wwrr-m3-llama-raw")

RE_S3PROMPT = re.compile(
    r"^S3PROMPT\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s*$")
# righe common_perf_print di llama-completion b13721 (prefisso di log
# «0.01.424.349 I common_perf_print: » tollerato dalla search non ancorata)
RE_PROMPT_EVAL = re.compile(
    r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens\s*"
    r"\(\s*([\d.]+) ms per token,\s*([\d.]+) tokens per second\)")
RE_EVAL = re.compile(
    r"eval time =\s*([\d.]+) ms /\s*(\d+) runs\s*"
    r"\(\s*([\d.]+) ms per token,\s*([\d.]+) tokens per second\)")
RE_TOTAL = re.compile(r"total time =\s*([\d.]+) ms /\s*(\d+) tokens")
RE_LOAD = re.compile(r"load time =\s*([\d.]+) ms")
RE_SAMPLING = re.compile(r"sampling time =\s*([\d.]+) ms")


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
    """Lancia llama-completion -no-cnv su un prompt; ritorna le fasi parsate."""
    cmd = [str(llama), "-m", str(gguf), "-t", "1", "-n", str(n_tokens),
           "--ignore-eos", "--top-k", "1", "--perf", "--no-warmup",
           "-no-cnv", "-co", "off", "-p", testo]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          input="", timeout=1800)
    grezzo = proc.stdout + proc.stderr
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / ("prompt%d.txt" % idx)).write_text(grezzo, encoding="utf-8")
    if proc.returncode != 0:
        fail2("ERRORE: llama-completion EXIT=%d sul prompt %d (output grezzo in %s)"
              % (proc.returncode, idx, RAW_DIR))

    def cerca(regex, nome):
        m = regex.search(grezzo)
        if not m:
            fail2("ERRORE: parsing di «%s» fallito sul prompt %d "
                  "(output grezzo in %s): nessun numero inventato"
                  % (nome, idx, RAW_DIR))
        return m

    pe = cerca(RE_PROMPT_EVAL, "prompt eval time")
    ev = cerca(RE_EVAL, "eval time")
    tot = cerca(RE_TOTAL, "total time")
    load = RE_LOAD.search(grezzo)
    samp = RE_SAMPLING.search(grezzo)
    fasi = {
        "prompt_ms": float(pe.group(1)),
        "prompt_tokens": int(pe.group(2)),
        "prompt_ms_per_token": float(pe.group(3)),
        "prompt_tok_s": float(pe.group(4)),
        "eval_ms": float(ev.group(1)),
        "eval_runs": int(ev.group(2)),
        "eval_ms_per_token": float(ev.group(3)),
        "eval_tok_s": float(ev.group(4)),
        "total_ms": float(tot.group(1)),
        "total_tokens": int(tot.group(2)),
        "load_ms": float(load.group(1)) if load else None,
        "sampling_ms": float(samp.group(1)) if samp else None,
    }
    return fasi, grezzo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", required=True, help="output del banco M3 (righe S3PROMPT)")
    ap.add_argument("--gguf", required=True, help="modello GGUF per la baseline")
    ap.add_argument("--llama", default=str(RADICE / "tools/llama.cpp/llama-completion.exe"))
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
    avvisi_parita = []
    for i, (nostro, testo) in enumerate(zip(nostre, testi)):
        if nostro["idx"] != i:
            fail2("ERRORE: indice S3PROMPT non sequenziale (%d != %d)"
                  % (nostro["idx"], i))
        n = nostro["n_tokens"]
        fasi, _ = run_llama(args.llama, args.gguf, testo, n, i)

        # controllo di parita' di tokenizzazione (dichiarato)
        if fasi["prompt_tokens"] != nostro["n_ids"]:
            avvisi_parita.append(
                "prompt %d: llama.cpp ha processato %d token di prompt, "
                "nostri input_ids sono %d" % (i + 1, fasi["prompt_tokens"],
                                               nostro["n_ids"]))

        ns_tok_s = n / nostro["t_decode"] if nostro["t_decode"] > 0 else 0.0
        ns_pre_tok_s = (nostro["n_ids"] / nostro["t_prefill"]
                        if nostro["t_prefill"] > 0 else 0.0)
        ll_tok_s = fasi["eval_tok_s"]  # stampato da llama.cpp: runs / eval_ms
        ll_tok_s_ricalc = (fasi["eval_runs"] / (fasi["eval_ms"] / 1000.0)
                           if fasi["eval_ms"] > 0 else 0.0)
        rapporto = ns_tok_s / ll_tok_s if ll_tok_s > 0 else 0.0
        nostre_e2e = ((nostro["n_ids"] + n) /
                      (nostro["t_prefill"] + nostro["t_decode"])
                      if (nostro["t_prefill"] + nostro["t_decode"]) > 0 else 0.0)
        ll_e2e = (fasi["total_tokens"] / (fasi["total_ms"] / 1000.0)
                  if fasi["total_ms"] > 0 else 0.0)
        righe.append({
            "idx": i, "testo": testo, "n_ids": nostro["n_ids"], "n": n,
            "match": nostro["match"],
            "t_prefill": nostro["t_prefill"], "t_decode": nostro["t_decode"],
            "ns_tok_s": ns_tok_s, "ns_pre_tok_s": ns_pre_tok_s,
            "ns_e2e": nostre_e2e,
            "ll_load_ms": fasi["load_ms"],
            "ll_prompt_tokens": fasi["prompt_tokens"],
            "ll_prompt_ms": fasi["prompt_ms"],
            "ll_prompt_tok_s": fasi["prompt_tok_s"],
            "ll_eval_runs": fasi["eval_runs"],
            "ll_eval_ms": fasi["eval_ms"],
            "ll_eval_tok_s": ll_tok_s,
            "ll_eval_tok_s_ricalc": ll_tok_s_ricalc,
            "ll_sampling_ms": fasi["sampling_ms"],
            "ll_total_ms": fasi["total_ms"],
            "ll_total_tokens": fasi["total_tokens"],
            "ll_e2e": ll_e2e,
            "rapporto": rapporto,
        })
        print("prompt %d: nostri %.3f tok/s decode vs llama.cpp %.3f tok/s eval "
              "-> rapporto %.4f (prompt tokens llama=%d nostri=%d)"
              % (i + 1, ns_tok_s, ll_tok_s, rapporto,
                 fasi["prompt_tokens"], nostro["n_ids"]), flush=True)

    rapporti = [r["rapporto"] for r in righe]
    mediana = statistics.median(rapporti)
    verde = mediana >= SOGLIA

    # estratto committato (TSV): la tabella di docs/M3.md si copia da qui
    intest = ("prompt\tseq_in\tn_tokens\tmatch\tt_prefill_s\tt_decode_s\t"
              "nostri_tok_s_decode\tnostri_tok_s_prefill\tnostri_tok_s_e2e\t"
              "llama_load_ms\tllama_prompt_tokens\tllama_prompt_ms\t"
              "llama_tok_s_prefill\tllama_eval_runs\tllama_eval_ms\t"
              "llama_tok_s_eval\tllama_tok_s_eval_ricalc\tllama_sampling_ms\t"
              "llama_total_ms\tllama_total_tokens\tllama_tok_s_e2e\t"
              "rapporto_decode")
    linee = [intest]
    for r in righe:
        linee.append(
            "%d\t%d\t%d\t%d\t%.6f\t%.6f\t%.4f\t%.4f\t%.4f\t%s\t%d\t%.2f\t%.4f\t"
            "%d\t%.2f\t%.4f\t%.4f\t%s\t%.2f\t%d\t%.4f\t%.6f"
            % (r["idx"] + 1, r["n_ids"], r["n"], r["match"], r["t_prefill"],
               r["t_decode"], r["ns_tok_s"], r["ns_pre_tok_s"], r["ns_e2e"],
               ("%.2f" % r["ll_load_ms"]) if r["ll_load_ms"] is not None else "",
               r["ll_prompt_tokens"], r["ll_prompt_ms"], r["ll_prompt_tok_s"],
               r["ll_eval_runs"], r["ll_eval_ms"], r["ll_eval_tok_s"],
               r["ll_eval_tok_s_ricalc"],
               ("%.2f" % r["ll_sampling_ms"]) if r["ll_sampling_ms"] is not None else "",
               r["ll_total_ms"], r["ll_total_tokens"], r["ll_e2e"],
               r["rapporto"]))
    linee.append("MEDIA\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t%.6f"
                 % (sum(rapporti) / len(rapporti)))
    linee.append("MEDIANA\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t%.6f" % mediana)
    linee.append("SOGLIA\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t%.2f" % SOGLIA)
    linee.append("VERDETTO\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t%s"
                 % ("VERDE" if verde else "ROSSO (sconfitta pubblicata)"))
    for a in avvisi_parita:
        linee.append("AVVISO_PARITA\t%s" % a)
    Path(args.out).write_text("\n".join(linee) + "\n", encoding="utf-8")

    print("")
    print("== tabella S3 (estratto: %s) ==" % args.out)
    print("prompt | nostri tok/s decode | llama.cpp tok/s eval | rapporto")
    for r in righe:
        print("  %d     | %12.3f          | %12.3f           | %.4f"
              % (r["idx"] + 1, r["ns_tok_s"], r["ll_eval_tok_s"], r["rapporto"]))
    print("mediana dei rapporti: %.4f (soglia >= %.2f)" % (mediana, SOGLIA))
    for a in avvisi_parita:
        print("AVVISO PARITA': %s" % a)
    print("verdetto S3: %s" % ("VERDE" if verde else "ROSSO — SCONFITTA "
          "pubblicata con il numero vero (publication obbligatoria)"))
    return 0 if verde else 1


if __name__ == "__main__":
    sys.exit(main())
