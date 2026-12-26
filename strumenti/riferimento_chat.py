#!/usr/bin/env python3
"""Riferimento della chat per il gate M6 (docs/M6.md, C1, C3, C4).

Con transformers 5.27.1, torch su CPU in fp32 e i pesi in weights/instruct:
  formato  id di apply_chat_template per ogni conversazione della fixture;
  chat     per ogni turno, id nuovi, id generati e testo, da model.generate
           (greedy, penalita' di generation_config.json, al massimo 64 token);
           per il primo turno anche i 5 logits piu' alti, senza penalita'.

REGOLA DELLA STORIA (docs/M6.md sez. 4): la conversazione contiene i token
generati davvero, non il testo ritokenizzato. Il token di fine non si copia:
ogni risposta si chiude con <|im_end|> e a capo, anche se tagliata a 64.

Uso: python strumenti/riferimento_chat.py [DIR_PESI]
Scrive fixture/chat_riferimento.json.
"""

import json
import sys
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

RADICE = Path(__file__).resolve().parent.parent
REVISIONE = "7ae557604adf67be50417f59c2c2f167def9a775"
MAX_TOKEN = 64


def main():
    pesi = Path(sys.argv[1]) if len(sys.argv) > 1 else RADICE / "weights/instruct"
    dati = json.loads((RADICE / "fixture/chat.json").read_text(encoding="utf-8"))
    gen = json.loads((pesi / "generation_config.json").read_text(encoding="utf-8"))
    fine, penalita = gen["eos_token_id"], gen["repetition_penalty"]
    tok = AutoTokenizer.from_pretrained(pesi, local_files_only=True)
    modello = AutoModelForCausalLM.from_pretrained(
        pesi, local_files_only=True, dtype=torch.float32)
    modello.eval()
    im_end = tok.convert_tokens_to_ids("<|im_end|>")

    def componi(messaggi):
        testo = tok.apply_chat_template(
            [{"role": r, "content": t} for r, t in messaggi],
            tokenize=False, add_generation_prompt=True)
        return tok(testo, add_special_tokens=False)["input_ids"]

    a_capo = tok("\n", add_special_tokens=False)["input_ids"]
    formato = [componi(c) for c in dati["formato"]]
    chat, margine_min = [], float("inf")
    for messaggi in dati["chat"]:
        storia, turni = [], []
        for k, testo in enumerate(messaggi):
            if k == 0:
                nuovi = componi([("user", testo)])
            else:
                # il turno come nel template, senza il blocco di sistema
                intero = componi([("system", ""), ("user", testo)])
                vuoto = tok("<|im_start|>system\n<|im_end|>\n",
                            add_special_tokens=False)["input_ids"]
                assert intero[:len(vuoto)] == vuoto
                nuovi = [im_end] + a_capo + intero[len(vuoto):]
            storia += nuovi
            ids = torch.tensor([storia])
            with torch.no_grad():
                r = modello.generate(
                    ids, attention_mask=torch.ones_like(ids), do_sample=False,
                    temperature=None, top_p=None, top_k=None,
                    repetition_penalty=penalita, max_new_tokens=MAX_TOKEN,
                    eos_token_id=fine, pad_token_id=fine[-1],
                    return_dict_in_generate=True, output_scores=True,
                    output_logits=True)
            generati = r.sequences[0, len(storia):].tolist()
            margini = [(t := s[0].topk(2).values)[0].item() - t[1].item()
                       for s in r.scores]
            margine_min = min(margine_min, *margini)
            turno = {"nuovi": nuovi, "generati": generati}
            if k == 0:
                top = r.logits[0][0].topk(5)
                turno["top5"] = [[i, v] for i, v in zip(top.indices.tolist(),
                                                        top.values.tolist())]
            finito = generati[-1] in fine
            risposta = generati[:-1] if finito else generati
            turno["testo"] = tok.decode(risposta, skip_special_tokens=False)
            turno["finito"] = finito
            storia += risposta
            turni.append(turno)
            print("[%d.%d] %s\n   -> %r%s" % (
                len(chat) + 1, k + 1, ascii(testo), ascii(turno["testo"]),
                "" if finito else " (tagliata)"), flush=True)
        chat.append(turni)
    esito = {
        "modello": "Qwen/Qwen2.5-0.5B-Instruct", "revision": REVISIONE,
        "metodo": "transformers %s, torch %s, fp32, CPU; model.generate greedy "
                  "con repetition_penalty" % (transformers.__version__,
                                              torch.__version__),
        "penalita": penalita, "max_token": MAX_TOKEN, "fine": fine,
        "margine_minimo": margine_min, "formato": formato, "chat": chat}
    (RADICE / "fixture/chat_riferimento.json").write_text(
        json.dumps(esito, ensure_ascii=True, indent=1) + "\n",
        encoding="ascii", newline="\n")
    print("margine minimo fra primo e secondo token: %g" % margine_min)
    return 0


if __name__ == "__main__":
    sys.exit(main())
