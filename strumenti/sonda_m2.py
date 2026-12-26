#!/usr/bin/env python3
"""Sonda di verifica per M2 di wwrr (strumento di MISURA/DEBUG, dichiarato).

NON e' parte del prodotto ne' del gate S2: il gate e' prove/prova_forward.c.
Questa sonda risponde, col venv PINNATO (docs/AMBIENTE.md), alle domande che
decidono la correttezza numerica del forward C:

  1. i proj Q/K/V usano davvero i bias del checkpoint? (in transformers
     5.27.1 Qwen2Attention ha bias=True cablato: verifica sul modello carica­to)
  2. lm_head e' davvero tied a embed_tokens? (data_ptr uguali)
  3. il riferimento fixture/riferimento.json si riproduce con
     l'attention di default? e con eager? quanto distano i logits
     (dichiara il delta: il forward C e' in stile eager);
  4. dump di intermedi del prompt 0 su /c/tmp/wwrr-m2-sonda/ (fp32 little
     endian + meta.json) per il debug layer-per-layer del C, SE servisse;
  5. calibrazione del mutante «conversione BF16 approssimata»: maschera di
     bit della mantissa BF16, delta risultante sui top-5 logits del
     riferimento. Serve a scegliere una maschera che sia ROSSA sicura
     (delta > 0,1) pur restando un'approssimazione plausibile.

Uso:  python strumenti/sonda_m2.py [--out DIR]
Dipendenze: il venv pinnato /c/tmp/ddbb-venv (trasformers 5.27.1, torch 2.16.0+cpu).
Nessun numero scritto a mano: tutto ricalcolato a ogni esecuzione.
"""

import argparse
import gc
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

RADICE = Path(__file__).resolve().parent.parent
WEIGHTS = RADICE / "weights"
RIF = RADICE / "fixture" / "riferimento.json"


def carica(dtype, attn=None):
    kw = {}
    if attn is not None:
        kw["attn_implementation"] = attn
    m = AutoModelForCausalLM.from_pretrained(
        WEIGHTS, dtype=dtype, local_files_only=True, **kw
    )
    m.eval()
    return m


def top5_logits(model, ids):
    with torch.no_grad():
        out = model(ids)
    logits = out.logits[0, -1, :]
    top = torch.topk(logits, 5)
    return logits, top.values.tolist(), top.indices.tolist()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/c/tmp/wwrr-m2-sonda")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import transformers

    print("versioni: transformers=%s torch=%s python=%s"
          % (transformers.__version__, torch.__version__, sys.version.split()[0]))

    rif = json.loads(RIF.read_text(encoding="utf-8"))
    prompts = rif["prompt"]

    # ---- 1/2/3: modello fp32 di default ---------------------------------
    print("\n== modello fp32, attention di default ==")
    model = carica(torch.float32)
    cfg = model.config
    print("_attn_implementation =", cfg._attn_implementation)
    attn0 = model.model.layers[0].self_attn
    print("q_proj.bias is None?", attn0.q_proj.bias is None,
          "| k_proj.bias is None?", attn0.k_proj.bias is None,
          "| v_proj.bias is None?", attn0.v_proj.bias is None,
          "| o_proj.bias is None?", attn0.o_proj.bias is None)
    tied = (model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr())
    print("lm_head tied a embed_tokens (data_ptr uguali)?", tied)
    print("head_dim =", attn0.head_dim, "| num_key_value_groups =",
          attn0.num_key_value_groups, "| scaling =", attn0.scaling)
    print("rope_theta =", cfg.rope_theta if hasattr(cfg, "rope_theta") else cfg.rope_parameters)

    tokenizer = AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True)

    delta_default = 0.0
    top1_ok = 0
    margins = []
    for i, p in enumerate(prompts):
        ids = torch.tensor([p["input_ids"]], dtype=torch.long)
        logits, vals, idxs = top5_logits(model, ids)
        ref_vals = [v["logit"] for v in p["top5"]]
        ref_ids = [v["id"] for v in p["top5"]]
        d = max(abs(a - b) for a, b in zip(vals, ref_vals))
        delta_default = max(delta_default, d)
        same_ids = idxs == ref_ids
        if p["top1"]["id"] == idxs[0]:
            top1_ok += 1
        margins.append(vals[0] - vals[1])
        print("prompt %d: top1 id=%d (rif %d) top5 ids uguali=%s delta_max=%.3e"
              % (i, idxs[0], p["top1"]["id"], same_ids, d))
    print("Default vs.fixture: top1 ok %d/8, delta_max complessiva=%.3e"
          % (top1_ok, delta_default))
    print("margine top1-top2 per prompt:", ["%.3f" % m for m in margins])

    # ---- dump intermedi del prompt 0 ------------------------------------
    p0 = prompts[0]
    ids0 = torch.tensor([p0["input_ids"]], dtype=torch.long)
    catture = {}

    def hook(name):
        def f(module, inp, output):
            catture[name] = output.detach().to(torch.float32).cpu().contiguous()
        return f

    h1 = model.model.layers[0].register_forward_hook(hook("layer0_out"))
    h2 = model.model.layers[1].register_forward_hook(hook("layer1_out"))
    with torch.no_grad():
        emb = model.model.embed_tokens(ids0).to(torch.float32).cpu().contiguous()
        model_out = model(ids0)
    h1.remove()
    h2.remove()
    # hidden_states non richiesto di default: ricalcola la norm finale a mano
    with torch.no_grad():
        hid = model.model(ids0).last_hidden_state[0].to(torch.float32).cpu().contiguous()
    norm_last = model.model.norm(hid[-1:])[0].to(torch.float32).cpu().contiguous()
    logits_last = model_out.logits[0, -1, :].to(torch.float32).cpu().contiguous()

    def dump(name, t):
        a = t.detach().numpy().astype("<f4")
        (out / (name + ".bin")).write_bytes(a.tobytes())
        return list(t.shape)

    meta = {
        "prompt_index": 0,
        "testo": p0["testo"],
        "input_ids": p0["input_ids"],
        "attn_implementation": cfg._attn_implementation,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "formato": "fp32 little-endian, row-major (C order)",
        "tensor": {},
    }
    meta["tensor"]["emb"] = dump("emb", emb[0])
    meta["tensor"]["layer0_out"] = dump("layer0_out", catture["layer0_out"][0])
    meta["tensor"]["layer1_out"] = dump("layer1_out", catture["layer1_out"][0])
    meta["tensor"]["hidden_last_pre_norm"] = dump("hidden_last_pre_norm", hid[-1])
    meta["tensor"]["norm_last"] = dump("norm_last", norm_last)
    meta["tensor"]["logits_last"] = dump("logits_last", logits_last)
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("\ndump intermedi prompt 0 in", out, ":", {k: v for k, v in meta["tensor"].items()})

    del model
    gc.collect()

    # ---- eager vs default ------------------------------------------------
    print("\n== modello fp32, attn_implementation=eager ==")
    model_e = carica(torch.float32, attn="eager")
    print("_attn_implementation =", model_e.config._attn_implementation)
    delta_eager = 0.0
    top1_ok_e = 0
    for i, p in enumerate(prompts):
        ids = torch.tensor([p["input_ids"]], dtype=torch.long)
        _, vals, idxs = top5_logits(model_e, ids)
        ref_vals = [v["logit"] for v in p["top5"]]
        d = max(abs(a - b) for a, b in zip(vals, ref_vals))
        delta_eager = max(delta_eager, d)
        if p["top1"]["id"] == idxs[0]:
            top1_ok_e += 1
    print("Eager vs fixture: top1 ok %d/8, delta_max=%.3e" % (top1_ok_e, delta_eager))
    del model_e
    gc.collect()

    # ---- 5: calibrazione mutante BF16 approssimato -----------------------
    print("\n== calibrazione mutante «BF16 approssimato» (maschera mantissa) ==")
    for mask in (0xFFF0, 0xFFE0, 0xFFC0):
        model_q = carica(torch.bfloat16)
        with torch.no_grad():
            for p in model_q.parameters():
                bits = p.data.view(torch.int16)
                p.data = (bits & mask).view(torch.bfloat16)
        model_q = model_q.to(torch.float32)
        model_q.eval()
        dmax = 0.0
        top1_ok_q = 0
        for i, p in enumerate(prompts):
            ids = torch.tensor([p["input_ids"]], dtype=torch.long)
            _, vals, idxs = top5_logits(model_q, ids)
            ref_vals = [v["logit"] for v in p["top5"]]
            d = max(abs(a - b) for a, b in zip(vals, ref_vals))
            dmax = max(dmax, d)
            if p["top1"]["id"] == idxs[0]:
                top1_ok_q += 1
        print("mask=0x%04X: top1 ok %d/8, delta_max sui top-5 = %.4f %s"
              % (mask, top1_ok_q, dmax,
                 "-> ROSSO sicuro" if (dmax > 0.1 or top1_ok_q < 8) else "-> troppo tenue"))
        del model_q
        gc.collect()

    print("\nsonda completata. Artifacts in", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
