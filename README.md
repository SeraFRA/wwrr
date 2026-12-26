# wwrr

**A C11 inference engine for small language models on CPU — written to be read, measured before it is written.**

> **TL;DR — this is a skeleton: no code yet.** What exists is the method
> ([AGENTS.md](AGENTS.md), traveling intact from our brother repo ddbb),
> the design doc with **preregistered thresholds**
> ([docs/DESIGN.md](docs/DESIGN.md), in Italian), and an obituary of what
> we will not do. The first line of C is written only after the
> thresholds are approved.

The mission, in one line: **squeeze small language models out of modest
computers — and own the pipeline while doing it.**

## Why "wwrr"

White Rabbit, doubled like ddbb. Two resonances, one name:

- **The White Rabbit is always late** — latency is the mission. On CPU
  every token races against someone's patience, and a small model on a
  modest machine is the only AI many people can actually run.
- **Follow the white rabbit** — owning the pipeline: loader, forward
  pass, hidden states. Not renting them.

## Brother of ddbb

[ddbb](https://github.com/SeraFRA/ddbb) is the memory; wwrr is the
inference engine. Integration is **by declared contract, not shared
code**: wwrr exposes hidden states and tool calling, ddbb provides
memory through a declared interface. The rule is the one ddbb learned
with its [P13] lexicon: *what can be deduced is deduced; what is a
decision is declared by whoever calls.*

## The vertical slice (the plan, in three lines)

One model (Qwen2.5-0.5B), one precision (fp16 first, quantization
later), CPU, greedy decoding: a minimal safetensors loader and a
complete forward pass on a short prompt. Thresholds are **preregistered
in [docs/DESIGN.md](docs/DESIGN.md) before any code**. Correctness is
gated against a transformers reference; tok/s are measured against
llama.cpp on the **same hardware** — and published even if we lose.

## Obituary — what we will not do

1. **No raw tok/s race against ggml/llama.cpp.** We measure against
   them; we do not play their game.
2. **No "every model".** Few models, one at a time — each new one is
   earned with a gate, not with a promise.
3. **No GPU.** CPU is the perimeter of this project.
4. **Nothing exotic before the standard.** No Dory-style exotic ops
   before the plain transformer works and is measured; no decoding
   beyond greedy inside the slice.

## Current state

- The human reviewed this README and the design doc on 2026-12-26 and
  approved the thresholds, the MIT license, the description and
  **public** visibility: the GitHub repo is created with this state.
- License: **MIT**, copied from ddbb and confirmed by the human on 2026-12-26.
- The thresholds in docs/DESIGN.md are **preregistered and approved by
  the human on 2026-12-26**: a commitment, fixed before the first line
  of code — not after the first number.

## License

MIT — see [LICENSE](LICENSE).
