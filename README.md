# wwrr

**A C11 inference engine for small language models on CPU — written to be read, measured before it is written.**

> **TL;DR:** it runs. wwrr loads Qwen2.5-0.5B from its safetensors file,
> turns text into tokens and continues it, on one CPU thread, in plain C11
> with no dependencies. Its output matches the transformers reference token
> for token on our fixture (256 of 256). On our machine it runs at 68.2% of
> llama.cpp's single-thread speed. The method is in [AGENTS.md](AGENTS.md),
> shared with our brother repo ddbb: thresholds are written before the code.

The mission, in one line: **squeeze small language models out of modest
computers — and own the pipeline while doing it.**

## Try it

You need gcc or clang, about 1 GB of free RAM and the files of
[Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) in `weights/`:
`config.json`, `model.safetensors`, `vocab.json`, `merges.txt` and
`tokenizer_config.json`. The pinned revision is in
[docs/AMBIENTE.md](docs/AMBIENTE.md).

```bash
mkdir -p build
gcc -std=c11 -O3 -o build/wwrr src/*.c -lm      # on Windows (MSYS2) add -lshell32
./build/wwrr -n 40 "Once upon a time"
```

To chat, put the same files of
[Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct),
plus `generation_config.json`, in `weights/instruct/`:

```bash
./build/wwrr --chat        # /nuova starts over, /esci quits
```

At half a billion parameters both models are often wrong. wwrr reproduces them
faithfully; it does not make them smarter.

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

## What works, and how we know

One model (Qwen2.5-0.5B, base and Instruct), its original BF16 weights, CPU,
greedy decoding.
Each chapter fixed its thresholds first, and each gate has been seen red on
deliberately broken copies of the code. The documents are in Italian.

| Chapter | What | Measured |
|---|---|---|
| M1 | safetensors loader | corrupted files are rejected |
| [M2](docs/M2.md) | full forward pass | top-1 on 8 of 8 prompts, largest logit gap 2.1e-05 |
| [M3](docs/M3.md) | greedy decoding with KV cache | 256 of 256 tokens, peak memory about 961 MiB |
| [M4](docs/M4.md) | faster matrix product | 3.08x M3, 68.2% of llama.cpp on one thread |
| [M5](docs/M5.md) | tokenizer and the `wwrr` program | same tokens as the reference on every Unicode character and 100,000 random texts |
| [M6](docs/M6.md) | multi-turn chat on the Instruct weights | 1059 of 1059 tokens over 24 replies |

CI repeats the correctness gates on every push, with the real weights. Speed
is measured only on the machine described in docs/AMBIENTE.md, because CI
machines are shared.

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

- Not there yet: quantization, multithreading, sampling, and the hidden-state
  interface for ddbb.
- The original plan and its thresholds, approved on 2026-12-26 before the
  first line of code, are in [docs/DESIGN.md](docs/DESIGN.md).

## License

MIT — see [LICENSE](LICENSE).
