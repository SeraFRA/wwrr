#!/usr/bin/env python3
"""Riferimento del tokenizer per il gate M5 (docs/M5.md, V2-V5).

Legge vocab.json, merges.txt e tokenizer_config.json da una cartella,
costruisce il tokenizer di transformers 5.27.1 (Qwen2Tokenizer: stessa regola
di taglio, presa dal suo sorgente) e scrive i casi per prove/prova_tokenizer.c.

  unicode.bin    ogni carattere possibile, da solo (1.112.064 casi)
  difficili.bin  200 testi fissati, con e senza token speciali
  casuali.bin    100.000 testi a seme fisso, piu' quelli sulla normalizzazione

Formato di un caso, interi a 32 bit little-endian: opzioni, poi quattro
blocchi «lunghezza, dati»: testo, id (lunghezza in id), testo decodificato dal
riferimento, testo in forma NFC.

Uso: python strumenti/riferimento_tokenizer.py DIR_MODELLO DIR_USCITA
"""

import json
import random
import struct
import sys
import unicodedata
from pathlib import Path

from tokenizers import (AddedToken, Regex, Tokenizer, decoders, normalizers,
                        pre_tokenizers)
from tokenizers.models import BPE

RADICE = Path(__file__).resolve().parent.parent
SEME = 20261226
N_CASUALI = 100000
TAGLIO = (r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"""
          r"""| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""")
NFC = normalizers.NFC().normalize_str


def controlla_transformers():
    """Se transformers c'e', la regola di taglio dev'essere la sua."""
    try:
        from transformers.models.qwen2.tokenization_qwen2 import (
            PRETOKENIZE_REGEX)
    except ImportError:
        print("transformers assente: regola di taglio non riconfrontata")
        return
    if PRETOKENIZE_REGEX != TAGLIO:
        sys.exit("ERRORE: la regola di taglio di transformers e' cambiata")
    print("regola di taglio uguale a quella di transformers")


def costruisci(cartella, aggiunti):
    # i file del modello direttamente: niente rete, niente cache
    t = Tokenizer(BPE.from_file(str(cartella / "vocab.json"),
                                str(cartella / "merges.txt")))
    t.normalizer = normalizers.NFC()
    t.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(TAGLIO), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    t.decoder = decoders.ByteLevel()
    for i, a in sorted(aggiunti.items(), key=lambda x: int(x[0])):
        t.add_tokens([AddedToken(a["content"], normalized=False,
                                 special=a["special"])])
        if t.token_to_id(a["content"]) != int(i):
            sys.exit("ERRORE: id diverso per %s" % a["content"])
    return t


def difficili():
    """200 testi fissati. Gli alfabeti non latini sono scritti in escape: il
    gate caratteri del repo ammette solo latino e greco."""
    base = [
        "", " ", "  ", "\n", "\r\n", "\t", " \n ", "\n\n\n", "   \n\n  ciao",
        "ciao ", "ciao  ", "  ciao", "a  b   c    d", "fine.\n", "fine.\r\n\r\n",
        "Perché no? È così: più città, virtù e caffè.",
        "L'albero dell'università è un po' più in là.",
        "perche\u0301", "e\u0301\u0301", "a\u0323\u0307", "a\u0307\u0323",
        "\u0301inizio", "q\u0307\u0323 e o\u0302\u0301", "\u212b \u2126 \u212a",
        "Il 26/12/2026 alle 21:05, 1.234,56 euro (+3,5%)", "0123456789",
        "\u0663\u0664\u0665 \u00bd \u00b2 \u2167", "3.14e-10", "0xDEADBEEF",
        "I'm you're we'll he'd they've it's can't", "IT'S CAN'T WE'LL I'VE",
        "'s 't 're 've 'm 'll 'd", "'\u017f '\u017ft '", "'l 'r 'v 'L 'LL '",
        "rock'n'roll 'quoted' ''doppio''", "\u2019s don\u2019t l\u2019acqua",
        "int main(void)\n{\n    return 0;\n}\n",
        "def f(x):\n\treturn x**2  # quadrato\n",
        "for (i = 0; i < n; i++) { a[i] += b[i]; }",
        "SELECT * FROM note WHERE id=42;", "{\"a\": [1, 2, null], \"b\": \"\\n\"}",
        "<html><body class=\"x\">&nbsp;</body></html>", "$HOME/.config/*.toml",
        "https://github.com/SeraFRA/wwrr?x=1&y=2#z", "mario.rossi@example.com",
        "C:\\Users\\nome\\file.txt", "a_b__c---d...e!!!???", "((((()))))",
        "=====\n-----\n*****", "!@#$%^&*()_+-=[]{}|;:,.<>/?~`",
        "\U0001f600", "ciao \U0001f600!", "\U0001f468\u200d\U0001f469\u200d\U0001f467",
        "\U0001f1ee\U0001f1f9 \U0001f1eb\U0001f1f7", "\u2764\ufe0f \U0001f44d\U0001f3fd",
        "\u4f60\u597d\uff0c\u4e16\u754c\u3002", "\u3053\u3093\u306b\u3061\u306f",
        "\u30ab\u3099\u30ad\u3099", "\uc548\ub155\ud558\uc138\uc694",
        "\u1112\u1161\u11ab\u1100\u1173\u11af", "\uac00\u11a8 \uac01\u11a8",
        "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440!",
        "\u0645\u0631\u062d\u0628\u0627 \u0628\u0643", "\u05e9\u05dc\u05d5\u05dd",
        "\u0928\u092e\u0938\u094d\u0924\u0947", "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35",
        "Καλημέρα κόσμε", "\u1f04\u1fc7 \u0391\u0345", "\u0958 \u0915\u093c",
        "a\u00a0b\u2003c\u3000d", "\u00a0\u00a0x", "x\u2028y\u2029z", "a\u0085b",
        "a\u200bb\ufeffc", "a\u0000b\u0001c\u007f", "\ufffd\ufffe\uffff",
        "\U0010ffff\ue000", "\u0600\u06dd", "\u0340\u0341\u0343\u0344",
        "\ufb01 \ufb06 \u1e9b\u0323", "\u2adc \U0001d15e",
        "<|im_start|>user\nciao<|im_end|>\n<|im_start|>assistant\n",
        "<|endoftext|>", "x<|endoftext|>y", "<|im_end|", "<<|im_end|>>",
        "<|im_end|><|im_end|> <|im_end|>", "e<|im_end|>\u0301",
        "<tool_call>\n{\"name\": \"f\"}\n</tool_call>", "<|fim_prefix|>a<|fim_pad|>",
        "supercalifragilistichespiralidoso", "a" * 300, " " * 200, "\n" * 150,
        "ab" * 200, "=" * 130, "9" * 90, "\u0301" * 60, "\U0001f600" * 40,
    ]
    prompt = json.loads((RADICE / "fixture/prompts.json")
                        .read_text(encoding="utf-8"))["prompt"]
    base += prompt
    # il resto: coppie di testi di sopra, sempre le stesse
    i = 0
    while len(base) < 200:
        base.append(base[(i * 7) % 90] + [" ", "\n", "", ", "][i % 4]
                    + base[(i * 13 + 5) % 90])
        i += 1
    if len(base) != 200:
        sys.exit("ERRORE: i testi difficili sono %d, non 200" % len(base))
    return base


def casuali():
    rnd = random.Random(SEME)
    pezzi = ["'", "'s", "'LL", "\u017f", " ", "  ", "\n", "\r\n", "\t", "\u00a0",
             "\u3000", ".", ",", "...", "!", "(", "}", "\"", "<|", "|>",
             "ciao", "the", "Perché", "ing", "tion", " di", " the", "return",
             "0", "12", "\u00bd", "\u0301", "\u0323", "\u0307", "\u0345",
             "\u0334", "\u1161", "\u11a8", "\u1100", "\uac00", "\u05b0",
             "\u0915\u093c", "\U0001f600", "\u200d", "\ufe0f", "\u4f60",
             "<|im_end|>"]
    blocchi = [(0x20, 0x7f), (0x20, 0x7f), (0xa0, 0x250), (0x300, 0x370),
               (0x370, 0x600), (0x600, 0x1100), (0x1100, 0x1200),
               (0x1e00, 0x2100), (0x2100, 0x3100), (0x3040, 0xa000),
               (0xac00, 0xd7a4), (0xf900, 0x10000), (0x10000, 0x20000),
               (0x0, 0x20), (0xe000, 0x110000)]
    for _ in range(N_CASUALI):
        r = []
        for _ in range(rnd.randint(1, 24)):
            if rnd.random() < 0.6:
                r.append(rnd.choice(pezzi))
            else:
                a, b = rnd.choice(blocchi)
                c = rnd.randrange(a, b)
                if not 0xD800 <= c < 0xE000:
                    r.append(chr(c))
        yield "".join(r)


def normalizzazione():
    """Ogni scomposizione e ogni segno combinante, in tutti e due gli ordini."""
    segni = [c for c in range(0x110000) if unicodedata.combining(chr(c))]
    uno = {}
    for c in segni:
        uno.setdefault(unicodedata.combining(chr(c)), chr(c))
    for c in segni:
        yield "".join("a" + chr(c) + d + "a" + d + chr(c) for d in uno.values())
    for c in range(0xC0, 0x110000):
        d = unicodedata.normalize("NFD", chr(c)) if not 0xD800 <= c < 0xE000 else ""
        if d and d != chr(c):
            yield d + "x" + chr(c) + "\u0323\u0301"


def scrivi(path, casi):
    """casi: lista di (tokenizer, opzioni, testi)."""
    n = 0
    with open(path, "wb") as f:
        for t, opzioni, testi in casi:
            for k in range(0, len(testi), 5000):
                gruppo = testi[k:k + 5000]
                esiti = t.encode_batch(gruppo, add_special_tokens=False)
                ids = [e.ids for e in esiti]
                dec = t.decode_batch(ids, skip_special_tokens=False)
                for testo, i, d in zip(gruppo, ids, dec):
                    b = testo.encode()
                    f.write(struct.pack("<II", opzioni, len(b)) + b)
                    f.write(struct.pack("<I%dI" % len(i), len(i), *i))
                    for x in (d.encode(), NFC(testo).encode()):
                        f.write(struct.pack("<I", len(x)) + x)
                n += len(gruppo)
    print("%s: %d casi" % (path.name, n), flush=True)


def main():
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    modello, uscita = Path(sys.argv[1]), Path(sys.argv[2])
    uscita.mkdir(parents=True, exist_ok=True)
    controlla_transformers()
    conf = json.loads((modello / "tokenizer_config.json")
                      .read_text(encoding="utf-8"))
    semplice = costruisci(modello, {})
    speciale = costruisci(modello, conf["added_tokens_decoder"])
    diff, cas = difficili(), list(casuali())
    # il file che transformers carica davvero: stessi id del nostro montaggio
    unico = modello / "tokenizer.json"
    if unico.exists():
        vero = Tokenizer.from_file(str(unico))
        for t in diff + cas[:20000]:
            if (vero.encode(t, add_special_tokens=False).ids
                    != speciale.encode(t, add_special_tokens=False).ids):
                sys.exit("ERRORE: tokenizer.json dice altro su %s" % ascii(t))
        print("tokenizer.json: stessi id su %d testi" % (len(diff) + 20000))
    else:
        print("tokenizer.json assente: riferimento non riconfrontato")
    scrivi(uscita / "difficili.bin", [(semplice, 0, diff), (speciale, 1, diff)])
    scrivi(uscita / "casuali.bin",
           [(semplice, 0, cas), (speciale, 1, cas[:20000]),
            (semplice, 0, list(normalizzazione()))])
    scrivi(uscita / "unicode.bin",
           [(semplice, 0, [chr(c) for c in range(0x110000)
                           if not 0xD800 <= c < 0xE000])])
    return 0


if __name__ == "__main__":
    sys.exit(main())
