#!/usr/bin/env python3
"""Verifica di parita' di precision per la conversione BF16 -> fp16 dei
pesi pinnati di wwrr (preparazione della baseline S3, docs/M3.md).

Legge weights/model.safetensors a blocchi e calcola:
  - max |peso| in fp32 (conversione BF16->fp32 esatta, shift di 16 bit);
  - quanti valori superano il range fp16 (65504) o sono NaN/Inf in BF16.

La conversione BF16->fp16 e' ESATTA per ogni valore nel range fp16
normale: la mantissa BF16 (7 bit) sta tutta nei 10 bit di mantissa fp16.
Fuori range (>|65504|) fp16 overflow a inf: se il conteggio e' 0 la
conversione e' esatta su TUTTI i pesi, dichiarabile in docs/AMBIENTE.md.

Uso: python strumenti/verifica_precision_pesi.py
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np

RADICE = Path(__file__).resolve().parent.parent
MODELLO = RADICE / "weights" / "model.safetensors"
FP16_MAX = 65504.0
BLOCCO = 1 << 22  # 4M elementi uint16 per blocco (~8 MB)


def main() -> int:
    with open(MODELLO, "rb") as f:
        n_header = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n_header))
        totale = 0
        max_abs = 0.0
        fuori_range = 0
        non_finiti = 0
        for nome, meta in header.items():
            if nome == "__metadata__":
                continue
            inizio, fine = meta["data_offsets"]
            n = (fine - inizio) // 2
            totale += n
            f.seek(8 + n_header + inizio)
            letti = 0
            while letti < n:
                q = min(BLOCCO, n - letti)
                buf = f.read(q * 2)
                u16 = np.frombuffer(buf, dtype="<u2")
                # BF16 -> fp32 esatto: shift di 16 bit
                f32 = (u16.astype(np.uint32) << 16).view("<f4")
                asciutti = f32[np.isfinite(f32)]
                if asciutti.size:
                    m = float(np.max(np.abs(asciutti)))
                    if m > max_abs:
                        max_abs = m
                fuori_range += int(np.count_nonzero(np.abs(f32) > FP16_MAX))
                non_finiti += int(np.count_nonzero(~np.isfinite(f32)))
                letti += q
        print("tensori letti: %d" % (len(header) - 1))
        print("elementi totali: %d" % totale)
        print("max |peso| (fp32): %.9g" % max_abs)
        print("valori oltre il range fp16 (|>%g|): %d" % (FP16_MAX, fuori_range))
        print("valori non finiti (NaN/Inf) in BF16: %d" % non_finiti)
        if fuori_range == 0 and non_finiti == 0:
            print("ESITO: conversione BF16->fp16 ESATTA su tutti i pesi "
                  "(mantissa 7 bit <= 10 bit, nessun overflow di range)")
            return 0
        print("ESITO: conversione BF16->fp16 NON esatta su %d valori: "
              "dichiarare la perdita" % (fuori_range + non_finiti))
        return 1


if __name__ == "__main__":
    sys.exit(main())
