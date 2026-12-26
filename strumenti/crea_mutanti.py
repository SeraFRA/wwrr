#!/usr/bin/env python3
"""Crea i tre mutanti del gate S1 FUORI dall'albero del repo.

Destinazione default: /c/tmp/wwrr-mutanti (fuori dall'albero, come vuole
il metodo: i mutanti visti rossi stanno fuori, non nel repo).

Mutanti (OGNI uno deve essere RIFIUTATO ad alta voce dal loader C con
EXIT != 0; lo script verifica anche con Python che il mutante sia davvero
ciò che dichiara di essere):

  1. troncato.safetensors       — il file reale tagliato a meta': header
                                  integro, dati che finiscono prima del
                                  previsto (viola R5 del loader).
  2. header_corrotto.safetensors — copia piena con un byte dell'header JSON
                                  corrotto (0x01 all'offset 100 dell'header):
                                  JSON non valida (viola R2). Verificato che
                                  anche il parser JSON di Python la rifiuti.
  3. offset_oltre_eof.safetensors — copia piena con gli data_offsets di
                                  model.norm.weight traslati di +100000
                                  (entrambi gli estremi, stessa lunghezza in
                                  cifre: header invariato, R4 ancora valida):
                                  end oltre data_size (viola R5).

Uso: python strumenti/crea_mutanti.py [directory_destinazione]
Solo libreria standard.
"""

import json
import os
import shutil
import struct
import sys

RADICE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(RADICE, "weights", "model.safetensors")
CHUNK = 1 << 20


def copia_primi_byte(sorgente, dest, n_byte):
    with open(sorgente, "rb") as f, open(dest, "wb") as g:
        rimanenti = n_byte
        while rimanenti > 0:
            blocco = f.read(min(CHUNK, rimanenti))
            if not blocco:
                raise SystemExit("sorgente piu' corta del previsto")
            g.write(blocco)
            rimanenti -= len(blocco)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "/c/tmp/wwrr-mutanti"
    os.makedirs(out, exist_ok=True)

    size = os.path.getsize(SRC)
    with open(SRC, "rb") as f:
        n_header = struct.unpack("<Q", f.read(8))[0]
        header = f.read(n_header)
    data_size = size - 8 - n_header
    json.loads(header)  # l'originale deve essere JSON valida
    print("sorgente: %s" % SRC)
    print("  size=%d header=%d data_size=%d" % (size, n_header, data_size))

    # 1. troncato a meta'
    meta = size // 2
    assert meta > 8 + n_header, "la meta' deve contenere l'header integro"
    d1 = os.path.join(out, "troncato.safetensors")
    copia_primi_byte(SRC, d1, meta)
    print("mutante 1 (troncato a meta'): %s (%d byte su %d)" % (d1, meta, size))

    # 2. header corrotto: byte 0x01 all'offset 100 dell'header
    h = bytearray(header)
    h[100] = 0x01
    try:
        json.loads(bytes(h))
        raise SystemExit("ERRORE: l'header corrotto e' ancora JSON valida!")
    except json.JSONDecodeError:
        pass
    d2 = os.path.join(out, "header_corrotto.safetensors")
    shutil.copyfile(SRC, d2)
    with open(d2, "r+b") as f:
        f.seek(8 + 100)
        f.write(b"\x01")
    print("mutante 2 (header corrotto): %s (byte 0x01 a offset header 100)" % d2)

    # 3. offset oltre EOF: data_offsets di model.norm.weight traslati +100000
    # ATTENZIONE (post-mortem in didattica/post-mortem.md): la sequenza di
    # cifre di un offset puo' comparire in PIU' di una voce (gli offset sono
    # contigui: la fine di un tensore e' l'inizio del successivo). Il rimpiazzo
    # deve essere MIRATO all'entry bersaglio, non globale: qui sotto si
    # ritaglia la sola entry di model.norm.weight e si verifica che nessun
    # altro tensore sia cambiato.
    entry_start = header.find(b'"model.norm.weight"')
    assert entry_start >= 0
    entry_end = header.find(b"}", entry_start)
    entry = header[entry_start:entry_end]
    vecchio_begin, vecchio_end = b"988063744", b"988065536"
    nuovo_begin, nuovo_end = b"988163744", b"988165536"  # +100000, stesse cifre
    assert vecchio_begin in entry and vecchio_end in entry
    assert len(vecchio_begin) == len(nuovo_begin)
    assert len(vecchio_end) == len(nuovo_end)
    nuova_entry = entry.replace(vecchio_begin, nuovo_begin).replace(vecchio_end, nuovo_end)
    assert nuova_entry != entry
    h3 = header[:entry_start] + nuova_entry + header[entry_end:]
    assert len(h3) == n_header, "l'header del mutante deve avere la stessa lunghezza"
    # verifica che SOLO l'entry bersaglio sia cambiata, byte per byte
    diff = [i for i in range(n_header) if h3[i] != header[i]]
    assert diff and all(entry_start <= i < entry_end for i in diff), \
        "il rimpiazzo deve toccare solo l'entry di model.norm.weight"
    orig_json = json.loads(header)
    d3_json = json.loads(h3)  # deve restare JSON valida
    for k in orig_json:
        if k in ("__metadata__", "model.norm.weight"):
            continue
        assert orig_json[k] == d3_json[k], "tensore collaterale modificato: %s" % k
    nuovi_offsets = d3_json["model.norm.weight"]["data_offsets"]
    assert nuovi_offsets == [988163744, 988165536]
    assert nuovi_offsets[1] > data_size, "l'offset deve superare data_size"
    assert nuovi_offsets[1] - nuovi_offsets[0] == 1792, "R4 deve restare valida"
    d3 = os.path.join(out, "offset_oltre_eof.safetensors")
    shutil.copyfile(SRC, d3)
    with open(d3, "r+b") as f:
        f.seek(8)
        f.write(h3)
    print("mutante 3 (offset oltre EOF): %s (norm.weight offsets +100000)" % d3)

    print("fatto. Tre mutanti in %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
