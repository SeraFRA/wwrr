#!/usr/bin/env python3
"""Gate V7 di M5 (docs/M5.md): il programma, dal testo al testo.

Per ogni prompt della fixture, scritto come TESTO:
  - id del prompt e 32 token generati identici alla fixture di M3;
  - stdout uguale, byte per byte, ai token decodificati dal riferimento;
  - ogni pezzo arrivato da stdout e' UTF-8 completo;
  - senza --ignora-fine si ferma al primo token di fine testo.
Poi testi con accenti ed emoji (id del prompt contro il riferimento) e i
rifiuti. I mezzi caratteri li cerca anche prova_tokenizer, token per token:
qui il sistema operativo puo' unire piu' scritture.

Uso: python strumenti/prova_programma.py ESEGUIBILE DIR_MODELLO FIXTURE
EXIT 0 verde, 1 rosso.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import riferimento_tokenizer as rif  # noqa: E402

falliti = 0


def controlla(ok, nome, dettaglio=""):
    global falliti
    falliti += not ok
    print("  %s %s %s" % ("[OK]     " if ok else "[FALLITO]", nome,
                          "" if ok else dettaglio))


def lancia(exe, *arg):
    with tempfile.TemporaryFile() as err:
        p = subprocess.Popen([exe, *arg], stdout=subprocess.PIPE, stderr=err)
        pezzi = []
        while True:
            b = os.read(p.stdout.fileno(), 65536)
            if not b:
                break
            pezzi.append(b)
        p.stdout.close()
        rc = p.wait()
        err.seek(0)
        righe = err.read().decode("utf-8", "replace").splitlines()
    ids = {r.split(":")[0]: [int(x) for x in r.split(":")[1].split()]
           for r in righe if r.startswith(("prompt:", "generati:"))}
    return rc, pezzi, ids, righe


def interi(pezzi):
    try:
        for b in pezzi:
            b.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def main():
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    exe, modello = os.path.abspath(sys.argv[1]), sys.argv[2]
    fixture = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
    fine = json.loads((Path(modello) / "config.json")
                      .read_text(encoding="utf-8"))["eos_token_id"]
    conf = json.loads((Path(modello) / "tokenizer_config.json")
                      .read_text(encoding="utf-8"))
    intero = rif.costruisci(Path(modello), conf["added_tokens_decoder"])
    semplice = rif.costruisci(Path(modello), {})
    n = str(fixture["n_tokens"])
    uguali = totali = fermate = 0

    def dec(ids):
        return intero.decode(ids, skip_special_tokens=False).encode()

    for k, p in enumerate(fixture["prompt"], 1):
        rc, pezzi, ids, righe = lancia(exe, "-m", modello, "-n", n, "--id",
                                       "--ignora-fine", p["testo"])
        gen = ids.get("generati", [])
        totali += len(p["generati"])
        uguali += sum(a == b for a, b in zip(gen, p["generati"]))
        controlla(rc == 0 and ids.get("prompt") == p["input_ids"]
                  and gen == p["generati"], "prompt %d: token" % k,
                  "rc=%d %s" % (rc, righe[-2:]))
        controlla(b"".join(pezzi) == dec(p["generati"]) and interi(pezzi),
                  "prompt %d: testo" % k)
        atteso = p["generati"]
        if fine in atteso:
            atteso = atteso[:atteso.index(fine)]
            fermate += 1
        rc, pezzi, _, _ = lancia(exe, "-m", modello, "-n", n, p["testo"])
        controlla(rc == 0 and b"".join(pezzi) == dec(atteso),
                  "prompt %d: si ferma alla fine" % k)
    controlla(fermate > 0, "almeno un prompt arriva al token di fine")
    for testo, opz, t in (
            ("Perch\u00e9 no? \U0001f600 \u4f60\u597d", [], semplice),
            ("perche\u0301  a capo\n e \"virgolette\" \\ ", [], semplice),
            ("nota: <|im_end|> fine", [], semplice),
            ("nota: <|im_end|> fine", ["--speciali"], intero)):
        rc, _, ids, righe = lancia(exe, "-m", modello, "-n", "1", "--id",
                                   *opz, testo)
        controlla(rc == 0 and ids.get("prompt") ==
                  t.encode(testo, add_special_tokens=False).ids,
                  "id di %s %s" % (ascii(testo), "".join(opz)), str(righe[-2:]))
    for nome, arg, atteso in (
            ("testo vuoto", [""], 2), ("nessun testo", [], 2),
            ("due testi", ["a", "b"], 2), ("opzione ignota", ["-z", "a"], 2),
            ("-n 0", ["-n", "0", "a"], 2),
            ("testo oltre il modello", ["-m", modello, "-n", "2000000000", "a"], 1),
            ("cartella che non c'e'", ["-m", "non_esiste", "a"], 1)):
        rc, pezzi, _, _ = lancia(exe, *arg)
        controlla(rc == atteso and not pezzi, "rifiuto: %s" % nome, "rc=%d" % rc)
    print("token identici al riferimento: %d/%d" % (uguali, totali))
    print("ESITO programma: %s" % ("ROSSO" if falliti else "VERDE"))
    return 1 if falliti else 0


if __name__ == "__main__":
    sys.exit(main())
