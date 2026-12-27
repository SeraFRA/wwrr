"""Corsa Kaggle di M7b. Senza GPU: collaudo piccolo di ogni pezzo.
Con le GPU: stati di Dory, e5 e Qwen, traduttori e ranghi. Il codice e' quello
di wwrr a COMMIT.

Per lanciarla: copiare questo file in una cartella con prova.json oppure
dory.json rinominato kernel-metadata.json, sostituire @COMMIT@, e
`kaggle kernels push -p CARTELLA`.
"""

import json
import os
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

COMMIT = "@COMMIT@"
NEMO_COMMIT = "24c5cfc7bb12a0f4007d78cdc04c0a12f220b549"
MODELLO = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"
REVISIONE = "d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be"
LAVORO = Path("/tmp/m7b")
USCITA = Path("/kaggle/working")
TETTO = 150 * 60  # secondi: la corsa intera si ferma da se'


def esegui(*comando, **altro):
    print("+", *comando, flush=True)
    subprocess.run(list(map(str, comando)), check=True, **altro)


def prendi(url, commit, dove):
    dove.mkdir(parents=True)
    esegui("git", "init", "-q", dove)
    esegui("git", "-C", dove, "fetch", "-q", "--depth", "1", url, commit)
    esegui("git", "-C", dove, "checkout", "-q", "FETCH_HEAD")


def scarica(nome, fino=None):
    richiesta = urllib.request.Request(
        "https://huggingface.co/%s/resolve/%s/%s" % (MODELLO, REVISIONE, nome),
        headers={} if fino is None else {"Range": "bytes=0-%d" % (fino - 1)})
    with urllib.request.urlopen(richiesta, timeout=120) as r:
        return r.read() if fino is None else r.read(fino)


def squad(dove):
    """SQuAD-it, CC BY-SA 4.0. L'impronta la controlla testi.py."""
    dove.mkdir(parents=True)
    for parte in ("train", "test"):
        nome = "SQuAD_it-%s.json.gz" % parte
        with urllib.request.urlopen(
                "https://raw.githubusercontent.com/crux82/squad-it/master/"
                + nome, timeout=120) as r:
            (dove / nome).write_bytes(r.read())


def file_piccoli(pesi):
    """config, tokenizer e le intestazioni dei pesi, senza i pesi."""
    pesi.mkdir(parents=True)
    for nome in ("config.json", "tokenizer.json"):
        (pesi / nome).write_bytes(scarica(nome))
    with urllib.request.urlopen(
            "https://huggingface.co/api/models/%s/revision/%s"
            % (MODELLO, REVISIONE), timeout=120) as r:
        nomi = [f["rfilename"] for f in json.load(r)["siblings"]]
    tensori = {}
    for nome in (n for n in nomi if n.endswith(".safetensors")):
        lunga = struct.unpack("<Q", scarica(nome, 8))[0]
        testa = json.loads(scarica(nome, 8 + lunga)[8:])
        testa.pop("__metadata__", None)
        tensori.update({k: [v["dtype"], v["shape"]] for k, v in testa.items()})
    (pesi / "tensori.json").write_text(json.dumps(tensori))


def main():
    inizio = time.time()
    gpu = subprocess.run(["nvidia-smi", "-L"], capture_output=True,
                         text=True).stdout.splitlines() \
        if Path("/usr/bin/nvidia-smi").exists() \
        or Path("/opt/bin/nvidia-smi").exists() else []
    print("GPU:", gpu, flush=True)
    prendi("https://github.com/SeraFRA/wwrr.git", COMMIT, LAVORO / "wwrr")
    prendi("https://github.com/NVIDIA-NeMo/Automodel.git", NEMO_COMMIT,
           LAVORO / "nemo")
    esegui(sys.executable, "-m", "pip", "install", "-q",
           "transformers==5.22.2")
    pesi = LAVORO / "pesi"
    file_piccoli(pesi)
    if gpu:
        from huggingface_hub import snapshot_download
        snapshot_download(MODELLO, revision=REVISIONE, local_dir=str(pesi),
                          allow_patterns=["*.safetensors"])
        print("pesi pronti a", round(time.time() - inizio), "s", flush=True)
    squad(LAVORO / "squad")
    codice = LAVORO / "wwrr" / "esperimenti" / "m7b"
    ambiente = dict(os.environ, TOKENIZERS_PARALLELISM="false")
    passi = [["stati.py", "dory" if gpu else "prova", LAVORO / "nemo",
              LAVORO / "squad", USCITA, pesi],
             ["stati.py", "altri", "-", LAVORO / "squad", USCITA]
             + ([] if gpu else ["24"])]
    if gpu:
        passi.append(["traduci.py", USCITA])
    for nome, *argomenti in passi:
        esegui(sys.executable, "-u", codice / nome, *argomenti, env=ambiente,
               timeout=max(60, TETTO - (time.time() - inizio)))
        print(nome, "finito a", round(time.time() - inizio), "s", flush=True)
    print("FINITO in", round(time.time() - inizio), "s")


if __name__ == "__main__":
    main()
