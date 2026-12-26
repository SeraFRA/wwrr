#!/usr/bin/env python3
"""Gate C7 di M6 (docs/M6.md): la chat, dal programma vero.

Scrive in un solo `wwrr --chat` tutte le conversazioni della fixture, separate
da /nuova: id generati e testo su stdout devono essere quelli del riferimento,
e ogni pezzo arrivato e' UTF-8 completo. Poi istruzioni, conversazione piena e
rifiuti.

Uso: python strumenti/prova_chat_programma.py ESEGUIBILE DIR CHAT RIFERIMENTO
EXIT 0 verde, 1 rosso.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

falliti = 0


def controlla(ok, nome, dettaglio=""):
    global falliti
    falliti += not ok
    print("  %s %s %s" % ("[OK]     " if ok else "[FALLITO]", nome,
                          "" if ok else dettaglio), flush=True)


def lancia(exe, arg, righe):
    with tempfile.TemporaryFile() as ingresso, tempfile.TemporaryFile() as err:
        ingresso.write("".join(r + "\n" for r in righe).encode("utf-8"))
        ingresso.seek(0)
        p = subprocess.Popen([exe, "--chat", *arg], stdin=ingresso,
                             stdout=subprocess.PIPE, stderr=err)
        pezzi = []
        while True:
            b = os.read(p.stdout.fileno(), 65536)
            if not b:
                break
            pezzi.append(b)
        p.stdout.close()
        rc = p.wait()
        err.seek(0)
        return rc, pezzi, err.read().decode("utf-8", "replace")


def interi(pezzi):
    try:
        for b in pezzi:
            b.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def main():
    if len(sys.argv) != 5:
        print(__doc__, file=sys.stderr)
        return 2
    exe, modello = os.path.abspath(sys.argv[1]), sys.argv[2]
    dati = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))["chat"]
    rif = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8"))
    n = str(rif["max_token"])

    righe, turni = [], [t for c in rif["chat"] for t in c]
    for messaggi in dati:
        righe += [*messaggi, "/nuova"]
    rc, pezzi, err = lancia(exe, ["-m", modello, "-n", n, "--id"], righe)
    ids = [[int(x) for x in r.split("generati:")[1].split()]
           for r in err.splitlines() if "generati:" in r]
    # il token di fine lo riconosce chat.c: non arriva a chi stampa
    attesi = [t["generati"][:-1] if t["finito"] else t["generati"] for t in turni]
    controlla(rc == 0 and ids == attesi, "C7 id di %d risposte" % len(turni),
              "rc=%d %s" % (rc, err[-300:]))
    controlla(b"".join(pezzi) ==
              "".join(t["testo"] + "\n" for t in turni).encode("utf-8"),
              "C7 testo uguale al riferimento")
    controlla(interi(pezzi), "C7 mai mezzo carattere")
    controlla(err.count("risposta fermata") == sum(not t["finito"] for t in turni),
              "C7 le risposte tagliate sono segnalate")

    # Tre "Ciao" con risposte da un token occupano 32 + 13 + 13 = 58 posti: in
    # 58 entrano tutti, in 57 il terzo no. Il bordo esatto, da entrambi i lati.
    for contesto, avvisi in ((58, 0), (57, 1)):
        rc, pezzi, err = lancia(exe, ["-m", modello, "-n", "1",
                                      "-c", str(contesto)],
                                ["Ciao", "Ciao", "Ciao", "/nuova", "Ciao",
                                 "/esci", "mai letto"])
        controlla(rc == 0 and err.count("conversazione piena") == avvisi
                  and err.count("risposta fermata") == 4 - avvisi
                  and err.count("tu> ") == 6,
                  "C6 conversazione piena, contesto %d: avvisi attesi %d"
                  % (contesto, avvisi), err[-300:])
    for nome, arg in (("testo insieme a --chat", ["ciao"]),
                      ("-c 0", ["-c", "0"]),
                      ("opzione di M5", ["--speciali"])):
        rc, pezzi, _ = lancia(exe, ["-m", modello, *arg], [])
        controlla(rc == 2 and not pezzi, "rifiuto: %s" % nome, "rc=%d" % rc)
    rc, pezzi, _ = lancia(exe, ["-m", modello, "-c", "2000000"], [])
    controlla(rc == 1 and not pezzi, "rifiuto: contesto oltre il modello")
    rc, pezzi, _ = lancia(exe, ["-m", modello], [])
    controlla(rc == 0 and not pezzi, "nessun messaggio: chiude e basta")
    print("ESITO programma chat: %s" % ("ROSSO" if falliti else "VERDE"))
    return 1 if falliti else 0


if __name__ == "__main__":
    sys.exit(main())
