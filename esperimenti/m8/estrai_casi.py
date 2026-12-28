"""Dalle trascrizioni ridotte di Vibe ai casi di M8 (docs/M8.md, casi.py).

Legge soltanto, e stampa solo conteggi. L'uscita contiene testi veri: resta sul
PC di chi la crea.

Uso: python estrai_casi.py VOCI.jsonl SESSIONI CASI.json
VOCI: una riga per voce, {"s": sessione, "e": voce}, solo sessioni di ddbb.
SESSIONI: la cartella di Vibe con SESSIONE/meta.json, letta per sapere quali
sessioni sono state avviate da un agente.

Regole:
- un messaggio e' di fra se non viene da sessioni importate, sottoagenti,
  sessioni avviate da agenti, altre sessioni, giri programmati, riga di comando,
  e se non e' uguale a un testo lanciato da un agente. Le compattazioni non sono
  messaggi. Le voci ripetute nella stessa sessione contano una volta, l'ultima;
- le aperture di un messaggio finiscono al messaggio successivo di fra nella
  stessa sessione; quelli automatici in mezzo non le interrompono;
- la memoria si ricostruisce da tutte le sessioni, sottoagenti compresi. Le
  scadenze (ttl) sono ignorate e contate.
"""

import json
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

PREFISSO = "mcp_motore."
SCRIVE = {"put", "scrivi", "write"}
CANCELLA = {"del", "delete", "forget", "dimentica"}
LEGGE = {"get", "leggi"}
LANCI = {"vibe.start_session", "vibe.send_to_session"}


def carica_voci(percorso):
    """Le voci senza ripetizioni: di ognuna resta la versione piu' recente."""
    voci = {}
    with open(percorso, encoding="utf-8") as f:
        for riga in f:
            r = json.loads(riga)
            e = r.get("e")
            if not e:
                continue
            k = (r["s"], e["id"])
            if k not in voci or (e.get("updatedAt", 0)
                                 >= voci[k].get("updatedAt", 0)):
                voci[k] = e
    return voci


def testo(e):
    return "".join(c.get("text", "") for c in e.get("content") or []
                   if isinstance(c, dict))


def di_agente(sessione, cartella):
    if sessione.startswith("child"):
        return True
    m = json.loads((Path(cartella) / sessione / "meta.json")
                   .read_text(encoding="utf-8"))
    return bool(m.get("started_by_session_id")
                or m.get("spawned_by_session_id"))


def messaggi(voci, agenti, conta):
    """I messaggi di fra, e i loro orari per ogni sessione."""
    lanci = {x.strip() for e in voci.values()
             if e["type"] == "effect" and e["detail"]["toolName"] in LANCI
             for x in (e["detail"].get("input") or {}).values()
             if isinstance(x, str) and len(x) > 20}
    fra, confini = [], defaultdict(list)
    for (s, i), e in voci.items():
        if e["type"] != "message" or e.get("role") != "user":
            continue
        if e.get("source") == "harness":
            conta["esclusi: importati"] += 1
            continue
        tipi = {x.get("type") for x in
                (e.get("userDisplayContent") or {}).get("content", [])}
        t = testo(e)
        if s in agenti:
            conta["esclusi: sottoagenti o avviati da agenti"] += 1
        elif "vibe.session_message" in tipi:
            conta["esclusi: messaggi fra sessioni"] += 1
        elif "vibe.scheduled_loop" in tipi:
            conta["esclusi: giri programmati"] += 1
        elif t.strip() in lanci:
            conta["esclusi: uguali a un lancio"] += 1
        elif i.startswith("message-"):
            conta["esclusi: riga di comando"] += 1
        elif not t.strip():
            conta["esclusi: vuoti"] += 1
        else:
            conta["messaggi di fra"] += 1
            fra.append((e["createdAt"], s, t))
            confini[s].append(e["createdAt"])
    for v in confini.values():
        v.sort()
    return sorted(fra), confini


def operazioni(voci, agenti, conta):
    """Scritture e cancellazioni di tutti, letture delle sessioni principali."""
    cambi, letture = [], []
    for (s, _), e in voci.items():
        if e["type"] != "effect":
            continue
        nome = e["detail"]["toolName"]
        uscita = (e.get("state") or {}).get("output") or {}
        if not nome.startswith(PREFISSO) or uscita.get("type") != "success":
            continue
        verbo, a = nome[len(PREFISSO):], e["detail"].get("input") or {}
        chiave, quando = a.get("key", a.get("chiave")), e["createdAt"]
        if verbo in SCRIVE:
            valore = a.get("value", a.get("valore"))
            conta["scritture"] += 1
            conta["scritture con scadenza"] += bool(a.get("ttl"))
            cambi.append((quando, chiave, valore or ""))
        elif verbo in CANCELLA:
            conta["cancellazioni (%s)" % verbo] += 1
            cambi.append((quando, chiave, None))
        elif verbo in LEGGE and s not in agenti:
            try:
                r = json.loads(testo(uscita))
            except ValueError:
                r = None
            if isinstance(r, dict) and r.get("value", r.get("valore")):
                conta["letture riuscite"] += 1
                letture.append((quando, s, chiave))
            else:
                conta["letture a vuoto"] += 1
    return (sorted(cambi, key=lambda x: x[0]),
            sorted(letture, key=lambda x: x[0]))


def memoria(cambi, quando):
    """Le note vive prima di quando, dalla scritta piu' di recente."""
    vive = {}
    for t, chiave, valore in cambi:
        if t >= quando:
            break
        vive.pop(chiave, None)
        if valore is not None:
            vive[chiave] = valore
    return [{"chiave": k, "valore": v} for k, v in reversed(vive.items())]


def costruisci(voci, cartella):
    conta = Counter()
    agenti = {s for s in {s for s, _ in voci} if di_agente(s, cartella)}
    fra, confini = messaggi(voci, agenti, conta)
    cambi, letture = operazioni(voci, agenti, conta)
    casi = []
    for quando, s, t in fra:
        dopo = bisect_right(confini[s], quando)
        fine = (confini[s][dopo] if dopo < len(confini[s]) else float("inf"))
        aperte = list(dict.fromkeys(k for w, z, k in letture
                                    if z == s and quando <= w < fine))
        if not aperte:
            continue
        conta["messaggi con una lettura"] += 1
        note = memoria(cambi, quando)
        vive = {n["chiave"] for n in note}
        if not vive & set(aperte):
            conta["scartati: solo note nate dopo"] += 1
            continue
        casi.append({"messaggio": t, "note": note,
                     "aperte": [k for k in aperte if k in vive],
                     "lette": [k for w, _, k in letture if w < quando]})
    conta["casi"] = len(casi)
    return casi, conta


def main():
    casi, conta = costruisci(carica_voci(sys.argv[1]), sys.argv[2])
    Path(sys.argv[3]).write_text(json.dumps(casi, ensure_ascii=False),
                                 encoding="utf-8")
    for nome in sorted(conta):
        print("%5d %s" % (conta[nome], nome))
    return 0


if __name__ == "__main__":
    sys.exit(main())
