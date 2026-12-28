"""Misura M8 sulle note vere (docs/M8.md). Stampa solo conteggi e percentuali.

Uso: python misura_vere.py CASI.json VETTORI TRADUTTORI.npz PREFETCH [USCITA]
VETTORI: uscita di leggi_vere.py. PREFETCH: m7a/prefetch_ddbb compilato con ddbb
d6d1d7b. EXIT 0 controlli verdi e risultati letti, 1 controlli rossi.
"""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI.parent / "m7c"))
import domande  # noqa: E402
from giudica import DOMANDE, IMPRONTA, LETTORI  # noqa: E402
from misura import mcnemar  # noqa: E402

sys.path.insert(0, str(QUI))
from casi import K, MINIMO, carica, nota, piu_lette  # noqa: E402

MESCOLATE = 200
RIGA = 4000  # byte: prefetch_ddbb legge righe da 4096


def punti(x, note):
    """Una riga di punteggi per domanda, come in m7d/misura_unione.py."""
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    s = x @ (note / np.linalg.norm(note, axis=1, keepdims=True)).T
    scarto = s.std(1, keepdims=True)
    return (s - s.mean(1, keepdims=True)) / np.where(scarto > 0, scarto, 1)


def prefetch(programma, caso):
    with tempfile.TemporaryDirectory() as d:
        note, domanda = Path(d) / "note", Path(d) / "domanda"
        note.write_bytes("".join("%s\t%d\n" % (
            n["chiave"], len(n["valore"].encode()))
            for n in caso["note"]).encode())
        riga = " ".join(caso["messaggio"].split()).encode()[:RIGA]
        domanda.write_bytes(riga.decode(errors="ignore").encode() + b"\n")
        esce = subprocess.run([programma, str(note), str(domanda)],
                              capture_output=True, check=True).stdout
    return [k for k in esce.decode().rstrip("\r\n").split("\t") if k][:K]


def main():
    casi = carica(sys.argv[1])
    cartella, pesi = Path(sys.argv[2]), Path(sys.argv[3])
    if hashlib.sha256(pesi.read_bytes()).hexdigest() != IMPRONTA:
        raise SystemExit("traduttori diversi da quelli di M7b")
    matrici = np.load(pesi)
    dati, errori = domande.costruisci()
    testo = json.dumps(dati, ensure_ascii=False, indent=1) + "\n"
    if errori or hashlib.sha256(testo.encode()).hexdigest() != DOMANDE:
        raise SystemExit("domande diverse da quelle fissate")

    def traduci(lettore, x):
        t = LETTORI[lettore][1]
        return x @ matrici[t + "|W"].T + matrici[t + "|b"]

    esiti = {}

    def soglia(nome, ok, testo):
        esiti[nome] = {"verde": bool(ok), "testo": testo}
        print("  [%s] %s %s" % ("OK" if ok else "ROSSO", nome, testo))
        return bool(ok)

    def quota(c):
        return 100.0 * float(np.mean(c))

    def fine(messaggio, codice):
        if len(sys.argv) > 5:
            Path(sys.argv[5]).write_text(json.dumps(
                esiti, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(messaggio)
        return codice

    # C1: M7d rifatto con i modelli di questo PC.
    prova = np.load(cartella / "m7d.npz")
    voci = dati["domande"]["nuove"]["voci"]
    posto = {n["chiave"]: i for i, n in enumerate(dati["note"]["nuove"])}
    giuste = np.array([posto[v["giusta"]] for v in voci])
    e = punti(traduci("e5 tradotto", prova["e5"]), prova["note"])
    q = punti(traduci("qwen", prova["qwen"]), prova["note"])

    def m7d(s):
        propria = s[np.arange(len(s)), giuste]
        return quota((s >= propria[:, None]).sum(1) <= K)

    controlli = [
        soglia("C1 " + nome, abs(m7d(s) - atteso) <= 0.5,
               "%.2f%%, atteso %.2f" % (m7d(s), atteso))
        for nome, s, atteso in (("qwen + e5", q + e, 33.25),
                                ("e5 tradotto", e, 26.0))]
    controlli.append(soglia("C2", len(casi) >= MINIMO, "%d casi" % len(casi)))

    vettori = np.load(cartella / "casi.npz")
    riga = {t: i for i, t in enumerate(sorted(
        {nota(n) for c in casi for n in c["note"]}))}
    if len(riga) != len(vettori["note"]) or len(casi) != len(vettori["e5"]):
        raise SystemExit("vettori di altri casi")
    te = traduci("e5 tradotto", vettori["e5"])
    tq = traduci("qwen", vettori["qwen"])
    sorte = np.random.default_rng(domande.SEME)
    elenchi, a_caso = [], []
    for i, c in enumerate(casi):
        chiavi = [n["chiave"] for n in c["note"]]
        n = vettori["note"][[riga[nota(x)] for x in c["note"]]]
        pe, pq = punti(te[i:i + 1], n)[0], punti(tq[i:i + 1], n)[0]

        def ordine(s):
            return [chiavi[j] for j in np.argsort(-s, kind="stable")]

        unione, lette = ordine(pe + pq), piu_lette(c)
        insieme = lette[:2] + [k for k in unione if k not in lette[:2]]
        elenchi.append({"e5 tradotto": ordine(pe), "qwen": ordine(pq),
                        "qwen + e5": unione, "piu' lette": lette,
                        "2 piu' lette + 2 di qwen + e5": insieme})
        # Note mescolate: ogni chiave prende il vettore di un'altra.
        aperte = np.isin(chiavi, c["aperte"])
        a_caso.append(np.mean([
            aperte[sorte.permutation(len(chiavi))[
                np.argsort(-(pe + pq), kind="stable")[:K]]].any()
            for _ in range(MESCOLATE)]))

    def colpi(elenco):
        return np.array([bool(set(p[:K]) & set(c["aperte"]))
                         for p, c in zip(elenco, casi)])

    presi = {l: colpi([p[l] for p in elenchi]) for l in elenchi[0]}
    unione, caso = quota(presi["qwen + e5"]), quota(a_caso)
    controlli.append(soglia("C3", unione > 0 and caso <= unione / 2,
                            "note mescolate %.1f%%, vere %.1f%%"
                            % (caso, unione)))
    if not all(controlli):
        return fine("CONTROLLI ROSSI: nessun verdetto", 1)

    presi["prefetch"] = colpi([prefetch(sys.argv[4], c) for c in casi])
    rare = ~presi["piu' lette"]
    print("%-32s %7s %18s" % ("lettore", "tutti",
                              "fuori dalle solite"))
    esiti["tabella"] = {"a caso": [caso, None]}
    for l, c in presi.items():
        r = [quota(c), quota(c[rare]) if rare.any() else None]
        esiti["tabella"][l] = r
        print("%-32s %7.1f %18s" % (
            l, r[0], "-" if r[1] is None else "%.1f" % r[1]))
    print("casi fuori dalle solite: %d su %d" % (rare.sum(), len(casi)))

    def sopra(nome, a, b, minimo):
        d = quota(presi[a]) - quota(presi[b])
        p = mcnemar(presi[a], presi[b])
        soglia(nome, d >= minimo and p < 0.01,
               "%s su %s: %+.1f, p=%.2g" % (a, b, d, p))

    soglia("V1", unione >= 25, "qwen + e5: %.1f%%" % unione)
    sopra("V2", "qwen + e5", "prefetch", 10)
    sopra("V3", "qwen + e5", "e5 tradotto", 4)
    sopra("V4", "2 piu' lette + 2 di qwen + e5", "piu' lette", 4)
    esiti["tempi"] = json.loads((cartella / "tempi.json").read_text())
    print("secondi per messaggio:", esiti["tempi"])
    return fine("CONTROLLI VERDI, risultati letti una volta", 0)


if __name__ == "__main__":
    sys.exit(main())
