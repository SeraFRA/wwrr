"""Costruisce e controlla i testi di M7b (docs/M7B.md).

Due raccolte separate, ognuna con le sue note:
  scelta  il corpus di M7a (P, T, L) piu' 60 conversazioni nuove (C)
  misura  200 parafrasi (P) e 200 conversazioni (C) nuove, 400 note di disturbo
E le coppie per allenare il traduttore, da SQuAD-it (non copiato nel repo).

Il controllo rifiuta: una parafrasi con una parola in comune con la nota
giusta; una conversazione che ne ha una che non sta anche nella nota sbagliata
abbinata; una nota sbagliata che non attira; un punto interrogativo in una
conversazione; chiavi, note e domande doppie; i conti sbagliati.

Uso: python testi.py [USCITA]     EXIT 0 testi validi, 1 rifiutati.
"""

import gzip
import hashlib
import json
import random
import sys
from pathlib import Path

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI.parent / "m7a"))
import corpus as m7a  # noqa: E402

SEME = 20261228
PARAFRASI, CONVERSAZIONI, PER_SCEGLIERE = 200, 260, 60
IMPARA, TENUTE = 10000, 1000
SQUAD = {
    "train": "75d4d2832961f7a0f76a43d7e919e56a880ccc55de434ec90ae82cd67bec5d25",
    "test": "25986c617cc7d58e82e916755b8a5684e5efae69835332858a6534a304cd293c"}


def righe(nome, colonne):
    campi = [r.split("\t") for r in
             (QUI / nome).read_text(encoding="utf-8").splitlines() if r]
    for c in campi:
        if len(c) != colonne:
            raise SystemExit("%s: riga con %d campi: %s" % (nome, len(c), c))
    return campi


def costruisci():
    sorte = random.Random(SEME)
    parafrasi = righe("parafrasi.tsv", 3)
    conversazioni = righe("conversazioni.tsv", 5)
    sorte.shuffle(conversazioni)

    def aggiungi(raccolta, famiglia, domanda, giusta, *note):
        raccolta["note"] += [{"chiave": k, "valore": v} for k, v in note]
        raccolta["domande"].append({"famiglia": famiglia, "domanda": domanda,
                                    "giusta": giusta})

    vecchio = m7a.costruisci()
    scelta = {"note": list(vecchio["note"]),
              "domande": [{k: d[k] for k in ("famiglia", "domanda", "giusta")}
                          for d in vecchio["domande"]]}
    misura = {"note": [], "domande": []}
    for d, k, v in parafrasi:
        aggiungi(misura, "P", d, k, (k, v))
    for i, (d, k_no, v_no, k, v) in enumerate(conversazioni):
        aggiungi(scelta if i < PER_SCEGLIERE else misura, "C", d, k,
                 (k_no, v_no), (k, v))
    aggiunte = m7a.disturbo(400, sorte)
    misura["note"] += [{"chiave": k, "valore": v} for k, v in aggiunte]
    sorte.shuffle(scelta["note"])
    sorte.shuffle(misura["note"])
    return {"scelta": scelta, "misura": misura}


def controlla(testi):
    errori = []
    for d, k, v in righe("parafrasi.tsv", 3):
        comuni = m7a.radici(d) & m7a.radici(k + " " + v)
        if comuni:
            errori.append("parole in comune %s: %s" % (sorted(comuni), d))
    for d, k_no, v_no, k, v in righe("conversazioni.tsv", 5):
        detto, sbagliata = m7a.radici(d), m7a.radici(k_no + " " + v_no)
        soli = (detto & m7a.radici(k + " " + v)) - sbagliata
        if soli:
            errori.append("la nota giusta si tradisce %s: %s"
                          % (sorted(soli), d))
        if not detto & sbagliata:
            errori.append("nota sbagliata che non attira: %s" % d)
        if "?" in d:
            errori.append("conversazione che chiede: %s" % d)
    conti = {"scelta": {"P": 200, "T": 100, "L": 40, "C": PER_SCEGLIERE},
             "misura": {"P": PARAFRASI, "C": CONVERSAZIONI - PER_SCEGLIERE}}
    for nome, raccolta in testi.items():
        chiavi = [n["chiave"] for n in raccolta["note"]]
        valori = [n["valore"] for n in raccolta["note"]]
        domande = [d["domanda"] for d in raccolta["domande"]]
        for voci in (chiavi, valori, domande):
            if len(set(voci)) != len(voci):
                errori.append("%s: voci doppie" % nome)
        for d in raccolta["domande"]:
            if d["giusta"] not in chiavi:
                errori.append("%s: manca la nota %s" % (nome, d["giusta"]))
        avuti = {}
        for d in raccolta["domande"]:
            avuti[d["famiglia"]] = avuti.get(d["famiglia"], 0) + 1
        if avuti != conti[nome]:
            errori.append("%s: conti %s" % (nome, avuti))
    return errori


def coppie(cartella):
    """(impara, tenute): liste di (domanda, paragrafo), un paragrafo una volta.
    Le tenute vengono dagli articoli di prova, mai visti in allenamento."""
    fuori, visti = {}, set()
    for parte, quante in (("train", IMPARA), ("test", TENUTE)):
        grezzo = (Path(cartella) / ("SQuAD_it-%s.json.gz" % parte)).read_bytes()
        if hashlib.sha256(grezzo).hexdigest() != SQUAD[parte]:
            raise SystemExit("SQuAD-it %s: impronta diversa" % parte)
        sorte = random.Random(SEME)
        elenco = []
        for articolo in json.loads(gzip.decompress(grezzo))["data"]:
            for p in articolo["paragraphs"]:
                testo = " ".join(p["context"].split())
                domande = [" ".join(q["question"].split()) for q in p["qas"]]
                domande = [d for d in domande if len(d) >= 15]
                if testo in visti or len(testo) < 100 or not domande:
                    continue
                visti.add(testo)
                elenco.append((sorte.choice(domande), testo))
        fuori[parte] = sorte.sample(elenco, quante)
    return fuori["train"], fuori["test"]


def impronta(testi):
    testo = json.dumps(testi, ensure_ascii=False, indent=1) + "\n"
    return testo, hashlib.sha256(testo.encode()).hexdigest()


def main():
    testi = costruisci()
    errori = controlla(testi)
    for e in errori:
        print("[RIFIUTATO]", e)
    testo, sha = impronta(testi)
    for nome, r in testi.items():
        print("%s: note %d, domande %d" % (nome, len(r["note"]),
                                           len(r["domande"])))
    print("sha256", sha)
    if not errori and len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(testo, encoding="utf-8", newline="\n")
    print("TESTI: %s" % ("RIFIUTATI" if errori else "VALIDI"))
    return 1 if errori else 0


if __name__ == "__main__":
    sys.exit(main())
