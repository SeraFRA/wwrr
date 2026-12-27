"""Costruisce e controlla il corpus di M7a (docs/M7A.md, sezione 4).

Tre famiglie: P parafrasi, T trappola, L legame, piu' 400 note di disturbo.
Le risposte di L sono note dello stesso generatore del disturbo, abbinate a
sorte: nel testo il nesso non puo' esserci, per costruzione.

Il controllo rifiuta una domanda P o T che ha una parola in comune con la nota
giusta (radice di cinque lettere, articoli e simili esclusi), le chiavi doppie,
le note doppie e i conti sbagliati.

Uso: python corpus.py [USCITA]     EXIT 0 corpus valido, 1 rifiutato.
"""

import hashlib
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

QUI = Path(__file__).resolve().parent
SEME = 20261227
CONTI = {"P": 200, "T": 100, "L": 40}
DISTURBO = 400

VUOTE = set("""a ad agli ai al alla alle allo anche ancora c che chi ci come con
cosa cui d da dagli dai dal dalla dalle dallo degli dei del della delle dello
di dove due e ed era fa ha hanno i il in io l la le lo ma mai mi ne nei nel
nella nelle nello noi non nostra nostre nostri nostro o ogni per perche piu
prima qual quale quali quando quanta quante quanti quanto quasi quella quello
questo se si sia solo sono su sua sue sugli sui sul sulla sulle sullo suo suoi
tra tutti tutto un una uno va viene voi abbiamo ho""".split())

# Pezzi del disturbo: chiave, frase, e due elenchi da incrociare.
NOMI = ["Amedeo", "Brigida", "Cirillo", "Delfina", "Ermete", "Fedora",
        "Gerardo", "Iolanda", "Lamberto", "Mafalda", "Nestore", "Oriana",
        "Primo", "Quinto", "Romilda", "Saverio", "Tosca", "Umberto",
        "Vilma", "Zoe"]
COSE = ["la lanterna", "il barattolo", "la cornice", "il binocolo",
        "la clessidra", "il cavatappi", "la pergamena", "il gomitolo",
        "la conchiglia", "il mappamondo", "la bussola", "il tagliacarte",
        "la teiera", "il paralume", "la cartolina", "il ventaglio",
        "la calamita", "il segnalibro", "la campana", "il metronomo"]
LUOGHI = ["sul comodino", "nella scatola di latta", "accanto alla stufa",
          "in soffitta", "sotto la panca", "vicino al lucernario",
          "nel cesto di vimini", "in fondo al baule", "sulla madia",
          "dentro lo zaino verde"]
CORNICI = [
    ("oggetti", "{cosa} di {nome} si trova {luogo}"),
    ("pensieri", "a {nome} piace guardare {cosa} quando piove"),
    ("disegni", "schizzo a carboncino: {cosa} {luogo}"),
    ("sogni", "{nome} cercava {cosa} e trovava soltanto nebbia"),
    ("fotografie", "scatto sfocato, {nome} con {cosa}"),
    ("racconti", "incipit: «{nome} posò {cosa} {luogo}»"),
]


def leggi(nome, colonne):
    righe = (QUI / nome).read_text(encoding="utf-8").splitlines()
    campi = [r.split("\t") for r in righe if r]
    for c in campi:
        if len(c) != colonne:
            raise SystemExit("%s: riga con %d campi: %s" % (nome, len(c), c))
    return campi


def radici(testo):
    piano = unicodedata.normalize("NFD", testo.lower())
    piano = "".join(c for c in piano if unicodedata.category(c) != "Mn")
    parole = re.findall(r"[a-z0-9]+", piano)
    return {p[:5] for p in parole if p not in VUOTE and len(p) > 1}


def disturbo(quante, sorte):
    fatte = {}
    while len(fatte) < quante:
        tipo, frase = sorte.choice(CORNICI)
        valore = frase.format(nome=sorte.choice(NOMI), cosa=sorte.choice(COSE),
                              luogo=sorte.choice(LUOGHI))
        fatte.setdefault(valore, tipo)
    return [("%s/%03d" % (tipo, i), valore)
            for i, (valore, tipo) in enumerate(fatte.items())]


def costruisci():
    sorte = random.Random(SEME)
    note, domande = [], []
    for d, chiave, valore in leggi("parafrasi.tsv", 3):
        note.append((chiave, valore))
        domande.append(("P", d, chiave))
    for d, k_trappola, v_trappola, chiave, valore in leggi("trappole.tsv", 5):
        note += [(k_trappola, v_trappola), (chiave, valore)]
        domande.append(("T", d, chiave))
    sparse = disturbo(DISTURBO + CONTI["L"], sorte)
    note += sparse
    legami = leggi("legami.tsv", 3)
    for (d, k_nominata, v_nominata), (chiave, _) in zip(
            legami, sorte.sample(sparse, len(legami))):
        note.append((k_nominata, v_nominata))
        domande.append(("L", d, chiave))
    sorte.shuffle(note)
    # Meta' di P e di T serve a scegliere la variante, meta' a misurarla.
    fuori = []
    for famiglia in "PTL":
        gruppo = [x for x in domande if x[0] == famiglia]
        sorte.shuffle(gruppo)
        for i, (_, d, chiave) in enumerate(gruppo):
            uso = "misura" if famiglia == "L" or i % 2 else "scelta"
            fuori.append({"famiglia": famiglia, "uso": uso, "domanda": d,
                          "giusta": chiave})
    return {"note": [{"chiave": k, "valore": v} for k, v in note],
            "domande": fuori}


def controlla(corpus):
    errori = []
    chiavi = [n["chiave"] for n in corpus["note"]]
    valori = [n["valore"] for n in corpus["note"]]
    domande = [d["domanda"] for d in corpus["domande"]]
    for nome, voci in (("chiave", chiavi), ("nota", valori),
                       ("domanda", domande)):
        for v in sorted({v for v in voci if voci.count(v) > 1}):
            errori.append("%s doppia: %s" % (nome, v))
    per_chiave = dict(zip(chiavi, valori))
    for famiglia, attese in CONTI.items():
        n = sum(d["famiglia"] == famiglia for d in corpus["domande"])
        if n != attese:
            errori.append("famiglia %s: %d domande, attese %d"
                          % (famiglia, n, attese))
    for d in corpus["domande"]:
        nota = "%s %s" % (d["giusta"], per_chiave[d["giusta"]])
        comuni = radici(d["domanda"]) & radici(nota)
        if comuni:
            errori.append("%s, parole in comune %s: %s | %s" % (
                d["famiglia"], sorted(comuni), d["domanda"], nota))
    # In T e in L la nota che nomina la persona deve davvero attirare.
    for nome, colonne in (("trappole.tsv", 5), ("legami.tsv", 3)):
        for riga in leggi(nome, colonne):
            if not radici(riga[0]) & radici(riga[1] + " " + riga[2]):
                errori.append("trappola che non attira: %s" % riga[0])
    return errori


def main():
    corpus = costruisci()
    errori = controlla(corpus)
    for e in errori:
        print("[RIFIUTATO]", e)
    testo = json.dumps(corpus, ensure_ascii=False, indent=1) + "\n"
    print("note %d, domande %d, sha256 %s" % (
        len(corpus["note"]), len(corpus["domande"]),
        hashlib.sha256(testo.encode()).hexdigest()))
    if not errori and len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(testo, encoding="utf-8", newline="\n")
    print("CORPUS: %s" % ("RIFIUTATO" if errori else "VALIDO"))
    return 1 if errori else 0


if __name__ == "__main__":
    sys.exit(main())
