"""Le domande di M7c (docs/M7C.md): costruzione, filtro e controllo.

Insiemi: nuove (400 parafrasi, meta' di Claude e meta' di Mistral), facili (40
domande dirette sulle note di disturbo), vecchie (le 200 parafrasi di M7b) e
legami (le 40 domande L di M7a). Le note di «nuove» e «facili» stanno insieme;
«vecchie» e «legami» usano le raccolte di M7b, uguali a prima.

Uso: python domande.py [USCITA.json]           costruisce e controlla
     python domande.py filtra GREZZO USCITA    tiene le prime 200 righe buone
EXIT 0 valide, 1 no.
"""

import hashlib
import json
import random
import re
import sys
from pathlib import Path

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI.parent / "m7b"))
import testi  # noqa: E402  (mette m7a nel percorso)
import corpus as m7a  # noqa: E402

SEME, PER_AUTORE, FACILI = 20261229, 200, 40


def leggi(percorso, separatore="\t"):
    return [tuple(c.strip() for c in r.split(separatore)) for r in
            Path(percorso).read_text(encoding="utf-8").splitlines()
            if r.strip()]


def difetto(riga, visti):
    """Perche' una riga non va, o None. visti: domande, chiavi e note usate."""
    if len(riga) != 3 or not all(riga):
        return "formato"
    domanda, chiave, nota = riga
    if not domanda.endswith("?"):
        return "non e' una domanda"
    if not re.fullmatch(r"[^\s/]+/[^\s/]+", chiave):
        return "chiave"
    if m7a.radici(domanda) & m7a.radici(chiave + " " + nota):
        return "parole in comune"
    if domanda in visti or chiave in visti or nota in visti:
        return "doppia"
    return None


def gia_usati():
    visti = set()
    for r in testi.costruisci().values():
        visti.update(d["domanda"] for d in r["domande"])
        for n in r["note"]:
            visti.update((n["chiave"], n["valore"]))
    return visti


def tieni(righe, visti):
    buone, scarti = [], []
    for riga in righe:
        perche = difetto(riga, visti)
        if perche:
            scarti.append((perche, riga))
        else:
            buone.append(riga)
            visti.update(riga)
    return buone, scarti


def costruisci():
    visti, errori, coppie = gia_usati(), [], []
    for autore in ("claude", "mistral"):
        buone, scarti = tieni(leggi(QUI / (autore + ".tsv")), visti)
        errori += ["%s: %s: %s" % (autore, p, r) for p, r in scarti]
        if len(buone) != PER_AUTORE:
            errori.append("%s: %d domande" % (autore, len(buone)))
        coppie += [(autore,) + r for r in buone]
    sorte = random.Random(SEME)
    disturbo = m7a.disturbo(400, sorte)
    note = [{"chiave": k, "valore": v} for _, _, k, v in coppie]
    note += [{"chiave": k, "valore": v} for k, v in disturbo]
    # «la lanterna di Amedeo si trova in soffitta»: una sola per coppia.
    dove, facili = {}, []
    for chiave, valore in disturbo:
        if chiave.startswith("oggetti/"):
            dove.setdefault(valore.split(" si trova ")[0], []).append(chiave)
    uniche = sorted(c for c, k in dove.items() if len(k) == 1)
    for cosa in sorte.sample(uniche, min(FACILI, len(uniche))):
        facili.append({"domanda": "dove si trova %s?" % cosa,
                       "giusta": dove[cosa][0]})
    if len(facili) != FACILI:
        errori.append("facili: %d" % len(facili))
    if len({n["chiave"] for n in note}) != len(note):
        errori.append("chiavi doppie")
    sorte.shuffle(note)
    sorte.shuffle(coppie)
    vecchio = testi.costruisci()

    def famiglia(raccolta, f):
        return [{"domanda": d["domanda"], "giusta": d["giusta"]}
                for d in vecchio[raccolta]["domande"] if d["famiglia"] == f]

    return {"note": {"nuove": note, "misura": vecchio["misura"]["note"],
                     "scelta": vecchio["scelta"]["note"]},
            "domande": {
                "facili": {"note": "nuove", "voci": facili},
                "vecchie": {"note": "misura", "voci": famiglia("misura", "P")},
                "legami": {"note": "scelta", "voci": famiglia("scelta", "L")},
                "nuove": {"note": "nuove", "voci": [
                    {"domanda": d, "giusta": k, "autore": a}
                    for a, d, k, _ in coppie]}}}, errori


def filtra(grezzo, uscita):
    # Mistral non deve ripetere nemmeno le domande di Claude.
    visti = gia_usati()
    tieni(leggi(QUI / "claude.tsv"), visti)
    righe = leggi(grezzo, "|")
    buone, scarti = tieni(righe, visti)
    motivi = {}
    for perche, _ in scarti:
        motivi[perche] = motivi.get(perche, 0) + 1
    print("righe %d, buone %d, scarti %s" % (len(righe), len(buone), motivi))
    if len(buone) < PER_AUTORE:
        return 1
    Path(uscita).write_text(
        "".join("\t".join(r) + "\n" for r in buone[:PER_AUTORE]),
        encoding="utf-8", newline="\n")
    return 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "filtra":
        return filtra(sys.argv[2], sys.argv[3])
    dati, errori = costruisci()
    for e in errori:
        print("[RIFIUTATO]", e)
    testo = json.dumps(dati, ensure_ascii=False, indent=1) + "\n"
    print("sha256", hashlib.sha256(testo.encode()).hexdigest())
    if not errori and len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(testo, encoding="utf-8", newline="\n")
    print("DOMANDE: %s" % ("RIFIUTATE" if errori else "VALIDE"))
    return 1 if errori else 0


if __name__ == "__main__":
    sys.exit(main())
