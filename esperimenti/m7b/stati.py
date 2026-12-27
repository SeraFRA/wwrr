"""Estrae gli stati e i vettori di M7b (docs/M7B.md).

Riusa il Lettore di M7a. Una cosa cambia: il Gated DeltaProduct di riferimento
scorre un token per volta e una sequenza per volta. Qui le sequenze di un lotto
avanzano insieme, con gli stessi conti; S1 confronta i logits con quelli del
ciclo di riferimento.

Uso: python stati.py prova|dory NEMO SQUAD USCITA PESI
     python stati.py altri      -    SQUAD USCITA [quante]
  prova  modello minuscolo a caso, CPU: collauda tutto il percorso
  dory   pesi veri, due GPU: dory.npz, frasi.json, rapporto.json
  altri  e5-small e Qwen2.5-0.5B-Instruct: e5.npz, qwen.npz. Legge frasi.json
EXIT 0 verde, 1 rosso.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import testi

import estrai  # noqa: E402  (da m7a, messo nel percorso da testi)

GIRI = 4
FRASE_MAX = 24
TOKEN_LOTTO = 6000
QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
QWEN_REV = "7ae557604adf67be50417f59c2c2f167def9a775"
RICHIESTA = """\
Leggi il messaggio e scrivi che cosa conviene cercare negli appunti.

Messaggio: quanto è alto l'armadio della nonna?
Appunto utile: misure dei mobili della nonna

Messaggio: Ho ordinato trenta rose per Liliana, arrivano in ufficio da lei.
Appunto utile: gusti e allergie di Liliana sui fiori

Messaggio: %s
Appunto utile:"""


def gdp_a_schiera(query, key, value, log_decay, beta, cu_seqlens,
                  initial_state, output_final_state, cp_context):
    """_gdp_loop di NVIDIA con le sequenze del lotto affiancate."""
    from nemo_automodel.components.models.dory2 import gdp
    if initial_state is not None or output_final_state or cp_context:
        raise ValueError("a_schiera: solo sequenze intere, senza memoria")
    token, teste_k, dim_k = query.shape
    passi = key.shape[0] // token
    teste_v, dim_v = value.shape[1:]
    gruppi = teste_v // teste_k
    inizi = cu_seqlens[:-1].long()
    lunghe = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
    q = gdp._l2_normalize(query.float()) * dim_k ** -0.5
    k = gdp._l2_normalize(key.float()).view(token, passi, teste_k, dim_k)
    v = value.float().view(token, passi, teste_v, dim_v)
    b = beta.float().view(token, passi, teste_v)
    decade = log_decay.float().exp()
    # Le piu' lunghe davanti: a ogni passo le vive sono le prime.
    ordine = torch.argsort(lunghe, descending=True, stable=True)
    inizi, lunghe = inizi[ordine], lunghe[ordine]
    vive_a = [int((lunghe > t).sum()) for t in range(int(lunghe[0]))]
    stato = q.new_zeros(len(lunghe), teste_v, dim_k, dim_v)
    uscita = q.new_zeros(token, teste_v, dim_v)
    for t, vive in enumerate(vive_a):
        qui = inizi[:vive] + t
        s = stato[:vive] * decade[qui][..., None, None]
        for passo in range(passi):
            chiave = k[qui, passo].repeat_interleave(gruppi, dim=1)
            s = gdp._delta_update(s, chiave, v[qui, passo], b[qui, passo])
        stato = s
        uscita[qui] = torch.einsum(
            "shk,shkv->shv", q[qui].repeat_interleave(gruppi, dim=1), s)
    return uscita.to(value.dtype), None


class Lettore(estrai.Lettore):
    def __init__(self, *args):
        super().__init__(*args)
        from nemo_automodel.components.models.dory2 import gdp
        self.nuclei, self.lento = gdp._KERNELS, gdp._KERNELS["torch"]
        self.nuclei["torch"] = gdp_a_schiera
        self.finale = None
        self.modello.model.norm_f.register_forward_hook(
            lambda _m, _a, uscita: setattr(self, "finale", uscita.detach()))

    @torch.inference_mode()
    def scorri(self, righe):
        """Solo gli stati e l'uscita finale: niente logits su ogni token."""
        lungo = max(map(len, righe))
        ids = torch.zeros(len(righe), lungo, dtype=torch.long)
        maschera = torch.zeros_like(ids)
        for i, r in enumerate(righe):
            ids[i, :len(r)] = torch.tensor(r)
            maschera[i, :len(r)] = 1
        self.stati, self.imponi, self.giri = [], None, GIRI
        self.modello(input_ids=ids.to(self.primo),
                     attention_mask=maschera.to(self.primo),
                     num_loops=GIRI, compute_logits=False)
        if len(self.stati) != GIRI + 1:
            raise ValueError("stati letti: %d" % len(self.stati))
        return self.stati, self.finale

    @torch.inference_mode()
    def scrivi(self, righe, fine, massimo):
        """Continua ogni riga, greedy, fino a un a capo o a `massimo` token."""
        righe = [list(r) for r in righe]
        nuovi = [[] for _ in righe]
        vivi = list(range(len(righe)))
        for _ in range(massimo):
            _, finale = self.scorri([righe[i] for i in vivi])
            ultimi = np.cumsum([len(righe[i]) for i in vivi]) - 1
            logits = self.modello.lm_head(
                finale[torch.as_tensor(ultimi, device=finale.device)])
            ancora = []
            for i, t in zip(vivi, logits.argmax(-1).tolist()):
                righe[i].append(t)
                nuovi[i].append(t)
                if not fine(nuovi[i]):
                    ancora.append(i)
            vivi = ancora
            if not vivi:
                break
        return nuovi


def lotti(righe, tetto=TOKEN_LOTTO, massimo=128):
    """Indici a lotti, per lunghezza, con al massimo `tetto` token."""
    lotto = []
    for i in sorted(range(len(righe)), key=lambda i: (len(righe[i]), i)):
        if lotto and (len(lotto) == massimo
                      or (len(lotto) + 1) * len(righe[i]) > tetto):
            yield lotto
            lotto = []
        lotto.append(i)
    if lotto:
        yield lotto


def stati_di(lettore, righe, media):
    """{variante: [testi, canali]} per i giri 1 e 4."""
    fuori = {}
    for lotto in lotti(righe):
        stati, _ = lettore.scorri([righe[i] for i in lotto])
        lunghezze = [len(righe[i]) for i in lotto]
        fine = np.cumsum(lunghezze)
        for giro in (1, GIRI):
            s = stati[giro].float()
            ultimi = s[torch.as_tensor(fine - 1, device=s.device)]
            pezzi = {"giro%d ultimo" % giro: ultimi}
            if media:
                pezzi["giro%d media" % giro] = torch.stack(
                    [p.mean(0) for p in s.split(lunghezze)])
            for nome, x in pezzi.items():
                if nome not in fuori:
                    fuori[nome] = np.zeros((len(righe), x.shape[1]),
                                           np.float32)
                fuori[nome][lotto] = x.cpu().numpy()
    return fuori


def raccogli(squad, quante=None):
    """I testi da leggere, per insieme. Le domande L «copiate» portano in coda
    la risposta: servono alla controprova di S5."""
    raccolte = testi.costruisci()
    if testi.controlla(raccolte):
        raise SystemExit("testi rifiutati")
    impara, tenute = testi.coppie(squad)
    domande = {"impara": [d for d, _ in impara],
               "tenute": [d for d, _ in tenute]}
    note = {"impara": [p for _, p in impara], "tenute": [p for _, p in tenute]}
    for nome, r in raccolte.items():
        domande[nome] = [d["domanda"] for d in r["domande"]]
        note[nome] = ["%s: %s" % (n["chiave"], n["valore"]) for n in r["note"]]
    valori = {n["chiave"]: n["valore"] for n in raccolte["scelta"]["note"]}
    domande["copia"] = ["%s %s" % (d["domanda"], valori[d["giusta"]])
                        for d in raccolte["scelta"]["domande"]
                        if d["famiglia"] == "L"]
    if quante:
        for gruppo in (domande, note):
            for nome in gruppo:
                gruppo[nome] = gruppo[nome][:quante]
    return domande, note


def dory(modo, nemo, squad, uscita, pesi):
    from tokenizers import Tokenizer
    prova = modo == "prova"
    rapporto = {"modo": modo, "torch": torch.__version__}
    domande, note = raccogli(squad, 24 if prova else None)
    tok = Tokenizer.from_file(str(Path(pesi) / "tokenizer.json"))

    def ids(testo):
        return tok.encode(testo, add_special_tokens=False).ids

    if prova:
        torch.manual_seed(7)
        lettore = Lettore(nemo, estrai.configura(nemo, pesi, True),
                          ("cpu", "cpu"))
        # Le teste che NVIDIA azzera si accendono, o D1 non morde (vedi M7a).
        with torch.no_grad():
            for p in lettore.modello.parameters():
                if not p.any():
                    p.normal_(std=0.05)
    else:
        if torch.cuda.device_count() < 2:
            raise SystemExit("servono due GPU")
        lettore = Lettore(nemo, estrai.configura(nemo, pesi, False),
                          ("cuda:0", "cuda:1"))
        rapporto["pesi_caricati"] = lettore.carica(pesi)
        logits, _ = lettore.leggi([ids("The capital of France is")], GIRI)
        rapporto["capitale"] = tok.decode([int(logits[0].argmax())])
        if rapporto["capitale"].strip() != "Paris":
            raise SystemExit("il modello non risponde Paris")

    otto = [ids(t) for t in note["misura"][:8]]
    s1 = estrai.controlla_d1(lettore, otto)
    svelti, _ = lettore.leggi(otto, GIRI)
    lettore.nuclei["torch"] = lettore.lento
    lenti, _ = lettore.leggi(otto, GIRI)
    lettore.nuclei["torch"] = gdp_a_schiera
    s1["scarto_dal_riferimento"] = float((svelti - lenti).abs().max())
    rapporto["s1"] = s1
    verde = (s1["scarto"] <= estrai.SOGLIA_D1 < s1["scarto_giro_sbagliato"]
             and s1["scarto_dal_riferimento"] <= estrai.SOGLIA_D1)
    print("S1", "OK" if verde else "ROSSO", s1, flush=True)
    if not verde:
        # Stati sbagliati: inutile spendere il resto della quota.
        (uscita / "rapporto.json").write_text(json.dumps(rapporto, indent=1))
        return 1

    dati, inizio = {}, time.time()

    def segna(nome):
        rapporto["secondi_" + nome] = round(time.time() - inizio, 1)
        print(nome, "a", rapporto["secondi_" + nome], "s", flush=True)

    # Prima quello che serve di piu': se il tempo finisce si vede subito.
    for nome in ("scelta", "misura"):
        for v, x in stati_di(lettore, [ids(t) for t in note[nome]],
                             True).items():
            dati["note-%s|nuda %s" % (nome, v)] = x
    for nome, elenco in domande.items():
        for v, x in stati_di(lettore, [ids(t) for t in elenco], True).items():
            dati["%s|nuda %s" % (nome, v)] = x
    segna("nuda")
    for nome, elenco in domande.items():
        righe = [ids(RICHIESTA % t) for t in elenco]
        for v, x in stati_di(lettore, righe, False).items():
            dati["%s|richiesta %s" % (nome, v)] = x
    segna("richiesta")
    np.savez(uscita / "dory.npz", **{k: x.astype(np.float32)
                                     for k, x in dati.items()})
    frasi = {}
    for nome in ("scelta", "misura", "copia"):
        righe = [ids(RICHIESTA % t) for t in domande[nome]]
        scritte = [None] * len(righe)
        for lotto in lotti(righe):
            for i, nuovi in zip(lotto, lettore.scrivi(
                    [righe[i] for i in lotto],
                    lambda n: "\n" in tok.decode(n).lstrip(),
                    2 if prova else FRASE_MAX)):
                scritte[i] = tok.decode(nuovi).strip().split("\n")[0].strip()
        frasi[nome] = scritte
    segna("frasi")
    (uscita / "frasi.json").write_text(
        json.dumps(frasi, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    if not prova:
        rapporto["gpu"] = [torch.cuda.get_device_name(i) for i in range(2)]
        rapporto["memoria_gib"] = [
            round(torch.cuda.max_memory_allocated(i) / 2**30, 2)
            for i in range(2)]
    (uscita / "rapporto.json").write_text(json.dumps(rapporto, indent=1))
    print(json.dumps(rapporto, indent=1))
    return 0


@torch.inference_mode()
def altri(squad, uscita, quante):
    from transformers import AutoModel, AutoTokenizer
    domande, note = raccogli(squad, quante)
    frasi = json.loads((uscita / "frasi.json").read_text(encoding="utf-8"))
    dove = "cuda" if torch.cuda.is_available() else "cpu"

    def carica(nome, **altro):
        return (AutoTokenizer.from_pretrained(nome, **altro),
                AutoModel.from_pretrained(nome, dtype=torch.float32,
                                          **altro).to(dove).eval())

    tok, modello = carica(estrai.E5)

    def e5(elenco, prefisso):
        righe = []
        for t in elenco:
            # Un testo per volta: nessun riempimento da mascherare.
            x = tok(prefisso + t, return_tensors="pt", truncation=True,
                    max_length=512).to(dove)
            righe.append(modello(**x).last_hidden_state[0].mean(0)
                         .float().cpu().numpy())
        return np.stack(righe)

    dati = {"note-" + n: e5(t, "passage: ") for n, t in note.items()}
    dati.update({n: e5(t, "query: ") for n, t in domande.items()})
    # Una frase vuota resta tale: e5 legge il solo prefisso.
    dati.update({"frasi-" + n: e5(t, "query: ") for n, t in frasi.items()})
    np.savez(uscita / "e5.npz", **dati)
    print("e5 fatto", getattr(modello.config, "_commit_hash", ""), flush=True)

    tok, modello = carica(QWEN, revision=QWEN_REV)
    dati = {}
    for nome, elenco in domande.items():
        for forma, modello_testo in (("nuda", "%s"), ("richiesta", RICHIESTA)):
            pezzi = {}
            for t in elenco:
                x = tok(modello_testo % t, return_tensors="pt").to(dove)
                stati = modello(**x, output_hidden_states=True).hidden_states
                for strato, i in (("meta", 12), ("fine", -1)):
                    s = stati[i][0]
                    pezzi.setdefault("%s ultimo" % strato, []).append(s[-1])
                    if forma == "nuda":
                        pezzi.setdefault("%s media" % strato,
                                         []).append(s.mean(0))
            for v, righe in pezzi.items():
                dati["%s|%s %s" % (nome, forma, v)] = (
                    torch.stack(righe).float().cpu().numpy())
    np.savez(uscita / "qwen.npz", **dati)
    print("Qwen fatto", flush=True)
    return 0


def main():
    modo, nemo, squad, uscita = (sys.argv[1], sys.argv[2], sys.argv[3],
                                 Path(sys.argv[4]))
    uscita.mkdir(parents=True, exist_ok=True)
    if modo == "altri":
        return altri(squad, uscita,
                     int(sys.argv[5]) if len(sys.argv) > 5 else None)
    return dory(modo, Path(nemo), squad, uscita, Path(sys.argv[5]))


if __name__ == "__main__":
    sys.exit(main())
