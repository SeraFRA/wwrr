"""Estrae gli stati e i vettori di M7b (docs/M7B.md).

Riusa il Lettore di M7a. Una cosa cambia: il Gated DeltaProduct di riferimento
scorre un token per volta e una sequenza per volta. Qui le sequenze di un lotto
avanzano insieme, con gli stessi conti; S1 confronta i logits con quelli del
ciclo di riferimento. La richiesta, uguale per tutti, si legge una volta sola:
ogni messaggio riparte dalla memoria di NVIDIA (Dory2Cache). S1 controlla anche
questo.

Uso: python stati.py prova|dory NEMO SQUAD USCITA PESI
     python stati.py altri      -    SQUAD USCITA [quante]
  prova  modello minuscolo a caso, CPU: collauda tutto il percorso
  dory   pesi veri, due GPU: dory.npz, frasi.json, rapporto.json
  altri  e5-small e Qwen2.5-0.5B-Instruct: e5.npz, qwen.npz. Legge frasi.json
EXIT 0 verde, 1 rosso.
"""

import copy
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
LOTTO_MEMORIA = 48  # righe: ognuna tiene circa 44 MB di memoria di Dory
TETTO_STATI = 100 * 60  # secondi: oltre questa stima ci si ferma subito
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
        # La prima lettura della richiesta: una riga sola, basta il riferimento.
        return gdp._gdp_loop(query, key, value, log_decay, beta, cu_seqlens,
                             initial_state, output_final_state, cp_context)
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
    def continua(self, righe, memoria):
        """Righe di pari lunghezza che proseguono la memoria. Restituisce lo
        stato dell'ultimo token a ogni giro e i logits che lo seguono."""
        ids = torch.tensor(righe, device=self.primo)
        self.stati, self.imponi, self.giri = [], None, GIRI
        self.modello(input_ids=ids, past_key_values=memoria, use_cache=True,
                     num_loops=GIRI, compute_logits=False)
        if len(self.stati) != GIRI + 1:
            raise ValueError("stati letti: %d" % len(self.stati))

        def ultimi(x):
            return x.view(*ids.shape, -1)[:, -1]
        return ([ultimi(s) for s in self.stati],
                self.modello.lm_head(ultimi(self.finale)))

    def con_richiesta(self, righe, massimo=0, fine=None):
        """Per ogni riga lo stato ai giri 1 e 4 sull'ultimo token e, se
        `massimo` > 0, i token scritti dopo: greedy, fino a che `fine`."""
        from nemo_automodel.components.models.dory2.streams import Dory2Cache
        # Il pezzo uguale per tutti si legge una volta.
        comune = 0
        while (comune < min(map(len, righe)) - 1
               and len({r[comune] for r in righe}) == 1):
            comune += 1
        inizio = Dory2Cache()
        self.continua([righe[0][:comune]], inizio)
        per_lunghezza = {}
        for i, r in enumerate(righe):
            per_lunghezza.setdefault(len(r), []).append(i)
        stati, scritti = {}, [[] for _ in righe]
        for _, gruppo in sorted(per_lunghezza.items()):
            for da in range(0, len(gruppo), LOTTO_MEMORIA):
                qui = gruppo[da:da + LOTTO_MEMORIA]
                memoria = copy.deepcopy(inizio)
                memoria.reorder_cache(torch.zeros(len(qui), dtype=torch.long))
                letti, logits = self.continua(
                    [righe[i][comune:] for i in qui], memoria)
                for giro in (1, GIRI):
                    x = letti[giro].float().cpu().numpy()
                    nome = "giro%d ultimo" % giro
                    if nome not in stati:
                        stati[nome] = np.zeros((len(righe), x.shape[1]),
                                               np.float32)
                    stati[nome][qui] = x
                for passo in range(massimo):
                    nuovi = logits.argmax(-1).tolist()
                    for i, n in zip(qui, nuovi):
                        scritti[i].append(n)
                    if (passo + 1 == massimo
                            or all(fine(scritti[i]) for i in qui)):
                        break
                    _, logits = self.continua([[n] for n in nuovi], memoria)
        return stati, scritti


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


def stati_di(lettore, righe):
    """{variante: [testi, canali]} per i giri 1 e 4, ultimo token e media."""
    fuori = {}
    for lotto in lotti(righe):
        stati, _ = lettore.scorri([righe[i] for i in lotto])
        lunghezze = [len(righe[i]) for i in lotto]
        fine = np.cumsum(lunghezze)
        for giro in (1, GIRI):
            s = stati[giro].float()
            ultimi = s[torch.as_tensor(fine - 1, device=s.device)]
            pezzi = {"giro%d ultimo" % giro: ultimi,
                     "giro%d media" % giro: torch.stack(
                         [p.mean(0) for p in s.split(lunghezze)])}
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
    # La stessa richiesta letta intera e a partire dalla memoria.
    chiesti = [ids(RICHIESTA % t) for t in domande["misura"][:8]]
    interi, stati = lettore.leggi(chiesti, GIRI)
    fine = np.cumsum([len(r) for r in chiesti]) - 1
    a_memoria, primi = lettore.con_richiesta(chiesti, 1, lambda n: True)
    vero = stati[GIRI][torch.as_tensor(fine, device=stati.device)].cpu()
    s1["scarto_con_memoria"] = float(
        (vero - torch.from_numpy(a_memoria["giro4 ultimo"])).abs().max()
        / vero.abs().max())
    s1["stesso_token"] = primi == [[int(x)] for x in interi.argmax(-1)]
    rapporto["s1"] = s1
    verde = (s1["scarto"] <= estrai.SOGLIA_D1 < s1["scarto_giro_sbagliato"]
             and s1["scarto_dal_riferimento"] <= estrai.SOGLIA_D1
             and s1["scarto_con_memoria"] <= estrai.SOGLIA_D1
             and s1["stesso_token"])
    print("S1", "OK" if verde else "ROSSO", s1, flush=True)
    if not verde:
        # Stati sbagliati: inutile spendere il resto della quota.
        (uscita / "rapporto.json").write_text(json.dumps(rapporto, indent=1))
        return 1

    dati, inizio = {}, time.time()

    def segna(nome):
        rapporto["secondi_" + nome] = round(time.time() - inizio, 1)
        print(nome, "a", rapporto["secondi_" + nome], "s", flush=True)

    in_nota = {n: [ids(t) for t in note[n]] for n in ("scelta", "misura")}
    nude = {n: [ids(t) for t in elenco] for n, elenco in domande.items()}
    for nome, righe in in_nota.items():
        for v, x in stati_di(lettore, righe).items():
            dati["note-%s|nuda %s" % (nome, v)] = x
    # Stima dal primo pezzo vero: le domande si leggono due volte, nude e con
    # la richiesta, che aggiunge pochi token dopo il messaggio.
    fatti = sum(len(r) for e in in_nota.values() for r in e)
    restano = sum(2 * len(r) + 8 for e in nude.values() for r in e)
    al_token = (time.time() - inizio) / fatti
    rapporto["ms_per_token"] = round(1000 * al_token, 2)
    rapporto["stima_secondi"] = round(al_token * restano)
    print("stima", rapporto["stima_secondi"], "s per", restano, "token",
          flush=True)
    if not prova and rapporto["stima_secondi"] > TETTO_STATI:
        (uscita / "rapporto.json").write_text(json.dumps(rapporto, indent=1))
        print("troppo lento: mi fermo prima di spendere la quota")
        return 1
    for nome, righe in nude.items():
        for v, x in stati_di(lettore, righe).items():
            dati["%s|nuda %s" % (nome, v)] = x
    segna("nuda")
    # Dalle raccolte di prova Dory scrive anche la frase; dalle coppie per
    # allenare serve solo lo stato.
    frasi = {}
    for nome in ("scelta", "misura", "copia", "tenute", "impara"):
        scrive = nome not in ("tenute", "impara")
        stati, scritti = lettore.con_richiesta(
            [ids(RICHIESTA % t) for t in domande[nome]],
            (3 if prova else FRASE_MAX) if scrive else 0,
            lambda n: "\n" in tok.decode(n).lstrip())
        for v, x in stati.items():
            dati["%s|richiesta %s" % (nome, v)] = x
        if scrive:
            frasi[nome] = [tok.decode(n).strip().split("\n")[0].strip()
                           for n in scritti]
        segna("richiesta_" + nome)
    np.savez(uscita / "dory.npz", **dati)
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
