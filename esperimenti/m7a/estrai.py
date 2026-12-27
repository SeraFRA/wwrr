"""Estrae i vettori di M7a (docs/M7A.md): lo stato di Dory a ogni giro.

Usa il modello di riferimento di NVIDIA (NeMo AutoModel, Apache 2.0) senza
cambiarlo: in fp32, attenzione sdpa, Gated DeltaProduct "torch". Lo stato si
legge avvolgendo loop_seam.exit, che lo restituisce alla fine di ogni giro.

Uso: python estrai.py prova|dory|altri NEMO USCITA [PESI]
  prova  modello minuscolo a caso, CPU: collauda tutto il percorso
  dory   pesi veri in PESI, due GPU: dory4.npz, dory1.npz, rapporto-dory.json
  altri  e5-small e Qwen2.5-0.5B: e5.npz, qwen.npz
EXIT 0 verde, 1 rosso.
"""

import copy
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import corpus as testi

GIRI = 4
LOTTO = 16
SOGLIA_D1 = 1e-3
E5 = "intfloat/multilingual-e5-small"
QWEN = "Qwen/Qwen2.5-0.5B"


def sposta(x, dove):
    """Porta su un dispositivo tensori, sequenze e oggetti che ne contengono."""
    if torch.is_tensor(x):
        return x.to(dove)
    if isinstance(x, (list, tuple)) and type(x) in (list, tuple):
        return type(x)(sposta(v, dove) for v in x)
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        y = copy.copy(x)
        for campo in dataclasses.fields(x):
            valore = getattr(x, campo.name)
            nuovo = sposta(valore, dove)
            if nuovo is not valore:
                object.__setattr__(y, campo.name, nuovo)
        return y
    return x


class Lettore:
    """Il modello di riferimento, su uno o due dispositivi, col suo stato."""

    def __init__(self, nemo, config, dispositivi):
        sys.path.insert(0, str(nemo))
        from nemo_automodel.components.models.common.utils import BackendConfig
        from nemo_automodel.components.models.dory2.model import (
            Dory2ForCausalLM)
        motore = BackendConfig(attn="sdpa", linear="torch",
                               rms_norm="torch_fp32", rope_fusion=False,
                               gated_delta_product="torch",
                               compile_norm=False)
        self.modello = Dory2ForCausalLM(config, backend=motore).float().eval()
        self.primo, self.secondo = dispositivi
        self.stati = []
        self.imponi = None
        self._disponi()
        self._ascolta()

    def _disponi(self):
        # Embedding, lm_head, giunture e strati 0-19 sul primo, il resto sul
        # secondo: circa 8 GB in fp32 per parte.
        # Il modello intero, 15,3 GiB, non passa mai da una GPU sola.
        interno = self.modello.model
        for i, strato in enumerate(interno.layers):
            dove = self.primo if i < 20 else self.secondo
            strato.to(dove)
            self._aggancia(strato, dove)
        for padre in (self.modello, interno):
            for nome, figlio in padre.named_children():
                if figlio is not interno and nome != "layers":
                    figlio.to(self.primo)
        self._aggancia(interno.state_update, self.primo)
        self._aggancia(interno.norm_f, self.primo)
        attesi = {torch.device(self.primo), torch.device(self.secondo)}
        fuori = [k for k, v in list(self.modello.named_parameters())
                 + list(self.modello.named_buffers())
                 if v.device not in attesi]
        if fuori:
            raise ValueError("fuori posto: %s" % fuori[:5])

    @staticmethod
    def _aggancia(modulo, dove):
        def prima(_, args, kwargs):
            return (tuple(sposta(a, dove) for a in args),
                    {k: sposta(v, dove) for k, v in kwargs.items()})
        modulo.register_forward_pre_hook(prima, with_kwargs=True)

    def _ascolta(self):
        giuntura = self.modello.model.loop_seam
        vera = giuntura.exit

        def exit_ascoltata(stato, *args, **kwargs):
            if not self.stati:
                self.stati.append(stato.detach())
            nuovo = vera(stato, *args, **kwargs)
            if self.imponi is not None:
                giro = len(self.stati)
                nuovo = (self.imponi.to(nuovo) if giro == self.giri
                         else torch.zeros_like(nuovo))
            self.stati.append(nuovo.detach())
            return nuovo
        object.__setattr__(giuntura, "exit", exit_ascoltata)

    def carica(self, cartella):
        """Copia i pesi: nomi e forme devono coincidere uno a uno."""
        from safetensors import safe_open
        attesi = dict(self.modello.named_parameters())
        visti = set()
        with torch.no_grad():
            for f in sorted(Path(cartella).glob("*.safetensors")):
                with safe_open(str(f), framework="pt") as pesi:
                    for nome in pesi.keys():
                        t = pesi.get_tensor(nome)
                        if nome not in attesi or attesi[nome].shape != t.shape:
                            raise ValueError("peso inatteso: %s %s"
                                             % (nome, tuple(t.shape)))
                        attesi[nome].copy_(t)
                        visti.add(nome)
        if visti != set(attesi):
            raise ValueError("pesi mancanti: %s"
                             % sorted(set(attesi) - visti)[:5])
        return len(visti)

    @torch.inference_mode()
    def leggi(self, righe, giri, imponi=None):
        """righe: liste di id. Restituisce logits dell'ultimo token e stati."""
        lungo = max(map(len, righe))
        ids = torch.zeros(len(righe), lungo, dtype=torch.long)
        maschera = torch.zeros_like(ids)
        for i, r in enumerate(righe):
            ids[i, :len(r)] = torch.tensor(r)
            maschera[i, :len(r)] = 1
        self.stati, self.imponi, self.giri = [], imponi, giri
        uscita = self.modello(input_ids=ids.to(self.primo),
                              attention_mask=maschera.to(self.primo),
                              num_loops=giri)
        logits = getattr(uscita, "logits", None)
        if logits is None:
            logits = uscita if torch.is_tensor(uscita) else uscita["logits"]
        fine = torch.tensor([len(r) - 1 for r in righe], device=logits.device)
        ultimi = logits[torch.arange(len(righe), device=logits.device), fine]
        if len(self.stati) != giri + 1:
            raise ValueError("stati letti: %d, attesi %d"
                             % (len(self.stati), giri + 1))
        return ultimi.float().cpu(), torch.stack(self.stati).float()


def riassumi(stati, lunghezze):
    """Da [giri+1, token, canali] a ultimo token e media, per ogni testo."""
    ultimi, medie = [], []
    da = 0
    for n in lunghezze:
        pezzo = stati[:, da:da + n]
        ultimi.append(pezzo[:, -1])
        medie.append(pezzo.mean(dim=1))
        da += n
    if da != stati.shape[1]:
        raise ValueError("token nel flusso %d, attesi %d"
                         % (stati.shape[1], da))
    return torch.stack(ultimi, 1).cpu().numpy(), torch.stack(medie, 1).cpu().numpy()


def a_lotti(lettore, righe, giri, spostamenti=None):
    """Vettori [giri+1, testi, canali]; i testi viaggiano per lunghezza."""
    ordine = sorted(range(len(righe)), key=lambda i: (len(righe[i]), i))
    ultimi = medie = None
    for da in range(0, len(ordine), LOTTO):
        lotto = ordine[da:da + LOTTO]
        _, stati = lettore.leggi([righe[i] for i in lotto], giri)
        u, m = riassumi(stati, [len(righe[i]) for i in lotto])
        if ultimi is None:
            ultimi = np.zeros((giri + 1, len(righe), u.shape[2]), np.float32)
            medie = np.zeros_like(ultimi)
        ultimi[:, lotto], medie[:, lotto] = u, m
        if spostamenti is not None:
            a, b = stati[:-1], stati[1:]
            passo = (b - a).norm(dim=2) / a.norm(dim=2)
            coseno = torch.nn.functional.cosine_similarity(a, b, dim=2)
            spostamenti.append(torch.stack([passo, coseno]).cpu())
    return ultimi, medie


def controlla_d1(lettore, righe):
    """D1: dallo stato del giro 4 si riottengono i logits. Il guasto messo
    apposta, lo stato del giro 3 al suo posto, deve superare la soglia."""
    logits, stati = lettore.leggi(righe, GIRI)
    rifatti, _ = lettore.leggi(righe, GIRI, imponi=stati[GIRI])
    guasti, _ = lettore.leggi(righe, GIRI, imponi=stati[GIRI - 1])
    soli = torch.cat([lettore.leggi([r], GIRI)[0] for r in righe])
    return {"scarto": float((logits - rifatti).abs().max()),
            "scarto_giro_sbagliato": float((logits - guasti).abs().max()),
            "scarto_lotto_contro_solo": float((logits - soli).abs().max())}


def vettori_dory(lettore, id_note, id_domande, uscita, rapporto):
    for giri, nome in ((GIRI, "dory4"), (1, "dory1")):
        inizio = time.time()
        mosse = [] if giri == GIRI else None
        note = a_lotti(lettore, id_note, giri, mosse)
        domande = a_lotti(lettore, id_domande, giri)
        # Rilette al contrario, in lotti diversi: serve a D2.
        auto = a_lotti(lettore, id_note[::-1], giri)
        dati = {}
        for modo, n, d, a in zip(("ultimo", "media"), note, domande, auto):
            # Con un giro solo conta lo stato dopo quel giro (docs/M7A.md).
            for g in range(giri + 1) if giri == GIRI else (1,):
                v = "giro%d %s" % (g, modo)
                dati[v + "|note"] = n[g]
                dati[v + "|domande"] = d[g]
                dati["auto|" + v] = a[g][::-1]
        np.savez(uscita / (nome + ".npz"), **dati)
        rapporto["secondi_" + nome] = round(time.time() - inizio, 1)
        if mosse:
            tutte = torch.cat(mosse, dim=2)
            rapporto["spostamento_medio"] = tutte[0].mean(1).tolist()
            rapporto["coseno_medio"] = tutte[1].mean(1).tolist()
            rapporto["token_note"] = tutte.shape[2]
        print(nome, "fatto in", rapporto["secondi_" + nome], "s", flush=True)


def testi_corpus():
    c = testi.costruisci()
    if testi.controlla(c):
        raise SystemExit("corpus rifiutato")
    return (["%s: %s" % (n["chiave"], n["valore"]) for n in c["note"]],
            [d["domanda"] for d in c["domande"]])


def configura(nemo, cartella, piccolo):
    sys.path.insert(0, str(nemo))
    from nemo_automodel.components.models.dory2.config import Dory2Config
    dati = json.loads((Path(cartella) / "config.json").read_text())
    if piccolo:
        dati.update(hidden_size=96, intermediate_size=128,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=24,
                    linear_num_value_heads=8, linear_value_head_dim=12,
                    linear_num_key_heads=2, linear_key_head_dim=16,
                    loop_conditioning_hidden_size=32, loop_adapter_rank=8)
    return Dory2Config(**dati)


def dory(modo, nemo, uscita, pesi):
    from tokenizers import Tokenizer
    prova = modo == "prova"
    rapporto = {"modo": modo, "torch": torch.__version__}
    note, domande = testi_corpus()
    tok = Tokenizer.from_file(str(Path(pesi) / "tokenizer.json"))

    def ids(testo):
        return tok.encode(testo, add_special_tokens=False).ids

    if prova:
        torch.manual_seed(7)
        note, domande = note[:40], domande[:20]
        lettore = Lettore(nemo, configura(nemo, pesi, True), ("cpu", "cpu"))
        # NVIDIA azzera le teste del condizionamento all'inizio: con quelle a
        # zero i giri dopo il primo non muovono lo stato e D1 non morde.
        with torch.no_grad():
            spente = [p for p in lettore.modello.parameters()
                      if not p.any()]
            for p in spente:
                p.normal_(std=0.05)
        rapporto["teste_accese"] = len(spente)
        # Giro completo dei pesi: salvati, azzerati, ricaricati.
        from safetensors.torch import save_file
        giro = uscita / "pesi-finti"
        giro.mkdir(exist_ok=True)
        save_file({k: v.detach().clone().contiguous()
                   for k, v in lettore.modello.named_parameters()},
                  str(giro / "model.safetensors"))
        riga = [ids(note[0])]
        prima = lettore.leggi(riga, GIRI)[0]
        with torch.no_grad():
            for p in lettore.modello.parameters():
                p.zero_()
        rapporto["pesi_caricati"] = lettore.carica(giro)
        if not torch.equal(prima, lettore.leggi(riga, GIRI)[0]):
            raise ValueError("i pesi ricaricati danno logits diversi")
        # Il modello vero, senza memoria: nomi e forme contro il checkpoint.
        rapporto["nomi_veri"] = confronta_nomi(nemo, pesi)
    else:
        if torch.cuda.device_count() < 2:
            raise SystemExit("servono due GPU, viste %d"
                             % torch.cuda.device_count())
        rapporto["gpu"] = [torch.cuda.get_device_name(i) for i in range(2)]
        lettore = Lettore(nemo, configura(nemo, pesi, False),
                          ("cuda:0", "cuda:1"))
        rapporto["pesi_caricati"] = lettore.carica(pesi)
        # Il modello ragiona? Se sbaglia questo, i vettori non valgono nulla.
        logits, _ = lettore.leggi([ids("The capital of France is")], GIRI)
        rapporto["capitale"] = tok.decode([int(logits[0].argmax())])
        if rapporto["capitale"].strip() != "Paris":
            print(json.dumps(rapporto))
            raise SystemExit("il modello non risponde Paris")

    otto = [ids(t) for t in note[:8]]
    d1 = rapporto["d1"] = controlla_d1(lettore, otto)
    verde = (d1["scarto"] <= SOGLIA_D1 < d1["scarto_giro_sbagliato"])
    print("D1", "OK" if verde else "ROSSO", d1, flush=True)
    vettori_dory(lettore, [ids(t) for t in note], [ids(t) for t in domande],
                 uscita, rapporto)
    if not prova:
        rapporto["memoria_gib"] = [
            round(torch.cuda.max_memory_allocated(i) / 2**30, 2)
            for i in range(2)]
    rapporto["verde"] = verde
    (uscita / ("rapporto-%s.json" % modo)).write_text(
        json.dumps(rapporto, indent=1) + "\n")
    print(json.dumps(rapporto, indent=1))
    return 0 if verde else 1


def confronta_nomi(nemo, cartella):
    from nemo_automodel.components.models.dory2.model import Dory2ForCausalLM
    with torch.device("meta"):
        vero = Dory2ForCausalLM(configura(nemo, cartella, False))
    miei = {k: list(v.shape) for k, v in vero.named_parameters()}
    loro = {k: v[1] for k, v in json.loads(
        (Path(cartella) / "tensori.json").read_text()).items()}
    if miei != loro:
        diversi = [k for k in sorted(set(miei) | set(loro))
                   if miei.get(k) != loro.get(k)]
        raise ValueError("nomi o forme diversi: %d, %s"
                         % (len(diversi), diversi[:6]))
    return len(miei)


@torch.inference_mode()
def altri(uscita):
    from transformers import AutoModel, AutoTokenizer
    note, domande = testi_corpus()
    dove = "cuda" if torch.cuda.is_available() else "cpu"

    def leggi(nome, strati, prefissi):
        tok = AutoTokenizer.from_pretrained(nome)
        modello = AutoModel.from_pretrained(nome, dtype=torch.float32)
        modello = modello.to(dove).eval()
        dati = {}
        for ruolo, elenco, prefisso in (
                ("%s|note", note, prefissi[0]),
                ("%s|domande", domande, prefissi[1]),
                ("auto|%s", note, prefissi[0])):
            pezzi = {}
            for t in elenco:
                # Un testo per volta: nessun riempimento da mascherare.
                x = tok(prefisso + t, return_tensors="pt").to(dove)
                stati = modello(**x, output_hidden_states=True).hidden_states
                for etichetta, strato in strati.items():
                    s = stati[strato][0]
                    for modo, v in (("ultimo", s[-1]), ("media", s.mean(0))):
                        pezzi.setdefault("%s %s" % (etichetta, modo),
                                         []).append(v.float().cpu().numpy())
            for v, righe in pezzi.items():
                dati[ruolo % v] = np.stack(righe)
        return dati

    e5 = leggi(E5, {"fine": -1}, ("passage: ", "query: "))
    # e5 e' fatto per la media: l'ultimo token qui non vuol dire niente.
    np.savez(uscita / "e5.npz",
             **{k: v for k, v in e5.items() if "media" in k})
    np.savez(uscita / "qwen.npz",
             **leggi(QWEN, {"meta": 12, "fine": -1}, ("", "")))
    print("e5 e Qwen fatti")
    return 0


def main():
    modo, nemo, uscita = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    uscita.mkdir(parents=True, exist_ok=True)
    if modo == "altri":
        return altri(uscita)
    return dory(modo, nemo, uscita, Path(sys.argv[4]))


if __name__ == "__main__":
    sys.exit(main())
