# M7b: si può tradurre il pensiero del modello in una ricerca?

*Progetto del 27-12-2026. Soglie approvate da fra lo stesso giorno, prima di
scrivere codice e di misurare. Segue M7a, chiuso con esito negativo.*

## In breve

Si allena un piccolo strato, il **traduttore**, che prende lo stato interno del
modello e lo porta nello spazio di ricerca di e5-small. Le note restano vettori
di e5. Poi si fanno due domande separate:

1. **L'informazione si può tirare fuori?** Cioè: tradotto, lo stato di Dory
   trova più note di quante ne trovava grezzo?
2. **Lo stato coglie sfumature che il testo perde?** È l'ipotesi di fra. Si
   prova su conversazioni in cui il bisogno si capisce ma non è scritto.

## Che cosa può dire, e che cosa no

Lo stato si calcola a partire dal testo, quindi non contiene fatti che nella
conversazione non ci sono. Può però contenere ciò che il modello **ne ha
capito**, e perderne una parte quando lo riassume in una frase. L'ipotesi si
prova così: lo stesso modello, la stessa conversazione, due uscite.

- **Via diretta**: stato interno, traduttore, ricerca.
- **Via scritta**: Dory scrive in una frase che cosa gli serve, e5 la legge,
  ricerca.

Se vince la via diretta, scrivere fa perdere qualcosa.

**Un precedente.** Un [lavoro del 2026](https://arxiv.org/html/2603.08429) ha
fatto quasi la stessa cosa con Qwen3-8B e un traduttore più grande, circa 25
milioni di numeri. La via diretta è arrivata vicino a quella scritta senza
superarla (nota giusta fra le prime 10: 60,7% contro 63,7%), ma in 2 ms invece
di 43,5.

**La mia previsione**, scritta ora perché si possa smentire: il traduttore
migliora molto Dory (T1 verde), ma non batte la via scritta (T3 rosso).

## I testi

| Uso | Che cosa | Quanti |
|---|---|---|
| Allenare | domande e paragrafi di [SQuAD-it](https://github.com/crux82/squad-it), italiano, CC BY-SA 4.0 | 10.000 coppie |
| Controllare che abbia imparato | SQuAD-it, articoli mai visti in allenamento | 1.000 coppie |
| Scegliere la variante | le 300 domande P e T di M7a, già viste, più 60 conversazioni nuove | 360 |
| **Misurare** | **200 parafrasi nuove e 200 conversazioni nuove** | 400 |

Le domande di M7a sono poche per allenare uno strato da 3072 numeri in ingresso:
le imparerebbe a memoria. E la loro metà di misura è già stata guardata. Per
questo si allena su altri testi e si misura su domande nuove.

Una **conversazione** è fatta così (esempio, non farà parte della prova):

> *«Sabato vengono a cena i Ferri. L'ultima volta la piccola è stata male tutta
> la notte e mi sono sentito in colpa.»*
> Nota giusta: `ospiti/bambina` → «Giulia Ferri è celiaca»

Nessuno chiede niente, eppure la nota serve. Qui un nome può comparire anche
nella nota, ma allora almeno un'altra nota sbagliata lo contiene. Le parafrasi
non hanno parole in comune con la nota, come in M7a.

I testi li scrivo io, con la loro impronta sha256 registrata prima di estrarre
qualunque vettore. Le note di misura sono circa 1.000, con quelle di disturbo.

## Chi si confronta

Tutti propongono 4 note.

1. Il prefetch di oggi.
2. Dory grezzo, come in M7a.
3. **Dory tradotto.** Varianti: giro 1 o 4, ultimo token o media.
4. **Dory che scrive**, poi e5 legge la frase.
5. e5-small sul testo della conversazione o della domanda.
6. **Qwen2.5-0.5B-Instruct tradotto**, strato 12 o ultimo. È il modello della
   chat di wwrr, quindi l'unico che si potrebbe usare davvero sul PC.

**Perché il confronto sia onesto**, anche e5 riceve un traduttore, allenato
sugli stessi esempi. Altrimenti una vittoria di Dory potrebbe venire
dall'allenamento e non dal suo stato. Per i lettori 4 e 5 si usa la versione
migliore, con o senza traduttore, scelta sui testi di scelta.

Il traduttore è **un solo strato lineare**. Impara ad avvicinare lo stato della
domanda al vettore e5 del paragrafo giusto e ad allontanarlo dagli altri.

## Soglie

**Prima: la misura è sana?** Se una salta, il resto non si legge.

| | Soglia |
|---|---|
| **S1** | Gli stati di Dory sono quelli veri: stesso controllo D1 di M7a, scarto massimo 1e-3 |
| **S2** | Il traduttore di Dory ha imparato: sulle 1.000 coppie mai viste trova il paragrafo giusto fra 4 almeno nel 50% dei casi (a caso: 0,4%) |
| **S3** | Un traduttore allenato con le coppie mescolate a caso non supera il 3% sulle domande nuove |
| **S4** | Le domande nuove sono difficili: il prefetch di oggi trova al massimo il 30% |
| **S5** | Sulle 40 domande «legame» di M7a, a cui il testo non risponde, nessuno supera il 10% |

**Poi: i risultati.** Sulle 400 domande nuove, guardate una volta sola.

| | Soglia | Che cosa vuol dire |
|---|---|---|
| **T1** | Parafrasi: Dory tradotto almeno **10 punti** sopra Dory grezzo, McNemar p < 0,05 | l'informazione c'era e si può tirare fuori |
| **T2** | Parafrasi: Dory tradotto non più di **5 punti** sotto e5 | vale quanto leggere il testo |
| **T3** | Conversazioni: Dory tradotto almeno **10 punti** sopra **sia** Dory che scrive **sia** e5, p < 0,05 contro entrambi | l'ipotesi di fra: il testo perde sfumature |
| **T4** | Parafrasi e conversazioni: Qwen tradotto non più di **5 punti** sotto e5 | wwrr potrebbe cercare senza un secondo modello |

Con 200 domande, differenze sotto i 10 punti si confondono facilmente col caso:
per questo T3 ne chiede 10. T2 e T4 guardano solo la differenza misurata, che
può sbagliare di qualche punto.

**Controprova.** Tre guasti messi apposta devono far diventare rosso il
controllo giusto: giro sbagliato (S1), traduttore non allenato (S2), risposta
copiata nella domanda «legame» (S5). Questa volta sui vettori veri.

## Che cosa succede dopo

| Esito | Passo proposto |
|---|---|
| T3 verde | l'ipotesi regge su questi testi: si ripete su conversazioni vere |
| T4 verde | si progetta il traduttore dentro wwrr, con Qwen e soglie sue |
| T3 e T4 rossi, e5 davanti | si valuta e5-small in ddbb, che è un'altra proposta |
| T1 rosso | risultato negativo documentato: un solo strato lineare non basta |

## Costi

- **Tetto: 3 ore di GPU** su Kaggle, come per M7a, che ne ha usate 0,44. Ne
  restano 28,69 fino al 2 gennaio. La mia stima è meno di 2 ore, non misurata.
  La coda può aggiungere attesa.
- Allenare il traduttore è leggero e si fa nella stessa corsa.
- Il motore di wwrr e ddbb non cambiano.

## Che cosa non misura

- Le conversazioni vere: queste sono scritte per la prova, da me.
- La velocità: Dory sul PC resta troppo lento per ogni turno (stima di M7a: da
  14 a 33 secondi per domanda). Dory serve a capire, Qwen a usare.
- Un traduttore più grande. Se T1 è verde e T2 no, sarebbe il passo successivo.
- Se il modello poi risponde meglio.

## Che cosa serve da fra

L'approvazione di queste soglie, il permesso di usare fino a 3 ore della quota
Kaggle e quello di scaricare SQuAD-it, pochi megabyte. Codice e documento
andrebbero su un ramo `m7b-traduttore` di wwrr. Su main solo dopo un altro sì.

---

## Aggiunte del 27-12-2026, prima di estrarre gli stati

Nessuna soglia cambia. Si fissa quello che il progetto lasciava aperto.

- **Testi**: `esperimenti/m7b/testi.py` li costruisce e li controlla. Due
  raccolte separate, «scelta» e «misura», di 1.000 note e 400 domande l'una.
  sha256: `8fa4d67adb200b9b5afd2cf5ce0a1af21cbc5eea647bc40b75336bb6d3e5261a`.
- **S4 è già misurabile**, perché non riguarda i vettori: il prefetch di ddbb al
  commit `5209edc` trova 4 parafrasi su 200 e 1 conversazione su 200.
- **La stessa richiesta per le due vie.** Per far scrivere Dory serve una breve
  richiesta con due esempi. Se la leggesse solo lui, la via scritta partirebbe
  avvantaggiata. Quindi la via diretta ha anche una variante che legge la stessa
  richiesta e si ferma sull'ultimo token, cioè **un attimo prima di scrivere**.
  Le varianti di Dory diventano sei, e lo stesso vale per Qwen.
- **Come si sceglie la variante**: media fra la quota trovata su P e T e quella
  su C, nella raccolta «scelta». La stessa variante vale poi per ogni soglia.
- **Quanto allenare**: 3, 10 o 30 passate, scelte allo stesso modo.
- **Giro 1 e giro 4** sono due momenti della stessa corsa a quattro giri.
- **Frasi scritte**: al massimo 24 token, sempre la parola più probabile.
- **Più sequenze insieme.** Il Gated DeltaProduct di riferimento scorre una
  sequenza per volta. Qui quelle di un lotto avanzano affiancate, con gli stessi
  conti. S1 controlla anche questo: logits uguali al riferimento entro 1e-3.
- **La richiesta si legge una volta sola.** È uguale per tutti: ogni messaggio
  riparte dalla memoria di generazione di NVIDIA (`Dory2Cache`). Senza, a stima,
  la corsa avrebbe rischiato di non finire nel tempo concesso. S1 confronta gli
  stati così ottenuti con quelli di una lettura intera, entro 1e-3 relativo.
- **Tempo**: la corsa si ferma da sé a 150 minuti, e subito dopo le note se la
  stima per gli stati supera 100 minuti.
- **Paragrafi lunghi, note corte.** Il traduttore si allena su paragrafi di
  enciclopedia tradotti dall'inglese e si prova su note di una riga. Se va male,
  può essere anche per questo.
- Le conversazioni le ha scritte Claude, che conosce l'ipotesi. Sono fissate
  dall'impronta prima di vedere qualunque vettore.

---

## Risultato del 27-12-2026: misura non valida, con un indizio forte

**Per le nostre regole questa misura non è valida.** Le soglie S1-S5 sono verdi,
ma una controprova è rossa. Quindi T1-T4 si riportano come osservati e **non
come risultati acquisiti**. Numeri in `esperimenti/m7b/estratto.txt`.

| Chi cerca | Parafrasi | Conversazioni |
|---|---|---|
| Prefetch di oggi | 2,0% | 0,5% |
| Dory grezzo | 9,0% | 1,0% |
| e5-small | 11,5% | 4,0% |
| Dory che scrive, poi e5 | 17,0% | **9,5%** |
| Qwen2.5-0.5B tradotto | 19,0% | 6,0% |
| **Dory tradotto** | **31,5%** | 9,0% |

*Quante volte la nota giusta è fra le 4 proposte, su 200 domande per colonna.*

| | Serviva | Osservato |
|---|---|---|
| T1, Dory tradotto contro grezzo, parafrasi | +10, p < 0,05 | +22,5, p = 1e-7 |
| T2, Dory tradotto contro e5, parafrasi | non più di 5 sotto | 20 sopra |
| T3, conversazioni, contro Dory che scrive ed e5 | +10 su entrambi | **-0,5 e +5: rossa** |
| T4, Qwen tradotto contro e5, tutto | non più di 5 sotto | 4,8 sopra |

### Che cosa è andato storto

La controprova di S5 copia la risposta in coda a una domanda «legame» e pretende
che il lettore la trovi. e5 la trova nel 97,5% dei casi, Dory tradotto nel 5%:
sotto il 10% richiesto. Il programma, scritto prima della corsa, la voleva per
entrambi. Non si cambia dopo aver visto i numeri.

**Una spiegazione possibile, guardata dopo.** Con lo stato dell'ultimo token
tutte le varianti tradotte stanno fra 0 e 5%, con la media dei token arrivano al
30%, e Dory grezzo la trova nel 77,5% dei casi. Sembra che il traduttore tenga
**che cosa si sta chiedendo** e butti le parole del testo. Se è così il controllo
era sbagliato per questo lettore, non il lettore. Ma resta da dimostrare: finché
non lo è, S5 per Dory prova poco.

### Che cosa suggerisce

- **Il traduttore funziona sulle parafrasi.** Vale anche contro la versione di e5
  migliore a posteriori, 23,5%, ma il vantaggio scende da 20 a 8 punti. Il +20 di
  T2 è quindi generoso: la variante di e5 era stata scelta per un soffio.
- **L'ipotesi delle sfumature non passa la sua prova.** Sulle conversazioni lo
  stato e la frase scritta danno lo stesso risultato.
- **Però sulle parafrasi lo stato batte la frase scritta** dallo stesso Dory,
  31,5% contro 17%. Non era una soglia: è un indizio, da verificare.
- **Anche Qwen da 0,5B** fa meglio di e5 qui. È il modello che wwrr sa già far
  girare.
- Le conversazioni restano difficili per tutti: nove volte su dieci la nota
  giusta non è fra le quattro.

**La previsione** diceva T1 verde e T3 rosso: gli osservati sono quelli. Non
avevo previsto che Dory superasse e5 sulle parafrasi.

### Passo proposto

Una conferma piccola: traduttori **già allenati e congelati**, domande nuove, un
controllo S5 adatto anche a chi non tiene le parole. Soglie da approvare prima.
Niente allenamento, quindi pochi minuti di GPU.

Costo di questa corsa: 1,67 ore di GPU sulle 3 concesse.

**Precisazione del 28-12-2026.** Il «prefetch di oggi» misurato qui è il cammino
usato dall'hook di Vibe, `prefetch_predici_da_chiavi`. Il verbo `prefill` di
ddbb, che serve Claude Code, applica anche la decisione relativa [P12] e propone
molto meno. Qui non è stato misurato.
