# M7c: il traduttore funziona davvero sulle parafrasi?

*Progetto del 27-12-2026. Soglie approvate da fra lo stesso giorno, prima di
scrivere codice e di misurare. Segue M7b, la cui misura non è valida.*

**Esito, 28-12-2026: un controllo è rosso (C2) e le 400 domande nuove non sono
state aperte.** I risultati V1-V3 non esistono. Dettagli in fondo.

## In breve

M7b ha dato un indizio forte ma non un risultato: un controllo è uscito rosso.
Qui si rifà la sola parte promettente, le **parafrasi**, con tutto già fissato:
stessi traduttori, nessun allenamento, nessuna variante da scegliere. Cambiano
le domande, che sono nuove, e il controllo difettoso.

## Chi si confronta

Tutti propongono 4 note. Le varianti sono decise adesso.

| Lettore | Variante, fissa | In M7b |
|---|---|---|
| **Dory tradotto** | con la richiesta, giro 4, ultimo token, 3 passate | 31,5% |
| Dory che scrive | la sua frase, letta da e5 | 17,0% |
| e5 senza traduttore | centrata | 11,5% |
| e5 tradotto | 30 passate, la migliore vista a posteriori | 23,5% |
| **Qwen2.5-0.5B-Instruct tradotto** | con la richiesta, ultimo strato, 10 passate | 19,0% |
| Prefetch di oggi | | 2,0% |

Contro e5 bisogna battere **entrambe** le versioni. In M7b la variante di e5
era stata scelta per un soffio e aveva reso il confronto troppo facile.

I traduttori sono quelli di M7b, file `traduttori.npz`, sha256
`e563081c337fc50578b1ceeaa6c9066b0c0b6f59ec86546f6de1513a710794b0`.

## I testi

- **400 parafrasi nuove**, senza parole in comune con la nota giusta. 200 le
  scrivo io e **200 Mistral**, dal PC di fra. Finora le domande le ha scritte
  tutte chi conosce l'ipotesi: così si vede se il risultato dipende dall'autore.
  Le due metà si riportano anche separate.
- **40 domande facili**, che chiedono in modo diretto una nota di disturbo. Per
  esempio «dove si trova la lanterna di Amedeo?».
- **40 domande «legame»** e le **200 parafrasi di M7b**, già viste: servono solo
  ai controlli.
- 400 note di disturbo nuove. Impronta sha256 fissata prima di ogni corsa.

## Soglie

**Prima i controlli.** Si leggono da soli. Se uno è rosso le 400 domande nuove
**non si aprono**, e restano buone per un altro tentativo.

| | Soglia |
|---|---|
| **C1** | È lo stesso lettore: sulle 200 parafrasi di M7b Dory tradotto rifà 31,5%, scarto massimo 1 punto |
| **C2** | Il controllo sa mordere: sulle 40 domande facili Dory tradotto, Qwen tradotto e le due versioni di e5 trovano la nota almeno nel 50% dei casi |
| **C3** | La risposta non trapela: sulle 40 domande «legame» nessuno supera il 10% |
| **C4** | Le domande nuove sono difficili: il prefetch di oggi trova al massimo il 30% |

C2 prende il posto della controprova sbagliata di M7b. Quella copiava la
risposta nella domanda, e un lettore che tiene il senso della richiesta può
ignorarla. Una domanda diretta, invece, deve funzionare per tutti.

**Poi i risultati**, sulle 400 domande nuove, una volta sola.

| | Soglia | Che cosa vuol dire |
|---|---|---|
| **V1** | Dory tradotto almeno **5 punti** sopra entrambe le versioni di e5, McNemar p < 0,01 contro ognuna | il traduttore serve davvero |
| **V2** | Dory tradotto almeno **5 punti** sopra Dory che scrive, p < 0,01 | sulle parafrasi, scrivere fa perdere qualcosa |
| **V3** | Qwen tradotto non più di **5 punti** sotto la migliore delle due versioni di e5 | wwrr può cercare senza un secondo modello |

**La mia previsione**: V1 e V2 verdi, V3 in bilico.

**Controprova.** Un traduttore non allenato deve far diventare rosso C2.

## Che cosa succede dopo

| Esito | Passo proposto |
|---|---|
| V3 verde | si progetta il traduttore dentro wwrr con Qwen: è la strada usabile sul PC |
| V1 verde, V3 rosso | il principio vale, ma serve un modello più grande di quello che wwrr fa girare |
| V1 rosso | si chiude qui. Restano le associazioni imparate dall'uso |

## Costi

- **Tetto: 1 ora di GPU.** La stima è circa mezz'ora: quasi tutta per caricare
  Dory e far scrivere le frasi. Ne restano 27,02 fino al 2 gennaio. In più c'è la
  coda, che l'ultima volta è durata due ore e mezza.
- I traduttori si applicano sul PC, in pochi secondi.
- Qualche richiesta a Mistral con l'abbonamento di fra. Riceve solo le regole
  per scrivere le domande, niente di personale.

## Che cosa non misura

- Le conversazioni in cui il bisogno si intuisce. In M7b lì erano deboli tutti,
  9% al massimo: serve un'altra idea, non una conferma.
- Le note vere di fra: anche qui i testi sono inventati.
- La velocità. Dory resta troppo lento per il PC.

## Che cosa serve da fra

L'approvazione delle soglie, fino a 1 ora di quota Kaggle e il permesso di far
scrivere 200 domande a Mistral. Il lavoro resta sul ramo `m7b-traduttore`. Su
main solo dopo un altro sì.

## Testi, fissati prima della corsa

- Insieme completo (`domande.py`): sha256
  `33379c20302ad3fcdc410326e2bb288a5c77b3d78bb8fe813bfa11af8ebc8535`.
- `mistral.tsv`: sha256
  `040f0314e37a99125059f6978ef0613ab29c307ffae2283fa512b9b3fbe9ab4a`. Scritto da
  mistral-5-0-flash in cinque conversazioni nuove, una per tema, il 27 dicembre
  2026. 300 righe, 295 buone (3 doppie, 2 con parole in comune), prime 200 prese
  senza ritocchi: casa 59, lavoro 57, informatica 60, viaggi e cucina 24, scuola
  e tempo libero 0.
- Limite noto prima della corsa: alcune domande di Mistral si somigliano e hanno
  note diverse, per esempio due sulla bici parcheggiata. Un lettore puo' trovare
  una nota sensata e risultare in errore. Vale per tutti i lettori. Nessuna
  domanda e' stata tolta.

## Risultati del 28-12-2026

La corsa è riuscita al primo colpo: 488 secondi, circa 8 minuti di quota. I
numeri sono in `esperimenti/m7c/estratto.txt`.

**C2 è rosso.** Con le domande facili, come «dove si trova la calamita di
Fedora?», Dory tradotto trova la nota nel 7,5% dei casi e Qwen tradotto nel
2,5%. Ne serviva il 50%. Le due versioni di e5 la trovano sempre. C1, C3 e C4
sono verdi, e Dory rifà esattamente il 31,5% di M7b. `giudica.py` si è fermato
prima di aprire le domande nuove. **Non si può dire se sulle parafrasi nuove
Dory batta e5.**

### Che cosa si vede nei controlli

*Esplorazione fatta dopo il rosso, su 40 domande tutte della stessa forma. Non
cambia il verdetto.*

| Lettore | Una nota del tipo giusto | Con l'oggetto chiesto | Con la persona chiesta | La nota giusta |
|---|---|---|---|---|
| Dory tradotto | 100% | 27,5% | 20% | 7,5% |
| Qwen tradotto | 90% | 20% | 15% | 2,5% |
| Dory che scrive | 97,5% | 82,5% | 82,5% | 77,5% |
| e5 | 100% | 100% | 100% | 100% |

I lettori tradotti capiscono **che genere** di nota serve e perdono **quale**.
Concorda con M7b, dove la risposta copiata nella domanda non veniva trovata. Il
perché non è dimostrato: può dipendere dallo stato dell'ultimo token, dal
traduttore lineare o dalle coppie con cui è stato allenato.

Da solo, quindi, un lettore così non basta a un prefetch, che deve anche trovare
le cose chiamate per nome. Le 400 domande nuove restano chiuse.

**Precisazione del 28-12-2026.** Il «prefetch di oggi» misurato qui è il cammino
usato dall'hook di Vibe, `prefetch_predici_da_chiavi`. Il verbo `prefill` di
ddbb, che serve Claude Code, applica anche la decisione relativa [P12] e propone
molto meno. Qui non è stato misurato.
