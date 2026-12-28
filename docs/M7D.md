# M7d: il senso dal modello, i nomi da e5

*Progetto del 28-12-2026. Soglie approvate da fra lo stesso giorno, prima di
scrivere il codice e di aprire le domande nuove. Segue M7c, fermata da un
controllo rosso.*

**Esito, 28-12-2026: controlli verdi, V1, V2 e V3 verdi.** Dettagli in fondo.

## In breve

M7c ha mostrato che Dory tradotto capisce che genere di nota serve, ma perde i
nomi. e5 invece i nomi li trova sempre. Qui si sommano i due punteggi e si guarda
se insieme trovano più parafrasi di e5 da solo. **Costo: zero GPU.** I vettori
delle 400 domande nuove sono già sul PC di fra e nessuno li ha ancora giudicati.

## L'indizio da cui si parte

*Domande già usate: 40 facili e 200 parafrasi di M7b. Percentuale con la nota
giusta fra le 4 proposte. Uscita intera in `esperimenti/m7c/estratto.txt`.*

| Lettore | Facili | Parafrasi |
|---|---|---|
| e5 tradotto | 100% | 23,5% |
| Dory tradotto | 7,5% | 31,5% |
| **Dory tradotto + e5 tradotto** | 100% | 29,5% |
| Dory che scrive + e5 tradotto | 100% | 24,0% |
| **Qwen tradotto + e5 tradotto** | 100% | 26,5% |

Le unioni provate sono 14 e Dory con e5 tradotto è la migliore vista a
posteriori (p = 0,036). Può essere fortuna: per questo servono domande nuove.

## Che cosa è fisso

- L'unione: per ogni domanda si calcola la somiglianza con tutte le note, si
  toglie la media, si divide per lo scarto e si sommano i due lettori, con lo
  stesso peso. È la voce «punti» di `esperimenti/m7c/unione.py`.
- Traduttori, varianti, domande, note e impronte: gli stessi di M7c.

## Soglie

**Prima i controlli.** Se uno è rosso, le domande nuove restano chiuse.

| | Soglia |
|---|---|
| **C1** | Sulle domande già usate, ogni lettore rifà i numeri dell'estratto, esatti |
| **C2** | Sulle 40 domande facili le tre unioni e le due versioni di e5 trovano la nota almeno nel 50% dei casi |
| **C3** | Sulle 40 domande legame nessuno supera il 10% |

C2 e C3 sono già verdi nell'indizio: stavolta sono stati provati prima su lettori
veri. **Controprova**: con le note mescolate C2 deve diventare rosso.

**Poi i risultati**, sulle 400 domande nuove, una volta sola.

| | Soglia | Che cosa vuol dire |
|---|---|---|
| **V1** | Dory + e5 tradotto almeno **4 punti** sopra e5, e5 tradotto e la loro somma, McNemar p < 0,01 contro ognuno | lo stato interno aggiunge qualcosa che e5 non ha |
| **V2** | Dory + e5 tradotto almeno **4 punti** sopra Dory che scrive + e5 tradotto, p < 0,01 | lo stato interno dice più del testo |
| **V3** | Qwen + e5 tradotto almeno **4 punti** sopra e5, e5 tradotto e la loro somma, p < 0,01 contro ognuno | la strada è usabile sul PC, dentro wwrr |

**La mia previsione**: V1 in bilico, V2 in bilico, V3 rosso.

Con 400 domande, un vantaggio vero di pochi punti può restare sotto la soglia. Un
rosso vuol dire «non dimostrato», non «inutile».

Si pubblicano anche i lettori da soli e le due metà, mie e di Mistral.

## Che cosa succede dopo

| Esito | Passo proposto |
|---|---|
| V3 verde | si progetta il traduttore di Qwen dentro wwrr |
| V1 verde, V3 rosso | il principio vale, ma serve un modello più grande di quello che wwrr fa girare |
| V1 rosso | si chiude il ramo dei traduttori. Restano le associazioni imparate dall'uso |

Dopo questa misura le 400 domande sono consumate, comunque vada.

## Risultati del 28-12-2026

Misura lanciata una volta sola, tutti i controlli verdi. Uscita intera in
`esperimenti/m7d/estratto.txt`.

*Percentuale di domande nuove con la nota giusta fra le 4 proposte, su 800 note.*

| Lettore | Tutte (400) | Di Claude (200) | Di Mistral (200) |
|---|---|---|---|
| **Dory + e5 tradotto** | **38,8** | 34,5 | 43,0 |
| Dory tradotto | 37,5 | 37,0 | 38,0 |
| **Qwen + e5 tradotto** | **33,2** | 29,5 | 37,0 |
| Dory che scrive + e5 tradotto | 31,0 | 26,0 | 36,0 |
| Qwen tradotto | 26,8 | 24,0 | 29,5 |
| e5 tradotto | 26,0 | 24,5 | 27,5 |
| e5 + e5 tradotto | 25,0 | 24,0 | 26,0 |
| Dory che scrive | 21,8 | 18,5 | 25,0 |
| e5 | 15,8 | 13,0 | 18,5 |
| Prefetch di oggi | 2,2 | 1,5 | 3,0 |

| | Confronto più stretto | Esito |
|---|---|---|
| **V1** | Dory + e5 tradotto su e5 tradotto: +12,8, p = 2,2e-10 | verde |
| **V2** | sullo stesso, ma con la frase scritta da Dory: +7,8, p = 0,00088 | verde |
| **V3** | Qwen + e5 tradotto su e5 tradotto: +7,2, p = 5,7e-05 | verde |

La previsione era sbagliata: V3 doveva essere rosso.

### Che cosa vuol dire

- **Lo stato interno aggiunge qualcosa che e5 non ha.** Vale per un modello da 4
  miliardi di parametri e, in misura minore, per uno da mezzo miliardo.
- **Con lo stesso modello, lo stato tradotto serve più della frase scritta.** È
  l'idea da cui era partito fra. La differenza però comprende anche il
  traduttore, che è stato allenato, mentre la frase passa da e5 così com'è.
- **L'unione serve soprattutto per i nomi.** Sulle parafrasi Dory da solo fa quasi
  uguale (37,5 contro 38,8), ma sulle domande facili passa dal 7,5% al 100%.

### Che cosa non vuol dire

- Anche il lettore migliore manca la nota in circa 6 casi su 10.
- I testi sono inventati, senza scuola e tempo libero nella metà di Mistral. Non
  sono le note vere di fra.
- Resta debole il caso in cui il bisogno si intuisce soltanto: in M7b nessuno
  superava il 9,5%.
- Velocità e memoria non sono misurate. Per usare Qwen + e5 sul PC servono due
  modelli, e wwrr oggi non fa girare e5.
- I traduttori sono allenati su SQuAD-it, licenza CC BY-SA 4.0: prima di
  distribuirli va guardato che cosa chiede.

Le 400 domande sono consumate.

**Precisazione del 28-12-2026.** Il «prefetch di oggi» misurato qui è il cammino
usato dall'hook di Vibe, `prefetch_predici_da_chiavi`. Il verbo `prefill` di
ddbb, che serve Claude Code, applica anche la decisione relativa [P12] e propone
molto meno. Qui non è stato misurato.
