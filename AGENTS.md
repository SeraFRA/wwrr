# AGENTS.md — il metodo di collaborazione di questo repo

Per l'AI che ci lavora e per l'umano che la guida. Il metodo viaggia da
**ddbb** (memoria), repo fratello di wwrr: contratto, ciclo, regole dei
test e onestà sono **intatti** — le regole qui sotto non sono gusti,
sono cicatrici. Cambia solo la sezione "questo repo specificamente".
Dove una regola cita artefatti di ddbb (il formato .ddbp, la specifica
Lean in `formal/`, `filo.h`, i suoi gate) sta citando la storia del
fratello, non questo repo: in wwrr la stessa regola varrà sui **suoi**
artefatti, quando esisteranno — e finché non esistono non si finge che
esistano.

## Il contratto

- L'umano porta la **direzione come metafora o domanda**, mai come specifica.
- L'AI traduce la metafora in **meccanica**: nome della tecnica nel mondo
  reale, matematica, il più piccolo sistema completo che la realizza.
- Il fine è **capire, non ricevere**: ogni scelta si spiega coi suoi numeri.
- L'AI sbaglia come tutti: quando sbaglia, i bug si documentano. La
  credibilità dell'AI è pagata in post mortem, non promessa.

## Le due regole dell'ordine (imparate il 10-12, vedi post mortem)

- **Un ordine che cambia direzione non si ricorda: si cita.** Fermare un
  lavoro, annullare, cancellare, tornare indietro si eseguono solo se la
  frase è nel messaggio più recente e si può **copiare** da lì: una
  citazione si ricopia, non si ricostruisce. Se si ricostruisce è
  un'invenzione, e un'invenzione con le virgolette è peggio di un errore
  senza. Nel dubbio si chiede e si resta fermi: costa un giro, non una
  giornata.
- **Prima di lasciare un ramo, il lavoro non committato va in un commit di
  parcheggio.** Sempre, non quando sembra servire: un `checkout` che
  scarta il working tree non si annulla, e il parcheggio costa un comando.
  Il ramo, poi, non si cancella prima che l'umano abbia visto il merge.

## Il ciclo (per ogni capitolo o funzionalità)

1. **METAFORE** — parti dalla frase dell'umano, riconoscila, chiamala col
   suo nome nel mondo reale (Bitcask, LSM, MinHash, timing wheel...).
2. **MECCANICA** — implementa il più piccolo sistema completo che la
   realizza; il contesto didattico non scusa finestre tagliate.
3. **MISURA** — numeri confrontati con la teoria, sempre; percentili, non
   medie; il dato onesto anche quando smentisce l'idea.
4. **POST MORTEM** — ogni bug trovato si scrive (a) nel punto esatto del
   codice dove viveva, (b) nel registro italiano di
   `didattica/post-mortem.md`, con la storia completa; il commit che lo
   ripara lo dichiara in inglese in una riga, col suo sha nel registro.

## Le regole dei test (indiscutibili)

*Nota di viaggio: le istanze che citano artefatti di ddbb (il formato
.ddbp, la specifica Lean, i suoi gate e i suoi numeri) sono la storia
del repo fratello, ereditata intatta. In wwrr le stesse regole varranno
sui suoi artefatti, quando esisteranno.*

- **Stampare non è bloccare**: un test che stampa l'errore senza far
  fallire il processo non è un test. EXIT != 0.
- **Il confronto senza soglia non è un gate**: "0 == 0" non è verde.
  Ogni asserzione quantitativa ha una soglia numerata.
- La demo è il **banco di prova**: ogni invariante ha il suo gate, e un
  contratto rotto ferma tutto.
- Prima di pushare: compila pulito, gira il banco, guarda la CI.
  Il warning non commentato non è letteratura: è un bug latente
  (un `-Wall` in questo repo ha trovato un overflow reale prima del run).
- **Anche il modello formale ha il suo gate**: per il formato .ddbp esiste una specifica Lean in formal/ con teoremi su determinismo e rifiuto, e formal/gate/run_gate.py confronta il validatore Lean con l'unpack C su file validi e corrotti (44 confronti, 0 divergenze allo spike del 20-12). Prima di pushare una modifica a verifica_archivio/valida_entry/motore_unpack si lancia quel gate: la prova vale sul modello Lean, il gate tiene insieme modello e C. Non va in CI (toolchain ~500 MB); i limiti dichiarati stanno in docs/formal-verification-spike.md.
- **Un gate che prova un cammino solo non è un gate.** Il rilascio si prova
  come lo prova chi scarica: un database **col suo nome**, scritto e riletto,
  col file che deve nascere su disco — non il binario senza argomenti, che
  gira in RAM ed era l'unico cammino che funzionava (la 0.1.1 è uscita così:
  non apriva una path nuova, e nessuno se ne accorse per 36 commit).
- **Un artefatto con una data è un bug quando il codice gli è corso
  davanti.** Trentasei commit dopo un tag, l'allegato non è "un po'
  vecchio": si ritaglia un rilascio da HEAD prima di raccontarlo a
  qualcuno.
- **Un numero scritto a mano è un derivato senza gate.** Le tabelle dei
  banchi si committano come estratto piccolo (un bit per domanda e per
  braccio) e un gate le ricalcola confrontandole col testo: la
  tracciabilità o si committa o non si promette. In questo repo un `3 / 53`
  sbagliato è sopravvissuto per giorni perché nessuno lo ricalcolava.
- **Anche l'elenco delle eccezioni e' un derivato.** Un gate che urla su
  un dataset sintetico si zittisce dichiarandolo, ma la dichiarazione e'
  una lista scritta a mano: quando il dataset cresce, la lista resta
  indietro e il gate torna rosso **senza che nessuno lo guardi** (il
  passo `igiene del repo` e' rimasto rosso per sette commit il 18-12,
  `815fec0`). Ogni eccezione si stampa a ogni giro **col nome del file e
  quante righe ha saltato**: una lista muta non si vede, una contata si'.
- **Un'accusa si paga con un gate, e il gate si guarda mordere.** La lista
  dei bug di un audit esterno (o di un altro modello) è una lista di
  **ipotesi**: si verifica riga per riga sul codice di oggi, e quando
  l'accusa è "questo letterale non c'è" la risposta non è un'occhiata ma un
  test che lo prova — e che si è visto **rosso** iniettando il difetto in una
  copia dei sorgenti fuori dall'albero. Il 17-12 un audit ha dichiarato che
  `search`/`prefill`/`open` avrebbero escluso le chiavi col primo byte oltre
  `0xC3` (limite alto scritto `"ÿÿÿÿ"` invece di `"\xff\xff\xff\xff"`): il
  letterale non c'era, ma nessun gate apriva un db con chiavi non ASCII,
  quindi la smentita era un'opinione fino a `strumenti/prova-utf8.py` — che
  sul mutante è sceso a 2/5 su `search` e 2/5 su `prefill`, esattamente sulle
  chiavi `Ω`, U+4E2D, U+1F701. Un rosso che non si è mai visto non è un gate; un
  verde che non si è mai visto rosso nemmeno.

## Il codice

*Nota di viaggio: come sopra — le istanze ddbb (`banco/`, `strumenti/`,
`python/`, `filo.h`, `prefetch.c`, i gate [P15]/[M16] e i loro numeri)
sono la storia del fratello; le regole viaggiano intatte e in wwrr
varranno sui suoi file.*

- C11 puro, zero dipendenze oltre la stdlib; `-Wall -Wextra -Wpedantic`
  sempre.
- **Il Python misura, non serve**: vive in `banco/` e `strumenti/`, mai nel
  prodotto. Il solo Python che l'utente installa e' il client (`python/`), e
  importa solo la libreria standard. `strumenti/prova-leggerezza.py` lo
  controlla a ogni push (import dall'AST, e le librerie linkate dal binario:
  solo libc/libm/loader); il Python misura, il prodotto e' C.
- **Invariants-first**: le regole contrattuali si scrivono PRIMA del
  codice. Otto trappole catturate a tavolino valgono più di otto run
  di debug; e quando una scappa lo stesso, il contratto dice esattamente
  quale asserzione mancava.
- **Una passeggiata sola**: se per fare una cosa servono due giri sugli
  stessi byte, il primo giro è un bug di progetto — non un'ottimizzazione
  rimandata. L'elenco delle chiavi si chiedeva in due passate d'arena
  (contare, poi copiare): su 20k chiavi **+78/+79%** di passi e una
  `malloc` per chiamata. Ora `prefetch_elenco_chiavi()` fa conto e copia
  nella stessa passeggiata, con una riserva di sessione che cresce a
  potenze di due: a regime una passata e zero allocazioni. Il gate
  `[P15]` legge i passi dal motore (64 passi per 64 chiavi) e si è visto
  **rosso** rimettendo la doppia passata (128).
- **Una fonte di verità**: tutti i dati derivati (indici, filtri, firme)
  si ricostruiscono da una fonte sola, con una funzione di derivazione
  sola. Nessun derivato contiene puntatori: solo offset.
- **I nomi sul filo sono un derivato anche loro**: verbi, argomenti e chiavi
  di payload del protocollo vivono in `filo.h` (`FILO_V_*`, `FILO_A_*`,
  `FILO_K_*`) e il prodotto li usa da lì — server e consumatori insieme. I
  banchi (`prove/`) restano a letterali di proposito: sono il cliente
  esterno, e il loro mestiere è rompersi se il contratto cambia. Un
  letterale in un consumatore di prodotto è un bug, e lo dice
  `strumenti/prova-filo.py`, che confronta le costanti con le risposte del
  server vero.
- **Morte atomica**: ogni cammino che invalida uno stato lo marca e lo
  conta nello stesso istante, in una sola funzione. Chi risponde paga
  un controllo solo.
- **Un idioma che vive in casa si cita, non si ricorda.** Il limite
  superiore di un intervallo a pieno range è **quattro byte** `\xff`, e
  l'idioma sta in `ui.c`, `prefetch.c` e `prefetch_cliente.c`. Scritto come
  quattro *lettere* `U+00FF` e passato con lunghezza 4, il limite diventa
  `0xC3 0xBF 0xC3 0xBF` e ogni chiave che comincia sopra U+00FF (greco,
  cirillico, CJK, emoji) sparisce da `search` e da `open` **senza un errore**:
  `[]` e `null`, col `get` esatto che la trova. Successo il 17-12 (post
  mortem): il gate in `demo_mcp` `[M16]` punto 5 lo tiene fermo con due chiavi
  greche scritte in escape C11.
- L'orologio è del chiamante: niente tempo da muro dentro le decisioni.
  Lo stesso vale per il **lessico**: il ponte dei tipi si DEDUCE dalla forma
  (`renew` dentro `renewal`; la casa di una chiave è il suo primo segmento),
  ma una **traduzione** non si deduce da niente, ed è una decisione di chi
  conosce la propria memoria. Fino al 18-12 quella decisione era una tabella
  scritta a mano dentro `prefetch.c` — tre famiglie, esattamente quelle del
  banco — e accanto, in `copertura_e_servizio`, tre namespace saltati per nome,
  gli stessi tre. Il cablaggio sulla fixture, invisibile a chi leggeva i numeri.
  Ora è il lessico del chiamante (`prefetch_lessico_*`, `MOTORE_LESSICO`) e il
  prodotto, senza dichiarazione, usa il ponte dedotto. Misurato: dedotto 14/20
  sul banco, col lessico del banco 20/20 (la differenza è la traduzione, sei
  casi); sui namespace mai tarati 10/10 in entrambi i modi, con la sola
  differenza della confidenza minima (0,779 contro 0,565). La lezione:
  **ciò che si deduce si deduce, ciò che è una decisione la dichiara chi
  chiama** — e un elenco scritto a mano dentro il motore è la fixture che si
  misura addosso.
- Il formato su disco è un contratto: si cambia solo con un loader che
  legge entrambe le versioni.

## L'onestà come API

- Confidenze dichiarate; ambiguità dichiarata (gruppo dei pari-merito
  invece di fingere certezza); silenzio invece d'invenzione; il "forse"
  del filtro distinto dal "no" dell'indice.
- I limiti si dichiarano in testa al file, non si scoprono in produzione.
- **Prima di accusare il lettore, guarda come ha sbagliato il modello — e
  conta la tipologia in un bit.** La fase 12 ha fatto sembrare
  `ddbb-prefill` il peggiore dei cinque bracci a 1,5B (71,67%, 34 sbagliate):
  33 di quelle erano **scuse** («I'm sorry, but I can't assist with that.»)
  con la nota giusta davanti — una riga `secrets/password-…: valore` sembra
  una credenziale rubata. Il guardrail del modello stava per essere
  raccontato come un guasto del recupero. L'errore ha un nome, e se il nome
  non sta nel dato non è un numero: `verdetti.py` estrae un bit di rifiuto
  per domanda e per braccio, e la colonna «of which apologies» è un gate.

- Le decisioni su cosa NON entra sono parte del progetto (l'obitorio):
  una tecnica esclusa col motivo scritto vale quanto una inclusa.

## Questo repo specificamente

- **Che cos'è wwrr**: motore di inferenza **C11** per **SLM su CPU**,
  repo fratello di ddbb (memoria). Pochi modelli, fatti bene: la
  **vertical slice viene prima di qualsiasi ambizione**. Le soglie della
  slice sono **preregistrate in `docs/DESIGN.md` prima del codice** — si
  cambiano solo con un commit che lo dichiara, mai dopo aver visto i
  numeri.
- **C11 puro, zero dipendenze oltre la stdlib**; `-Wall -Wextra
  -Wpedantic -Werror` sempre, in locale e in CI: un warning non
  commentato è un bug latente.
- **Focus**: SLM su CPU, **pochi modelli** — la slice ne usa UNO
  (Qwen2.5-0.5B). Ogni modello nuovo si guadagna con un gate, non con
  una promessa.
- **Lingua**: italiano per commenti, docs didactici e registro dei post
  mortem (`didattica/post-mortem.md`). IN INGLESE due sole cose, quelle
  che vede chi arriva da fuori: i **commit** (compatti: soggetto + poche
  righe quando servono, niente citazioni interne — la storia profonda va
  in italiano nel registro) e la **faccia** `README.md` (TL;DR, comandi,
  numeri).
- Commit: trailer standard `Generated by Mistral Vibe.` +
  `Co-Authored-By: Mistral Vibe <vibe@mistral.ai>`.
- **Il repo GitHub non esiste ancora** (regola di questa fase): nessun
  push, nessuna creazione di remote finché l'umano non dà il via dopo
  aver visto README e design doc. La regola si toglie quando il repo
  esiste.
- **Rapporto fraterno con ddbb — integrazione per contratto, non per
  codice condiviso.** wwrr espone **hidden states** e **tool calling**;
  ddbb fornisce la **memoria** via interfaccia dichiarata. Vale la regola
  del lessico [P13] di ddbb: **chi chiama dichiara** — ciò che si deduce
  si deduce, ciò che è una decisione la dichiara chi chiama. wwrr non
  indovina il lessico di ddbb, ddbb non indovina l'architettura di wwrr:
  il contratto si scrive in `docs/` PRIMA del codice che lo implementa.
  Nessun `#include` fra i due repo: riusare codice di ddbb dentro wwrr,
  se mai servirà, sarà una decisione esplicita dell'umano, non un default.
- **Gate caratteri** prima di ogni commit (le mani veloci scrivono
  alfabeti impossibili; in ddbb è successo quattro volte, l'ultima in
  arabo dentro un messaggio — motivo per cui il gate è una WHITELIST:
  una blacklist è sempre in ritardo sull'alfabeto successivo. Permesso
  solo: latino esteso, greco, punteggiatura, frecce, matematica, euro).
  Il `next if -B $f` è la riga che salta i file binari: un gate che
  legge tutto muore su un binario ("Malformed UTF-8, fatal") — e muore
  **prima** di dire PULITO, che è peggio di un falso negativo perché
  sembra un problema di contenuto:

  ```bash
  perl -CSD -e 'my $h=0; for my $f (@ARGV) { next if -B $f; open my $F,"<",$f or next;
    my $n=0; while(<$F>){$n++; utf8::decode($_);
      while(/([^\x00-\x7F])/g){ my $c=$1;
        unless($c =~ /^[\x{00A0}-\x{00FF}\x{00C0}-\x{024F}\x{0370}-\x{03FF}\x{2010}-\x{2027}\x{2190}-\x{21FF}\x{2200}-\x{22FF}\x{20AC}]$/){
          print "$f:$n: U+" . sprintf("%04X", ord($c)) . "\n"; $h++; } } } }
    print $h==0?"PULITO\n":"FALLITO $h\n";' $(git ls-files)
  ```

- Build (quando il Makefile esisterà): `make` su Linux, `mingw32-make`
  su Windows/MSYS2. Banco di prova: ogni gate gira da sé, **EXIT != 0**
  se un contratto si rompe.
- Su Windows il Device Guard può bloccare le exe appena compilate nella
  cartella del progetto (exit 126): attendere alcuni secondi, o compilare
  fuori dalla cartella.
- **L'obitorio** (cosa NON faremo) sta in `docs/DESIGN.md`, sezione (c):
  una tecnica esclusa col motivo scritto vale quanto una inclusa.

## Replicare altrove

Copia questo file. Tieni intatti contratto, ciclo, regole dei test e
onestà: sono l'ossatura che ha retto un progetto da zero a un motore con
CI verde. Sostituisci solo la sezione "questo repo specificamente". Se
inizia a pesare: parti comunque dal ciclo in quattro mosse — è il minimo
che ha reso "ha spaccato".
