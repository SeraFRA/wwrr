# Che cosa si chiede a Mistral

Cinque richieste uguali, una per gruppo di temi, 60 righe l'una. Mistral non sa
a che cosa servono. Le righe si prendono nell'ordine in cui arrivano:
`domande.py filtra` scarta quelle che violano le regole e tiene le prime 200.
Nessuna si corregge a mano.

Temi: 1 casa e condominio; 2 lavoro e ufficio; 3 informatica e programmazione;
4 viaggi, cucina e salute; 5 scuola, sport, animali, soldi e tempo libero.

```
Scrivi 60 coppie domanda-appunto in italiano sul tema: {TEMA}.
Sono gli appunti personali di una persona inventata. Per ogni coppia:
- la domanda è breve e naturale, come la direbbe a voce chi non ricorda una cosa;
- l'appunto contiene la risposta, breve e concreta (un nome, una data, un posto,
  una quantità, un motivo), con fatti inventati;
- l'appunto ha una chiave di due parole separate da una barra, tutta minuscola,
  per esempio  lavori/pareti ;
- REGOLA IMPORTANTE: nessuna parola della domanda deve comparire nella chiave o
  nell'appunto, nemmeno in un'altra forma (scade/scadenza, pagare/pagamento);
- l'appunto deve rispondere solo a quella domanda; domande tutte diverse.
Rispondi solo con 60 righe, senza numeri e senza commenti, in questo formato:
domanda|chiave|appunto
Esempio:
con che tinta abbiamo dipinto il salotto?|lavori/pareti|bianco latte opaco, due mani
```
