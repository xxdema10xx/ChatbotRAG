# ChatbotRAG

Chatbot RAG didattico che risponde in italiano usando esclusivamente il testo
estratto dai PDF caricati. Ogni risposta mostra i chunk recuperati, con nome del
file e numero di pagina. Il testo e gli embedding sono archiviati localmente in
ChromaDB nella cartella `./chroma_db`.

## Architettura

```text
PDF caricati
    |
    v
pypdf (testo per pagina) -> chunk con overlap -> embedding predefiniti Chroma
                                                   |
                                                   v
Domanda -> embedding della domanda -> ricerca dei top K chunk (default 6)
                                                   |
                                                   v
                                prompt contestualizzato -> LLM
                                                   |
                                                   v
                                    risposta + fonti in Streamlit
```

Il flusso è implementato a mano: non usa LangChain né LlamaIndex. Chroma usa
i propri embedding predefiniti, senza richiedere una chiave API per gli embedding.

## Installazione ed esecuzione

È richiesto Python 3.11 o successivo. Da PowerShell, nella root del progetto:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Modifica `.env` con il provider e il modello desiderati, poi avvia:

```powershell
streamlit run app.py
```

Carica uno o più PDF dalla sidebar e premi **Indicizza**. Quando l'indicizzazione
è terminata, inserisci la domanda nel campo della chat. La conversazione resta
nello stato della sessione Streamlit; l'archivio Chroma è persistente su disco.

Per eseguire i test:

```powershell
python -m pytest
```

## Configurazione del provider LLM

Imposta `LLM_PROVIDER` e `LLM_MODEL` nel file `.env`:

- **Anthropic**: `LLM_PROVIDER=anthropic`, `LLM_MODEL=<modello>` e
  `ANTHROPIC_API_KEY=<chiave>`.
- **OpenAI**: `LLM_PROVIDER=openai`, `LLM_MODEL=<modello>` e
  `OPENAI_API_KEY=<chiave>`.
- **Ollama**: `LLM_PROVIDER=ollama`, `LLM_MODEL=<modello installato localmente>`.
  Se Ollama non è in ascolto all'indirizzo predefinito, configura
  `OLLAMA_BASE_URL` (per esempio `http://localhost:11434`).

Per Ollama non serve una API key: il server deve essere avviato e il modello
deve essere già disponibile localmente.

Il numero iniziale di chunk recuperati si configura con `TOP_K` nel file `.env`
(default `6`, intervallo consentito `1`-`10`). Lo slider **Chunk da recuperare**
nella sidebar permette di modificarlo per le domande durante l'esecuzione.

## Limiti noti e possibili miglioramenti

- Il recupero usa similarità vettoriale semplice; un reranking potrebbe migliorare
  l'ordine dei passaggi recuperati.
- Non è inclusa una valutazione automatica della qualità delle risposte o del
  recupero: si possono aggiungere dataset di domande e metriche dedicate.
- Il chunking è basato su caratteri e non sulla struttura semantica del PDF;
  chunking semantico o basato su paragrafi potrebbe preservare meglio il contesto.
- I PDF scansionati senza testo estraibile richiedono un passaggio OCR, non incluso.
- I documenti indicizzati non vengono rimossi automaticamente quando si avvia
  una nuova sessione; la cartella `chroma_db` contiene l'archivio persistente.

Testando il chatbot su un PDF di due pagine (7 chunk), ho individuato due limiti
del retrieval che diventerebbero più rilevanti su basi documentali più grandi.

### 1. Soglia di similarità

Il retriever restituisce sempre i `TOP_K` chunk più vicini alla domanda, anche
quando nessuno è davvero pertinente: con una domanda fuori tema le fonti vengono
mostrate comunque, e la risposta "non ho trovato l'informazione" dipende solo dal
system prompt. Una soglia di distanza configurabile permetterebbe di scartare i
chunk poco rilevanti e, se non ne resta nessuno, di rispondere senza chiamare
l'LLM, riducendo costi e rischio di allucinazioni.

### 2. Reranking

Con `TOP_K=4` la risposta sui requisiti era incompleta (5 requisiti su 8) perché il
chunk con gli ultimi punti non veniva recuperato. Portare `TOP_K` a 7 ha risolto
il problema, ma solo perché il documento è piccolo: in pratica venivano passati
al modello tutti i chunk. Su documenti grandi si potrebbe recuperare un numero
maggiore di candidati e riordinarli con un modello di reranking (es. un
cross-encoder), tenendo nel prompt solo i più utili.
