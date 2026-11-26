# Viewer come documentazione visiva dei dati

Data: 2026-11-26
Stato: design proposto, in attesa di approvazione

## Intento

Trasformare `viewer.py` da esploratore di JSONL a una documentazione visiva
navigabile del dataset NL2Bash / InterCode-ALFA. La documentazione deve
rispondere, per ogni scelta, a quattro domande:

- **cosa** viene usato (fonti, campi, tokenizer, template, split);
- **come** viene costruito (download, decontaminazione, deduplicazione, filtri,
  tokenizzazione);
- **perché** quella scelta è necessaria (contaminazioni, qualità, controllo
  sperimentale, limiti);
- **quando** usare un artefatto (solo test finale, dev per le decisioni,
  training per i due gruppi).

Il lettore di riferimento è un revisore che non ha visto la chat: deve poter
capire il lavoro in pochi minuti, poi approfondire senza leggere tutto il
report.

## Obiettivi

- Una navigazione a sei pagine, ognuna con uno scopo chiaro.
- Numeri e tabelle letti da `split_manifest.json`, `analysis.json` e
  `source_manifest.json`, non ricopiati a mano nel testo.
- L'attuale explorer resta disponibile come pagina dedicata, con tutte le
  funzioni già verificate.
- UI in italiano, con i termini tecnici standard in inglese quando servono
  (`split`, `prompt`, `token`, `loss`, `SFT`).
- Aspetto curato usando solo elementi nativi Streamlit; niente CSS custom.
- Nessuna modifica ai dati, alla pipeline, al tokenizer o ai documenti
  canonici.

## Non obiettivi

- Addestramento, valutazione o generazione di comandi.
- Nuove dipendenze oltre a Streamlit già installato.
- Deployment pubblico o autenticazione.
- Riscrittura di `report.md`, `provenance.md` o
  `nl2bash-data-pipeline.md`: restano la fonte canonica.
- Grafici che richiedano un motore diverso da Vega/Altair o dalle immagini già
  generate.

## Approcci considerati

1. **Documentazione multi-pagina + explorer** (scelto). `st.navigation` e
   `app_pages/`; una pagina per concetto, explorer separato. È la forma più
   leggibile per un revisore e la più estendibile.
2. **Singola pagina con tab.** Più rapida, ma lunga e con documentazione e
   filtri che competono per l'attenzione.
3. **Solo documentazione statica.** Riusa il report e le immagini, ma perde
   l'interattività e non sfrutta il viewer.

## Architettura

### File

- `viewer.py`: entrypoint e navigazione. Definisce `st.set_page_config`, il
  controllo dei dati e `st.navigation`.
- `app_pages/1_panoramica.py`
- `app_pages/2_fonti.py`
- `app_pages/3_contaminazione_split.py`
- `app_pages/4_esplora.py`
- `app_pages/5_ricetta_gruppi.py`
- `app_pages/6_riproducibilita_limiti.py`

Le pagine sono script diretti, non funzioni `render()`, come richiesto da
Streamlit. Ogni pagina importa solo i moduli condivisi che le servono.

### Moduli condivisi

- `viewer_data.py`: percorsi, loader cachati, estrazioni sicure dai JSON,
  ordinamento degli split, descrizioni e ruoli, funzioni per le tabelle di
  sintesi. Non deve esporre le liste enormi di duplicati contenute nel
  manifest.
- `viewer_ui.py`: piccoli helper di presentazione (intestazione di pagina,
  scheda, callout, riga di metriche, tabella con `alt=`). Solo elementi nativi.

### Navigazione

`viewer.py` crea:

1. `Panoramica` — `:material/dashboard:`
2. `Le fonti` — `:material/database:`
3. `Contaminazione e split` — `:material/account_tree:`
4. `Esplora i dati` — `:material/table_view:`
5. `Ricetta e gruppi` — `:material/science:`
6. `Riproducibilità e limiti` — `:material/fact_check:`

La sidebar è gestita da `st.navigation`. L'explorer aggiunge i propri filtri
nella sidebar solo quando è la pagina attiva.

### Gestione dei dati mancanti

L'entrypoint controlla `data/nl2bash/processed/split_manifest.json`. Se manca,
mostra il messaggio già presente e i comandi `download` / `build`, poi
`st.stop()`. Le pagine non devono fallire con traceback.

### Allineamento tra build locale e analisi

La build locale è la fonte autorevole per conteggi, hash e righe degli split.
`docs/data/nl2bash/analysis.json` è un artefatto derivato e contiene uno
snapshot del manifest con cui è stato prodotto.

- `viewer_data.check_alignment()` confronta gli SHA256 degli split nello
  snapshot di `analysis.json` con quelli del manifest locale.
- Se coincidono, la pagina 3 può mostrare sovrapposizioni, soglie e controlli
  di leakage.
- Se non coincidono, l'app mostra un avviso persistente e la pagina 3 omette i
  numeri derivati dall'analisi, mostrando solo la tabella degli split locali e
  il comando `python prepare_nl2bash_data.py analyze`.
- Se `analysis.json` manca, stesso comportamento: la documentazione di base
  resta disponibile, le sezioni derivate no.
- Il controllo non modifica né rigenera i dati; è solo un guardrail di
  coerenza.

## Contenuto delle pagine

### 1. Panoramica

- Titolo, sottotitolo e stato: “documentazione dei dati, sola lettura”.
  Un badge di stato distingue “build e analisi allineati” da “analisi da
  rigenerare”.
- Quattro metriche: sorgenti, coppie grezze, split finali, controlli di
  leakage.
- Schema del flusso: fonti → verifica hash → inventario → decontaminazione →
  deduplicazione → split → filtri/controllo → tokenizzazione → analisi.
- Mappa “cosa trovi dove”: una riga per pagina con la domanda a cui risponde.
- Riquadro “in una frase”: due fonti di coppie NL-comando, due test congelati,
  un dev per le decisioni, due gruppi di training appaiati per token.

### 2. Le fonti

- Perché due fonti: NL2Bash è il riferimento storico; InterCode-ALFA aggiunge
  dati e un test verificato, ma il suo train è contaminato.
- Schede per NL2Bash, InterCode-ALFA e tokenizer con licenza, revisione,
  SHA256, ruolo e conteggi grezzi. Per il tokenizer la licenza non è
  dichiarata nel repository: la scheda dice “asset dell'assignment, licenza
  non specificata” e riporta la revisione upstream, senza inventare una
  licenza.
- Tabella degli split grezzi con righe, prompt unici, comandi unici.
- Nota qualitativa di preprocessing: una piccola quota di campi ALFA è stata
  trimmmata; nessun test è stato modificato. I conteggi esatti restano nel
  documento canonico, non vengono ricopiati nella UI.

### 3. Contaminazione e split

- Il problema in tre punti: gli split ufficiali NL2Bash non sono disgiunti;
  ALFA train contiene molto test NL2Bash; ALFA train e ALFA test condividono
  comandi.
- Tabella delle sovrapposizioni con righe coinvolte, prompt/comandi unici,
  match esatti e near-duplicate. Se l'analisi non è allineata al build locale,
  questa sezione e il grafico non vengono mostrati: compare invece l'avviso e
  il comando per rigenerare `analysis.json`.
- Grafico della sensibilità alla soglia per ALFA train vs ALFA test e vs test
  NL2Bash.
- Policy: decontaminazione rigorosa, variante permissiva conservata,
  deduplicazione esatta con preferenza NL2Bash.
- Tabella dei nove split finali: righe, token di input, token della risposta,
  ruolo e “quando usarlo”.
- Riquadro sui leakage check: tutti zero, con l'avvertenza che i due test non
  sono indipendenti tra loro.

### 4. Esplora i dati

- Breve introduzione: “qui vedi i dati reali, non esempi inventati”.
- Filtri: split, testo, sorgente, utility, difficoltà; paginazione.
- Tabella e dettaglio dell'esempio selezionato.
- Per ALFA, scelta tra comando A e comando B.
- Template chat, token, loss mask e JSON, con la stessa nomenclatura già
  corretta.
- Un caption “quando usare questo split” sempre visibile.

### 5. Ricetta e gruppi

- Ipotesi: i filtri di qualità migliorano l'accuracy funzionale a parità di
  token della risposta, rispetto a un controllo casuale.
- Due gruppi: `train_curated` e `train_control_matched`; stessa procedura e
  stesso budget, solo la selezione degli esempi cambia.
- Grafico a barre di righe e token dei due gruppi.
- Tabella dei filtri e dei rifiuti: comando troppo lungo, placeholder, prompt
  troppo lungo, sintassi non valida, limite per utility.
- Confondenti dichiarati: filtri raggruppati, limite che rimuove solo `find`,
  più esempi nel gruppo curated a parità di token, near-duplicate lessicali,
  test non indipendenti, ALFA train non verificato, template a turno singolo.
- Criteri di falsificazione e “quando” ogni split può essere usato.

### 6. Riproducibilità e limiti

- Comandi: `download`, `build`, `analyze`, `streamlit run viewer.py`.
- Ambiente: Python, `requirements-data.txt`, `requirements-viewer.txt`.
- Tabella degli SHA256 degli split e delle fonti; revisioni e licenze.
- Limiti: dati non distribuiti nel repo, valutazione SFT su un altro branch,
  nessun claim di qualità senza run addestrata, test pubblici non equivalenti
  a un test held-out dell'insegnante.
- Collegamenti ai documenti canonici tramite percorso.

## Scelte visive

- `st.container(border=True)` per le schede; `st.metric` per i numeri;
  `st.badge` per stati come “congelato”, “PASS”, “sperimentale”.
- Tabelle con `st.dataframe`, `hide_index=True`, `width="stretch"` e `alt=`.
- Grafici con `st.bar_chart` / `st.altair_chart` su piccoli DataFrame costruiti
  dai JSON; immagini esistenti con `st.image` e `alt=` solo dove aggiungono
  contesto.
- `st.tabs` solo per contenuti brevi e già caricati; niente lavoro pesante
  dentro tab o expander chiusi.
- Niente icone emoji nelle etichette; Material Symbols dove disponibili.
- Testi in sentence case, paragrafi brevi, ogni sezione con un “perché”.

## Prestazioni e stato

- `@st.cache_data` per manifest, analysis, righe degli split; `cache_resource`
  per il tokenizer.
- Le pagine caricano solo ciò che mostrano. L'explorer carica il JSONL dello
  split selezionato.
- Le chiavi dei widget dell'explorer sono prefissate con `explore_` per non
  collidere con lo stato delle altre pagine.
- `analysis.json` è circa 2 MB e il manifest contiene liste di duplicati non
  necessarie alla UI: i loader restituiscono solo i campi usati.

## Accessibilità

- `alt=` su tabelle, immagini e grafici.
- Nessuna informazione affidata solo al colore.
- Etichette esplicite; niente label vuote.
- Tabelle leggibili anche senza grafico; ogni grafico ha una tabella o una
  caption di sintesi.

## Verifica

- `python -m py_compile viewer.py viewer_data.py viewer_ui.py app_pages/*.py`.
- Test `AppTest` in `tests/test_viewer.py` (skip se Streamlit non è
  installato): entrypoint, tutte le pagine, cambio split, ricerca, dettaglio,
  comando B ALFA, assenza di eccezioni.
- Test del guardrail di allineamento: manifest e snapshot coerenti passano;
  uno SHA256 alterato produce l'avviso e nasconde le sezioni derivate.
- Verifica manuale con il server Streamlit e agent API su una porta locale:
  `status: ready`, nessuna eccezione, log senza warning.
- Controllo che i numeri mostrati coincidano con il manifest e che nessuna
  pagina modifichi i file dati.

## Rischi e mitigazioni

- **Pagine multipagina e AppTest**: verificare `switch_page` con i path reali;
  in caso di problemi, testare ogni pagina come script separato.
- **Dati locali mancanti**: messaggio unico nell'entrypoint, non traceback.
- **Testi che invecchiano**: numeri dinamici; le descrizioni qualitative
  restano nei documenti canonici.
- **Peso del manifest**: estrarre solo i campi necessari e non mostrare le
  liste di duplicati.
- **Analisi stantia**: il guardrail di allineamento impedisce di mescolare
  numeri di build diverse; la pagina 3 degrada in modo esplicito invece di
  mostrare dati dubbi.
- **Confusione tra documento e risultato**: badge “dati”, “pipeline”,
  “esperimento proposto”; nessuna pagina deve sembrare un risultato di
  addestramento.

## Criterio di accettazione

La documentazione è accettata quando un revisore può, senza aprire il report:

1. capire da dove vengono i dati e cosa è stato verificato;
2. capire perché è stata fatta la decontaminazione e vedere i numeri;
3. distinguere test, dev, gruppo sperimentale e controllo;
4. aprire un esempio reale e vedere template, token e loss mask;
5. capire quali limiti rendono i risultati non ancora definitivi.
