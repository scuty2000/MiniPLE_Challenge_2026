# MiniPLE Challenge: presentazione HTML Slidev a tre temi

Data: 2026-12-16
Stato: proposta, in attesa di approvazione

## Intento

Trasformare `presentation/MiniPLE-Challenge-2026.pptx` in una presentazione
HTML Slidev in stile HLC Lab / Sapienza, con una narrazione riorganizzata in
tre parti distinte:

1. **Task & Data**: il problema NL→Bash, il modello di partenza, la domanda
   curated vs control, la pipeline dei dati e il formato di training;
2. **SFT**: setup controllato, curve di training, guadagno funzionale e costo
   di specializzazione;
3. **Evaluation**: metriche, validazione dei giudici e calibrazione umana,
   replica su 5 seed, factorial 2×2, IFEval, conclusioni, limiti e future work.

La presentazione resta in **inglese**, come il PPTX attuale e il report.
Il PPTX originale non viene modificato.

Il deck deve offrire **tre temi selezionabili**:

- **HLC Light**: tema ufficiale HLC/Sapienza, chiaro;
- **HLC Dark**: lo stesso tema in modalità scura;
- **MiniPLE Terminal**: identità scura verde terminale del PPTX originale,
  adattata alla leggibilità del deck HTML.

## Obiettivi

- Tre parti riconoscibili, con divider di sezione e una progressione chiara:
  domanda → metodo → risultati → interpretazione.
- Slide minimali: una claim per titolo, numeri leggibili, spiegazioni nelle
  note del relatore.
- Figure e grafici animati con componenti Vue click-driven, coerenti con lo
  stile `hlc-slidev` (layout stabile, pannelli non ancora introdotti attenuati,
  loop solo quando rappresentano un processo reale).
- Tre temi completi, commutabili a runtime senza ricaricare la pagina:
  HLC Light, HLC Dark, MiniPLE Terminal. Il tema deve essere selezionabile
  anche da URL per export e screenshot.
- Correggere le imprecisioni scientifiche e i difetti di layout del PPTX
  attuale, senza cambiare i risultati.
- Fornire sia il sorgente Slidev sia una build HTML statica in
  `presentation/miniple-slidev/dist/`.

## Non obiettivi

- Modificare dati, training, checkpoint, report, ledger o codice di
  valutazione.
- Modificare `presentation/MiniPLE-Challenge-2026.pptx`.
- Sostituire il report come fonte canonica: i numeri del deck sono una
  selezione verificabile dal report e dai risultati.
- Deployment pubblico, autenticazione o editing collaborativo.
- Aggiungere dipendenze al progetto Python.

## Vincoli

- I numeri devono corrispondere a `docs/sft/report.md`,
  `docs/sft/experiment-ledger.md`, `docs/sft/eval/seed_summary.json`,
  `docs/sft/factorial/` ed `eval_nl2bash/results/phase1/` e
  `eval_nl2bash/results/calibration/`.
- Il deck deve dichiarare quando un risultato è seed 1337, media su 5 seed,
  post-hoc o preliminare.
- Il factorial è post-hoc e a 1 seed; l'interazione embed ha CI che include
  zero. Non deve apparire come una vittoria del curated.
- La calibrazione umana è un campione stratificato di 100 unità; i giudici
  automatici sono stime, non verità funzionale.
- Nessun dato personale o credenziale nel deck o nei file di build.
- `node_modules/` e `dist/` non devono essere committati; il deck avrà un
  proprio `.gitignore`.

## Approcci considerati

1. **Solo HLC pulito.** Tema HLC ufficiale, chiaro/dark nativo.
   Massima aderenza alla skill, ma perde l'identità visiva del PPTX originale.
2. **HLC ibrido.** Cornice HLC con contenuti verdi terminale fissi.
   Mantiene l'identità originale, ma crea conflitto tra palette HLC e tema
   terminale e non sfrutta il dark mode HLC.
3. **Tre temi commutabili** (scelto). Il deck usa variabili CSS semantiche;
   HLC Light è il default, HLC Dark usa la modalità scura del tema, e
   MiniPLE Terminal applica una palette verde/nera con dettagli monospace.
   Lo stesso contenuto e gli stessi componenti funzionano in tutti e tre i
   temi. È la soluzione che soddisfa la richiesta e mantiene entrambe le
   identità.

## Struttura del deck

Percorso: `presentation/miniple-slidev/`.

Slide previste (21, con divider di sezione):

1. **Cover** — MiniPLE Project · Natural Language to Bash Commands; autori.
2. **Roadmap** — tre parti e domanda centrale del progetto.
3. **Divider: Part 1 · Task & Data**.
4. **From natural language to a working command** — terminale animato:
   richiesta NL, comandi alternativi, esecuzione e verifica del risultato.
5. **We start from a 50B-token base model** — diagramma del modello:
   146,496,016 parametri, 18 layer, contesto 2048, pre-training 50B token;
   freccia SFT → Evaluation.
6. **The question: curated or control?** — stesso budget di assistant token:
   curated 27,899 esempi / 489,884 token vs control 24,777 / 489,875;
   stesso modello, seed e iperparametri.
7. **A clean, hashed pool feeds both arms** — funnel animato:
   48,729 − 6,894 (eval barrier) − 1,449 (strict decontamination) − 4,725
   (duplicates) = 35,661 clean pool → curated e control; nota che test e dev
   non sono usati per il training né per la selezione.
8. **Only the assistant tokens are supervised** — tokenizzazione del chat
   template con mask animata: prompt non supervisionato, comando e
   `<|assistant_end|>` supervisionati; 1 epoch, batch effettivo 32,
   AdamW 1e-4 / Muon 2e-4, BF16, RTX 3090, costo ~0.06–0.08 GPU-h per run.
9. **Divider: Part 2 · SFT**.
10. **One recipe, two controlled runs** — stessi iperparametri; curated
    872 update / 0.079 GPU-h, control 775 / 0.061 GPU-h; seed 1337;
    replay di 20 update del curated solo nelle note/footnote.
11. **The control learns the task better on dev** — curva animata della dev
    masked CE (seed 1337): control sotto curated a ogni checkpoint;
    finali 0.960 vs 1.027. Asse x: assistant token visti (o update con
    etichetta esplicita).
12. **SFT works, but it specializes and forgets** — barre base 2.0% → seed
    1337 curated 27.0% / control 26.4% (embed judge), medie 5 seed 25.2% /
    24.0% mostrate separatamente; frozen general-text CE 2.80 → 3.62–3.73
    (+29–33%); HellaSwag 39.1% → ~36%. Wording: “general-text CE increases”,
    non “30–34% forgetting”.
13. **Divider: Part 3 · Evaluation**.
14. **Five metrics, from string match to execution** — card animate:
    Exact, Template, Syntax, Masked CE, icalfa; per ognuna cosa misura e
    cosa manca.
15. **Execution judges are useful, not ground truth** — validazione oracle
    Linux (gold 299/300; embed bash2 255/300, rotated 10/300; TF-IDF bash2
    197/300, rotated 2/300) e calibrazione umana (100 casi, 2 annotatori,
    κ 0.54 embed / 0.55 TF-IDF, precision embed 58%; stime umane 19.1% curated
    vs 28.3% control, post-hoc e fragili).
16. **Curated vs control: a tie across five seeds** — scatter 5 seed +
    intervallo: curated 25.20% vs control 23.95%, differenza +1.25 pp,
    95% CI [−1.82, +4.32], p = 0.36; seed 1337 27.0% vs 26.4%; control ha
    CE più bassa su dev/ALFA/L2.
17. **Factorial: the bundle is not one mechanism** — matrice 2×2 animata
    (Control, Cap-only, Quality-only, Curated) con embed/ALFA CE; interazioni
    post-hoc 1 seed: embed +5.4 pp [−2.3, +13.0], TF-IDF +9.7 pp
    [+3.1, +16.6]. Wording: la combinazione recupera accuracy rispetto ai
    componenti, non batte control.
18. **IFEval: a Bash specialist, not a general instruction follower** — barre
    base 13.5%, curated 13.0%, control 13.3%, linea di floor “echo prompt”
    25.0%.
19. **What we have done** — tre card di sintesi: SFT funziona; il bundle
    curated non dà un vantaggio funzionale significativo; specializzazione
    con costo di retention.
20. **Limits and next steps** — test pubblici, decontaminazione solo
    lessicale, giudice automatico con accordo umano moderato, factorial
    post-hoc a 1 seed; next: reasoning-before-command, più epoch/seed,
    selector/reranker appreso. Le run 2-epoch sono etichettate come pilot
    preliminare, non come risultato principale.
21. **Thank you** — chiusura.

Ogni slide avrà note del relatore in inglese con righe `[click]` per ogni
passo animato. I titoli delle slide affermano una tesi; i dettagli stanno
nelle note.

## Architettura del tema

- Il deck importa il tema `hlc-slidev` con `scripts/new-deck.sh`:
  `style.css`, `global-bottom.vue`, `public/` (loghi, stripes, font URW
  Gothic). Il footer HLC compare nelle slide di contenuto tramite
  `hlcFooter`.
- `style.css` viene esteso con variabili semantiche (`--bg`, `--fg`,
  `--muted`, `--card`, `--card-border`, `--accent`, `--accent2`, `--ok`,
  `--bad`, `--mono`, `--grid`) e override per:
  - HLC Light: default, palette ufficiale HLC/Sapienza;
  - HLC Dark: sotto `html.dark`, palette scura HLC;
  - MiniPLE Terminal: sotto `html.theme-terminal`, sfondo `#040A06`,
    card `#0A1A0F`, bordi/acento verde `#33FF66`, verde secondario
    `#2D6B43`, testo chiaro, cornice terminale e dettagli monospace; il
    footer HLC viene ricolorato coerentemente.
- `global-top.vue` (o componente montato lì) mostra un controllo discreto
  con tre pulsanti: `HLC Light`, `HLC Dark`, `Terminal`. Il controllo è
  nascosto in stampa/export, non copre titoli o footer, e supporta:
  - click diretto;
  - tasto `t` per ciclare i tre temi;
  - query `?theme=light|dark|terminal` per build/export e screenshot;
  - `localStorage` per ricordare l'ultima scelta;
  - il tasto `d` nativo di Slidev continua a funzionare per HLC Light/Dark.
- I componenti Vue delle figure usano solo variabili CSS semantiche, custom
  properties non scoped per i colori e stili scoped per il layout, come da
  convenzione `hlc-slidev`.
- Il tema Terminal non è un filtro CSS: cambia palette, bordi, tipografia
  monospace per codice/etichette e trattamento delle card, mantenendo
  contrasto e leggibilità; le figure restano le stesse.

## Animazioni

Componenti Vue click-driven (`:step="$clicks"`), senza `v-click` interno:

- `TerminalDemo`: richiesta NL → comandi candidati → esecuzione Docker →
  verdetto.
- `ModelDiagram`: modello, parametri, contesto, pipeline SFT/valutazione.
- `DataFunnel`: barriera eval, decontaminazione, deduplicazione, pool pulito,
  split curated/control.
- `ChatMask`: token del template, mask del prompt, target assistant.
- `DevCurves`: curva SVG che si disegna, punti evidenziati, etichette finali.
- `SftSummary`: barre base vs SFT, medie 5 seed, indicatore di forgetting.
- `MetricLadder`: cinque card rivelate in sequenza con “what it misses”.
- `JudgeCalibration`: matrice oracle set + pannello calibrazione umana.
- `SeedScatter`: cinque seed per braccio, media, bracketed CI, zero line.
- `FactorialMatrix`: quattro celle 2×2 e statistiche di interazione.
- `IfEvalChart`: barre con linea del floor echo.
- `ConclusionCards`: tre card di sintesi (eventualmente in due click).

Verifica: ogni slide viene fotografata in tutti e tre i temi con Chromium
headless; si controllano overflow, testi tagliati, contrasto, sovrapposizione
con footer e toggle, e stato dei click. La build HTML viene servita in locale
e verificata in un browser.

## File previsti

```text
presentation/miniple-slidev/
  slides.md
  package.json / package-lock.json
  style.css
  global-bottom.vue
  global-top.vue
  components/
    ThemeSwitch.vue
    TerminalDemo.vue
    ModelDiagram.vue
    DataFunnel.vue
    ChatMask.vue
    DevCurves.vue
    SftSummary.vue
    MetricLadder.vue
    JudgeCalibration.vue
    SeedScatter.vue
    FactorialMatrix.vue
    IfEvalChart.vue
    ConclusionCards.vue
  data/report.ts
  public/... (asset HLC copiati dalla skill)
  README.md (comandi dev/build/export)
  .gitignore
  dist/ (build HTML, non committata)
```

Documenti di progetto:

- `docs/superpowers/specs/2026-12-16-miniple-slidev-design.md` (questo file);
- `docs/superpowers/plans/2026-12-16-miniple-slidev.md` dopo approvazione.

## Criteri di accettazione

- `npm run build` (o comando equivalente documentato) produce una build HTML
  apribile e navigabile senza errori console bloccanti.
- Tutte le 21 slide sono leggibili nei tre temi, senza overflow oltre i
  margini HLC (44 px) né sovrapposizioni con footer/toggle.
- Il toggle cambia tema immediatamente, ricorda la scelta e funziona con
  `?theme=...`; il tasto `t` cicla i temi.
- I numeri mostrati sono verificati contro report/JSON; le note del relatore
  spiegano ogni click e ogni distinzione seed 1337 / 5 seed / post-hoc /
  preliminare.
- Il PPTX originale e i file scientifici restano invariati; nessun file
  `node_modules/` o `dist/` viene committato.
- Il deck è presentabile da browser in modalità presentatore e in stampa/export
  PDF.

## Rischi e decisioni

- **Slidev e Vite**: la build dipende da Node/npm; il deck avrà dipendenze
  locali alla propria cartella. Se manca Chromium per gli screenshot, si usa
  quello installato da npm/Playwright o si documenta il comando di verifica.
- **Lunghezza**: 21 slide includono 3 divider; il talk può essere accorciato
  nascondendo slide opzionali o riducendo i click. Il contenuto scientifico
  resta invariato.
- **Tema Terminal**: deve restare leggibile anche nelle slide con tabelle e
  grafici; le variabili CSS semantiche evitano override sparsi.
- **Export**: la commutazione via query parameter permette di generare
  screenshot/PDF in un tema scelto; il tema salvato in localStorage non deve
  rendere non deterministico l'export.
