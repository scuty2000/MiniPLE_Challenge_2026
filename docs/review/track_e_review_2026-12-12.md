# Track E — Revisione indipendente e nuovo esperimento

**Oggetto:** `feature/sft-multiepoch`, HEAD `47a2ed0` (12 dicembre 2026)
**Documento precedente:** `docs/review/track_e_audit.html`, snapshot `ade96c8`
**Perimetro:** codice del trainer SFT, pipeline dati, valutazione ALFA/NL2Bash,
coerenza report ↔ artefatti, e un nuovo esperimento di weight averaging
cross-recipe. Non è una revisione del pretraining A–D.

---

## 0. Esito in breve

Il nucleo scientifico del progetto resta solido: dati ricostruiti e hashati,
split congelati, maschera assistant-only, cinque seed, calibrazione umana,
risultati negativi conservati. Dopo l'audit precedente sono stati chiusi i bug
più concreti (`repeated_examples`, resume, guardie sugli split, W&B opzionale).

Restano tre problemi che vanno chiusi **prima** di presentare il ramo
multi-epoca come risultato:

1. **Nessun run `3ep`/`5ep` del report originale completa l'orizzonte
   nominale.** Tutti si fermano tra 1 e 2,3 epoche per early stopping, con LR
   ancora a `1e-5`–`8e-5`. La frase "2 epoche battono 3/5 epoche" non è quindi
   un test dell'orizzonte: è un test di uno schedule troncato. Il run `2ep`
   invece è completo e valido. In questa revisione abbiamo eseguito un `5ep`
   completo con `patience 0` (Sezione 5): il best resta 0.9737 a 1550, cioè
   peggiore del `2ep` 0.9368; il controllo conferma il negativo, ma per la
   ragione giusta (overfitting dello schedule lineare, non early stopping).
2. **I record ufficiali contraddicevano il report.** Il report dichiara
   primario il re-score `embed` via proxy (curated 81/300 = 27.00%, control
   79/299 = 26.42%, paired 80 vs 79), ma `docs/sft/eval/README.md`, i due
   `result_*.json`, il summary fattoriale e il ledger raccontavano ancora il
   backend legacy (26.94/26.62, 78 vs 78). In questa revisione abbiamo
   aggiunto una nota proxy-primary e un blocco `review_update_2026_12_12` ai
   JSON, senza cancellare il legacy; resta consigliato portare il proxy
   direttamente nella tabella del README (Sezione 3.2).
3. **La branch multi-epoca seleziona i modelli sui test ALFA/NL2Bash**, mentre
   il report principale afferma che i test non sono usati per la selezione.
   ALFA e NL2Bash sono benchmark pubblici di sviluppo, quindi non è una
   violazione etica, ma la frase va qualificata e la selezione va dichiarata.

Il nuovo esperimento (soup cross-recipe) è descritto nella Sezione 4. In breve:
la media dei pesi del modello curated 1-epoca (migliore su ALFA) e del control
2-epoche seed 1338 (migliore su NL2Bash) **abbassa la dev CE sotto entrambi i
genitori** (0.9044 vs 0.9233 e 1.0261) e **migliora tutti i metrici ALFA e
NL2Bash**: ALFA embed legacy 94/294 = 31.97% (vs 29.39% curated, 25.94%
control 2ep), ALFA TF-IDF 23.00% (vs 19.00%, 18.33%), NL2Bash exact 8.09% (vs
5.12%, 6.93%) e template 16.17% (vs 11.55%, 15.18%). Il guadagno è
significativo contro il
control 2ep su ALFA embed/TF-IDF e contro il curated su NL2Bash; contro il
curated su ALFA embed è +2.6 pp con p=0.47, quindi un segnale forte ma non
significativo a n=300. È il primo modello di questo progetto che non perde su
nessuno dei due benchmark.

Un follow-up del 13 dicembre (Sezione 4.6) testa l'ancoraggio al base:
`base005` porta L2 a **3.777** con ALFA embed 91/292 vs 94/294 (p=0.82) e
TF-IDF 64 vs 69 (p=0.18), ma perde NL2Bash template (88 vs 98, p=0.041);
`base010` è il campione di retention (L2 **3.678**) ma perde significativamente
TF-IDF e NL2Bash. È un Pareto ALFA+retention, non un free lunch.

---

## 1. Verifiche eseguite (evidenza, non solo lettura)

| Verifica | Comando | Esito |
|---|---|---|
| Starter check | `python3 scripts/check_starter.py` | `PASS` (33 file Python, shell, guardie) |
| Test top-level | `~/.venvs/sft-cuda/bin/python -m unittest discover -s tests` | **130 test, OK, 20 skip** |
| Test evaluation | `HF_HOME=~/.cache/huggingface-open HF_DATASETS_CACHE=$HF_HOME/datasets NL2BASH_ROOT=$PWD/../nl2bash_ext MINIPLE_NL2BASH_DATA=$PWD/data/nl2bash/processed ... -m unittest discover -s eval_nl2bash/tests` | **88 test, OK, 0 skip** |
| Dev CE dei genitori | `scripts/soup_cross_search.py` | curated 1ep **1.026109**, control 2ep s1338 **0.923275** (coincidono con i run originali) |
| Soup dev CE | stesso script, griglia α | minimo **0.904352** ad α=0.20 (20% curated, 80% control 2ep) |
| Valutazione soup | `scripts/eval_cross_soup.sh` | ALFA classic **21/300 exact**, **31/300 template**, **296/300 syntax**; TF-IDF **69/300**; embed **94/294**; NL2Bash exact **49/606**, template **98/606** |
| Retention soup | `scripts/eval_cross_retention.sh` | L2 CE **3.8871**; HellaSwag 35.86, PIQA 64.42, ARC-E 49.54, ARC-C 26.96 |
| Controllo 5ep completo | `runs/sft_control_5ep_total_full_s1337/metrics.jsonl` | `complete` a 3875, 5 epoche, `early_stopped=false`, best **0.973672** a 1550, last **1.349503** |
| Contatore ripetizioni | stesso `metrics.jsonl` | `repeated_examples=99.108` = 4 × 24.777: il fix del vecchio audit funziona |
| Parametri soup | somma dei tensori nei tre checkpoint | **146.496.016** in curated, control 2ep e soup: nessun parametro aggiunto |
| GPU | `nvidia-smi` | 1× RTX 3090 24 GiB; il solo altro job era il controllo 5ep, messo in pausa (`SIGSTOP`) durante l'`embed` per evitare contesa |

La suite CPU del progetto è quindi nello stato dichiarato dal report
(`130` + `88`), non nei conteggi vecchi (`40`, `62`) ancora presenti nei
record JSON.

---

## 2. Cosa è solido (da non toccare)

- **Pipeline dati e decontaminazione.** Split ricostruiti byte-for-byte,
  SHA256 pubblicati, audit lessicale esatto + near-duplicate, split `dev`
  separato dai test. Il controllo curated/control è davvero token-matched
  (489.884 vs 489.875 assistant token).
- **Trainer SFT.** Maschera assistant-only, shift unico, accumulo
  token-weighted, resume con optimizer/RNG/loader, checkpoint `best_dev`
  reale, lineage SFT distinta dal pretraining.
- **Valutazione.** Errori `icalfa` registrati e mai imputati; McNemar paired;
  cinque seed pre-registrati; calibrazione umana blind; IFEval deterministico;
  varianza di generazione misurata.
- **Onestà scientifica.** Il risultato principale curated-vs-control è
  negativo/inconcludente ed è presentato come tale; il factorial è etichettato
  post-hoc; l'ensemble è esplorativo; i risultati negativi sono conservati.
- **Riproducibilità.** `run_config.json`, manifest dei dataset, hash dei
  checkpoint, lock di output, guardie fresh/resume; i checkpoint opzionali
  sono verificati contro il manifest.

Questi punti sono la parte migliore del progetto e non richiedono modifiche.

---

## 3. Problemi residui

### 3.1 Bloccante scientifico — i run `3ep`/`5ep` non testano l'orizzonte

Tutti i run con `epochs > 2` si fermano prima dell'orizzonte nominale. La
tabella seguente è ricavata dai `metrics.jsonl` e dai `run_config.json`:

| Run | Epoche richieste | Best step | CE best | Stop step | Epoche completate | LR al best | LR allo stop |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sft_control_2ep_mb16_s1337` | 2 | 1550 | 0.936806 | 1550 | **2** | 6.7e-8 | 6.7e-8 |
| `sft_control_3ep_mb16_s1337` | 3 | 1550 | 0.954596 | 2000 | 2 | 3.4e-5 | 1.4e-5 |
| `sft_control_5ep_patience5_mb16` | 5 | 1550 | 0.972369 | 2000 | 2 | 6.1e-5 | 4.9e-5 |
| `sft_control_5ep_patience5_mb16_s1338` | 5 | 1500 | 0.962401 | 1900 | 2 | 6.2e-5 | 5.2e-5 |
| `sft_curated_5ep` | 5 | 800 | 1.108779 | 1000 | **1** | 8.3e-5 | 7.8e-5 |
| `sft_curated_5ep_lrcycle_decay025` | 5 | 872 | 1.027926 | 1000 | **1** | ~0 | 2.3e-5 |
| `sft_curated_5ep_lrcycle_decay010` | 5 | 872 | 1.027926 | 1000 | **1** | ~0 | 9.1e-6 |
| `sft_control_5ep_total_full_s1337` (nuovo) | 5 | 1550 | 0.973672 | 3875 | **5** | 6.1e-5 | ~0 |

Il problema è nel disegno, non nel codice: con `--early-stop-patience 2/5` e
`--eval-interval 100`, la patience conta **valutazioni ogni 100 update**, non
epoche. `--eval-at-epoch-end` aggiunge una valutazione al confine, ma non
cambia il conteggio. Un run con LR ancora alto viene quindi fermato prima che
lo schedule anneali; il suo "best" non è il best dell'orizzonte.

Conseguenze:

- La frase del `multiepoch-report.md` «The 2-epoch horizon is clearly better
  than 3/5 epochs on dev» non è supportata: i run 3/5 non arrivano mai al
  termine. È vera solo la parte «il run 2ep completo batte il best dei run
  3/5 troncati».
- Il commento del report «the 3ep run is still at higher LR and overfits» è
  corretto come meccanismo, ma contraddice la conclusione "orizzonte": se la
  LR è ancora alta, non è un test di overfitting da epoche.
- I run `lrcycle` con `peak_decay` sono un tentativo migliore, ma anche loro
  si fermano a 1,15 epoche: non testano 5 cicli.

**Fix minimo (prima della submission):** o si eliminano i claim su 3/5 epoche
e si tiene solo il confronto completo 1ep vs 2ep, oppure si rifà un run
`5ep` con `--early-stop-patience 0` (e, se si vuole testare l'epoca, una
patience che conti i confini di epoca). Il costo è ~12–25 minuti su una 3090.
La Sezione 5 riporta il run di controllo completo eseguito in questa
revisione: il best resta 0.9737 a 1550 (2 epoche), quindi il 2ep 0.9368 è
migliore. Il claim corretto è «sotto lo schedule lineare totale, 2 epoche
sono il miglior orizzonte; 5 epoche overfittano», non «più esposizione ai
dati fa male».

### 3.2 Bloccante di submission (in parte risolto) — record ufficiali legacy vs report proxy

Il report principale (`docs/sft/report.md`) dichiara il proxy come risultato
primario:

- curated **81/300 = 27.00%**, control **79/299 = 26.42%**, paired **80 vs
  79** su 299 task, McNemar p = 1.0;
- legacy: curated 80/297 = 26.94%, control 78/293 = 26.62%, paired 78 vs 78.

Ma gli artefatti ufficiali sono rimasti al legacy:

| File | Cosa dice | Riga |
|---|---|---|
| `docs/sft/eval/README.md` | 26.94/26.62, 78 vs 78, «legacy endpoint used, proxy not used» | 46, 64, 79–80 |
| `docs/sft/eval/result_curated.json` | limitation «Single seed», «44/300», «40 tests» | 312, 322, 328 |
| `docs/sft/eval/result_control.json` | stesse limitation stantie | 320, 330, 336 |
| `docs/sft/factorial/summary.md` | 26.62/26.94, 78/78 | 14, 17, 49 |
| `docs/sft/experiment-ledger.md` | 26.94/26.62, 78 vs 78, «only one seed», legacy | 142, 159, 241, 286, 325–326 |

Il report narrativo è corretto; l'ecosistema attorno lo era meno. **Stato
dopo questa revisione:** abbiamo aggiunto una nota `proxy-primary` in
`eval/README.md`, `factorial/summary.md` e `experiment-ledger.md`, e un blocco
`review_update_2026_12_12` nei due `result_*.json` con i numeri proxy e le
limitazioni corrette (5 seed, generation variability, calibrazione umana,
batch retention). I numeri legacy restano, etichettati come run precedente.
Resta consigliato mettere i numeri proxy direttamente nella tabella di
`eval/README.md` e non solo nella nota, così il primo numero che un revisore
vede è quello primario.

### 3.3 Importante — selezione sui test nella branch multi-epoca

Il report principale afferma (riga 17) «the final test splits are not used for
model selection» e (riga 218) «model selection used `dev` only». La branch
multi-epoca invece conclude:

- «the single best NL2Bash model is the 2-epoch control seed 1338»;
- «keep the old curated one-epoch checkpoint» per ALFA;
- il soup è scelto con pesi su `dev`, ma la raccomandazione finale usa i
  risultati ALFA/NL2Bash.

ALFA e NL2Bash sono benchmark pubblici di sviluppo, quindi la cosa è
ammissibile, ma va **dichiarata come selezione su development benchmark**,
non presentata come una conferma pulita. In alternativa, congelare una
porzione di `train_alfa_only` come ALFA-dev e usarla per la selezione. Il
report multi-epoca lo accenna a riga 136, ma la frase del report principale
resta più forte di quanto la branch possa permettersi.

### 3.4 Importante — claim "orizzonte" vs schedule

Anche il confronto completo 2ep vs 1ep cambia la lunghezza dello schedule:
il run 2ep usa un ciclo totale su 1550 update, l'1ep su 775. È un confronto
legittimo tra **budget di training**, non tra "epoche a parità di schedule".
La distinzione va scritta: il risultato è «2 epoche con LR cycle proporzionale
sono meglio di 1», non «più esposizioni ai dati sono meglio in sé». Per
quest'ultimo servirebbe lo stesso schedule per update e una continuazione a
LR bassa dopo il primo ciclo.

### 3.5 Importante — il modello 2ep non aveva retention/L2, e il curated 2ep è omesso dalla tabella ALFA

- `runs/eval_final_seed1338` contiene solo ALFA (classic, TF-IDF, embed). Non
  ci sono retention, L2 CE o masked CE. **Misura aggiunta in questa revisione**
  (`runs/eval_cross_retention/seed1338/`): il control 2ep seed 1338 ha L2 CE
  **4.0838** (contro 3.6199 del control 1ep e 3.7344 del curated 1ep) e
  ARC-Easy 47.98% (contro 51.43/49.37). Il modello "migliore su NL2Bash"
  dimentica quindi sensibilmente di più; il confronto va presentato come
  trade-off, non come guadagno gratuito.
- `runs/eval_final_curated2ep` esiste e contiene ALFA (79/295 embed legacy,
  53/300 TF-IDF, 99.0% syntax), ma la tabella ALFA del `multiepoch-report.md`
  non lo include. Va aggiunto o la tabella va dichiarata parziale.

### 3.6 Minori (debito di documentazione)

- `docs/sft/report.md:431` dice retention «base batch 8; SFT batch 16», ma
  `eval_nl2bash/run_all.sh` non passa `--batch-size` e il default di
  `scripts/evaluate.py` è 16: tutti hanno usato 16. Correggere la nota o
  registrare il batch nei JSON.
- `docs/sft/report.md:806` dice «44/300 ALFA predictions changed»; il record
  `generation_variability.json` riporta 68/79/40 cambi tra tre run. Il numero
  44 è di una coppia precedente non archiviata: usare 68/300 o etichettarlo.
- `eval_nl2bash/run_all.sh` riusa output esistenti senza confrontare l'hash
  del checkpoint: aggiungere il check su `predictions.meta.json`.
- Gli script di valutazione del 12 dicembre (`runs/eval_final_*.sh`) hanno
  path assoluti `/home/scutigliani/...`; per la submission conviene
  relativizzarli o spostarli in `scripts/`.
- `eval_for_simone.tgz` e `seeds_ifeval.tgz` (5,2 MB) sono nel repo root:
  valutare release/artifact storage.
- `docs/review/` era untracked; in questa revisione committiamo il nuovo audit
  e il vecchio HTML, così la submission contiene entrambi.

---

## 4. Nuovo esperimento — soup cross-recipe

### 4.1 Domanda e ipotesi

I due checkpoint migliori sono specializzati su metriche diverse:

- **curated 1-epoca seed 1337** (`runs/sft_curated_full/best_dev.pt`): miglior
  ALFA legacy (29.39% embed, 19.0% TF-IDF, 6.0% exact), dev CE 1.0261;
- **control 2-epoche seed 1338** (`runs/sft_control_2ep_mb16_s1338/best_dev.pt`):
  miglior NL2Bash (6.93% exact, 15.18% template, 98.51% syntax), dev CE
  0.9233, ALFA legacy 25.94% embed.

I due modelli partono dagli stessi pesi pre-addestrati e sono rimasti vicini
nello spazio dei pesi. Se sono nella stessa bacino (linear mode connectivity),
una media convessa scelta solo su `dev` può unire i due comportamenti senza
nuovo training. Se la dev CE peggiora a ogni α, l'ipotesi è falsificata.

### 4.2 Metodo (pre-registrato in `docs/sft/cross-soup/PROPOSAL.md`)

- Media dei pesi `α · curated + (1−α) · control2ep`, α ∈ {0, 0.1, …, 1.0},
  poi griglia fine 0.40–0.60 (la griglia fine non ha migliorato il minimo).
- Selezione **solo su `dev` assistant CE**; nessun test letto durante la
  selezione.
- Valutazione del modello scelto con la stessa pipeline legacy del 12 dicembre
  (ALFA classic, TF-IDF, embed; NL2Bash classic), così il confronto con i
  genitori è omogeneo.
- Verifica: α=0 e α=1 riproducono la dev CE dei genitori; buffer interi
  identici; parametri invariati (146.496.016).

### 4.3 Dev CE (selezione)

| α (peso curated) | Dev CE |
|---:|---:|
| 0.0 (control 2ep puro) | 0.923275 |
| 0.1 | 0.910647 |
| **0.2** | **0.904352** |
| 0.3 | 0.905650 |
| 0.4 | 0.912791 |
| 0.5 | 0.922364 |
| 0.6 | 0.939479 |
| 0.7 | 0.955692 |
| 0.8 | 0.975893 |
| 0.9 | 1.000353 |
| 1.0 (curated 1ep puro) | 1.026109 |

La curva è convessa: il minimo (0.9044) è **sotto entrambi i genitori**, un
guadagno di 0.019 nats rispetto al control 2ep e 0.122 rispetto al curated.
Non c'è barriera di loss: i due checkpoint sono nello stesso bacino.

### 4.4 ALFA e NL2Bash (valutazione)

Risultati ALFA (300 task, backend legacy, stessa pipeline del 12 dicembre):

| Modello | Exact | Template | Syntax | TF-IDF | Embed |
|---|---:|---:|---:|---:|---:|
| curated 1ep (genitore A) | 18/300 = 6.00% | 30/300 = 10.00% | 293/300 = 97.67% | 57/300 = 19.00% | **87/296 = 29.39%** |
| control 2ep s1338 (genitore B) | 15/300 = 5.00% | 27/300 = 9.00% | 293/300 = 97.67% | 55/300 = 18.33% | 76/293 = 25.94% |
| **soup α=0.20** | **21/300 = 7.00%** | **31/300 = 10.33%** | **296/300 = 98.67%** | **69/300 = 23.00%** | **94/294 = 31.97%** |

NL2Bash (606 task):

| Modello | Exact | Template | Syntax | String |
|---|---:|---:|---:|---:|
| curated 1ep | 5.12% | 11.55% | 98.35% | 5.94% |
| control 2ep s1338 | 6.93% | 15.18% | 98.51% | 8.75% |
| **soup α=0.20** | **8.09%** | **16.17%** | **99.01%** | **9.24%** |

Test paired McNemar su NL2Bash (606 task comuni):

| Confronto | Exact | Template | String |
|---|---:|---:|---:|
| soup vs curated 1ep | 49 vs 31; 25/7; **p=0.0021** | 98 vs 70; 42/14; **p=0.0002** | 56 vs 36; 28/8; **p=0.0012** |
| soup vs control 2ep | 49 vs 42; 11/4; p=0.119 | 98 vs 92; 17/11; p=0.345 | 56 vs 53; 11/8; p=0.648 |

Il soup è quindi il miglior modello su **tutti** i metrici riportati:
nessun genitore domina l'altro su tutto, ma il soup sì. Il guadagno è
statisticamente significativo contro il curated su NL2Bash e contro il control
2ep su ALFA embed/TF-IDF; contro il genitore forte sulla singola metrica i
guadagni sono positivi ma non significativi (n=300 ALFA, n=606 NL2Bash).

Test paired McNemar (ALFA classic, 300 task comuni):

| Confronto | Exact | Template | Syntax |
|---|---:|---:|---:|
| soup vs curated 1ep | 21 vs 18; 10/7 discordanti; p=0.629 | 31 vs 30; 11/10; p=1.0 | 296 vs 293; 4/1; p=0.375 |
| soup vs control 2ep | 21 vs 15; 7/1; p=0.070 | 31 vs 27; 7/3; p=0.344 | 296 vs 293; 4/1; p=0.375 |

Il soup è il miglior modello ALFA classic osservato su tutte e tre le metriche
di superficie, ma con n=300 le differenze paired non sono significative. Il
vantaggio è quindi un segnale consistente, non una vincita statistica.

Sul giudice TF-IDF il soup ottiene **69/300 = 23.00%**, contro 57/300 = 19.00%
del curated e 55/300 = 18.33% del control 2ep. I test paired:

| Confronto TF-IDF | Soup | Genitore | Discordanti | p (McNemar) |
|---|---:|---:|---:|---:|
| soup vs curated 1ep | 69/300 | 57/300 | 20/32 | 0.126 |
| soup vs control 2ep | 69/300 | 55/300 | 5/19 | **0.0066** |
| control 2ep vs curated 1ep | 55/300 | 57/300 | 28/30 | 0.896 |

Il guadagno rispetto al control 2ep è significativo anche senza correzioni;
quello rispetto al curated è +12 task ma non raggiunge la soglia classica. È
il risultato funzionale più forte del nuovo esperimento.

Sul giudice `embed` (il primario del report, qui nella variante legacy del 12
dicembre) il soup ottiene **94/294 = 31.97%**, contro 87/296 = 29.39% del
curated e 76/293 = 25.94% del control 2ep. I paired:

| Confronto embed | Soup | Genitore | Discordanti | p (McNemar) |
|---|---:|---:|---:|---:|
| soup vs curated 1ep | 93/293 | 86/293 | 31/38 | 0.470 |
| soup vs control 2ep | 94/293 | 76/293 | 7/25 | **0.0021** |
| control 2ep vs curated 1ep | 75/292 | 86/292 | 32/43 | 0.248 |

Il soup è il miglior modello anche sul giudice primario: +2,6 pp sul curated
(positivo ma non significativo a n=300) e +6,0 pp sul control 2ep
(significativo). È il primo checkpoint del progetto che non perde su nessuno
dei due benchmark rispetto al migliore genitore specializzato.

### 4.5 Retention e limiti

Retention misurata con lo stesso protocollo di `eval_nl2bash/run_all.sh`
(`scripts/evaluate.py`, batch 16; L2 `evaluate_loss.py`, batch 20):

| Modello | HellaSwag acc_norm | PIQA acc | ARC-Easy acc | ARC-Challenge acc_norm | L2 CE |
|---|---:|---:|---:|---:|---:|
| base 50B (riferimento) | 39.07 | 67.52 | 58.38 | 27.90 | 2.7996 |
| curated 1ep | 35.69 | 63.44 | 49.37 | 26.54 | 3.7344 |
| control 1ep | 35.94 | 63.76 | 51.43 | 27.90 | 3.6199 |
| control 2ep s1338 | 35.51 | 63.11 | 47.98 | 26.71 | 4.0838 |
| **soup α=0.20** | **35.86** | **64.42** | 49.54 | 26.96 | 3.8871 |

Il soup recupera la maggior parte del forgetting del genitore 2ep (L2 CE
3.887 vs 4.084; ARC-E 49.54 vs 47.98; PIQA 64.42 vs 63.11) e ha il miglior
PIQA tra i modelli SFT. Resta però peggiore del curated 1ep su L2 CE
(3.887 vs 3.734); su ARC-E è leggermente sopra il curated (49.54 vs 49.37)
ma sotto il control 1ep (51.43). Rispetto al base, tutti i modelli SFT
dimenticano molto: il soup non è un free lunch, è un compromesso migliore.

Limiti dichiarati: il soup è selezionato su `dev` (NL2Bash), quindi è
sbilanciato verso il genitore 2ep; ALFA/NL2Bash sono benchmark pubblici di
sviluppo; il backend legacy del 12 dicembre non è il proxy primario del report,
quindi i numeri del soup non vanno mescolati con la Tabella XI del report
senza un re-score omogeneo. Il risultato è una prova di concetto di weight
averaging cross-recipe, non un nuovo stato dell'arte.

### 4.6 Follow-up 13 dicembre — base-anchored three-way soup

La letteratura recente sul forgetting (WiSE-FT; Liang & Yang 2026,
arXiv:2612.03595) predice che ritrarre i pesi fine-tunati verso il base
recuperi la loss sorgente con un costo funzionale di secondo ordine. Ho testato
la predizione con una combinazione convessa a tre vie:

```
w_base · base50B + w_curated · curated1ep + w_control · control2ep
```

con rapporto curated/control 20/80 e `w_base` da 0 a 0.50; selezione solo su
`dev`. Il dettaglio è in `docs/sft/base-anchor-soup/README.md`.

| Candidato | L2 CE | ALFA embed | ALFA TF-IDF | NL2 exact | NL2 template | NL2 syntax |
|---|---:|---:|---:|---:|---:|---:|
| cross-soup | 3.887 | **94/294** | **69/300** | **49/606** | **98/606** | **600/606** |
| `base005` (5%) | 3.777 | 91/292 | 64/300 | 48/606 | 88/606 | 596/606 |
| `base010` (10%) | **3.678** | 84/295 | 59/300 | 42/606 | 79/606 | 590/606 |

`base005` **soddisfa la regola pre-registrata scritta** (L2 3.777 < 3.887,
dev +0.0016 nats, ALFA embed 91 vs 93, p=0.82), ma perde significativamente
NL2Bash template (88 vs 98, p=0.041). `base010` è il campione di retention
(L2 3.678, HellaSwag 36.60, ARC-C 27.30) ma perde 3.5 pp ALFA embed e
significativamente su TF-IDF e NL2Bash. Quindi: **Pareto su ALFA+retention al
5%, non free lunch su tutti i task**. Il cross-soup resta il task-specialist;
`base005` è l'alternativa retention-first; `base010` è retention-only.

---

## 5. Esperimento di controllo — 5 epoche complete

### 5.1 Disegno

Per separare «orizzonte» da «early stopping» è stato eseguito un run di
controllo completo con la stessa ricetta, split e seed del `2ep`:

```
TRAIN_SPLIT=train_control_matched  SEED=1337
EPOCHS=5  LR_CYCLE=total  WARMUP_STEPS=50
EARLY_STOP_PATIENCE=0  EVAL_AT_EPOCH_END=1
MICRO_BATCH=16  GRAD_ACCUM=2  LR=1e-4  MUON_LR=2e-4
```

Sono 3.875 update (5 × 775), 123.885 esempi e 2.449.375 assistant target:
lo stesso schedule lineare del `2ep`, semplicemente stirato su 5 epoche.
Nessuna early stopping, nessuna selezione sul test.

### 5.2 Esito

![Dev assistant CE vs completed epochs for the complete 2ep and 5ep controls](fig_horizon.png)

| Step | Epoca | Dev CE | Nota |
|---:|---:|---:|---|
| 775 | 1 | 1.017315 | fine epoca 1 |
| 1500 | ~1.94 | 0.984831 | ancora in miglioramento |
| **1550** | **2** | **0.973672** | **best** (LR 6.1e-5) |
| 1600 | ~2.06 | 1.069892 | salto: inizio overfitting |
| 2000 | ~2.6 | 1.092597 | |
| 2400 | ~3.1 | 1.210416 | |
| 2800 | ~3.6 | 1.237616 | |
| 3200 | ~4.1 | 1.351290 | training loss 0.053 |
| 3800 | ~4.9 | 1.351744 | |
| 3875 | 5 | **1.349503** | fine orizzonte, `complete` |

Il best del run completo è **0.973672 a 1550**, cioè a 2 epoche; dopo il
confine di epoca la dev CE sale e si assesta intorno a 1.35 mentre il training
loss scende a ~0.05. È overfitting classico, non un problema di early stopping.

### 5.3 Interpretazione

- Il `2ep` seed 1337 (0.936806) resta migliore del `5ep` completo (0.973672).
- I vecchi run `3ep`/`5ep` troncati avevano già il loro best a 1550
  (0.9546/0.9724), sopra il `2ep`: continuare non li avrebbe migliorati.
  La conclusione del report («2 epoche meglio di 3/5») ora ha un controllo
  completo, ma va riformulata come **effetto dello schedule lineare**, non
  come effetto causale dell'esposizione ai dati.
- Un schedule con decadimento per epoca (`--lr-cycle=epoch`) resta
  potenzialmente interessante, ma i run esistenti si fermano a 1 epoca e non
  testano 5 cicli. Non è stato eseguito un `5ep` epoch-cycle completo: è il
  prossimo esperimento naturale, non un risultato di questa revisione.
- Costo: 43 minuti di wall-clock (0.72 GPU-h) su una RTX 3090, inclusa la
  contesa con la valutazione; 2.449.375 assistant target, zero nuovi dati.
  Il run è in `runs/sft_control_5ep_total_full_s1337/` e il `metrics.jsonl`
  finale riporta `complete`, `epochs_completed=5`, `early_stopped=false`,
  `best_step=1550`, `best_val_loss=0.973672`, `last_val_loss=1.349503`.

### 5.4 Cosa cambia per la submission

Il claim multi-epoca può restare, ma con due correzioni: (i) dire che il
confronto è tra schedule completi, non tra orizzonti; (ii) aggiungere il
control `5ep` completo come evidenza che il 2ep è il miglior orizzonte
*con questa ricetta e questo schedule*. Il run `5ep` non va presentato come
"5 epoche fanno peggio" in assoluto: con un LR cycle per epoca il risultato
potrebbe cambiare, e non è stato testato.

---

## 6. Raccomandazioni

**Prima della submission (in ordine di impatto):**

1. Correggere/qualificare il claim multi-epoca: il run completo `5ep` è stato
   eseguito (Sezione 5) e conferma il 2ep, ma il confronto va presentato come
   effetto dello schedule, non come orizzonte causale. Non presentare come
   "orizzonte" ciò che è uno schedule troncato.
2. Allineare i record ufficiali al proxy primario: `eval/README.md`,
   `result_curated.json`, `result_control.json`, `factorial/summary.md`,
   `experiment-ledger.md`. Tenere il legacy in una sezione etichettata.
3. Dichiarare la selezione sui development benchmark nella branch multi-epoca.
4. Retention/L2 e masked CE per il 2ep e il soup sono state misurate in questa
   revisione (Sezione 4.5 e `runs/eval_cross_retention/`): il 2ep ha L2 4.0838
   e il soup 3.8871, contro 3.7344 del curated 1ep. Riportare il trade-off,
   non solo il guadagno sui benchmark.
5. Aggiornare le limitation stantie (5 seed, test count attuale, generation
   variability 68/79/40, retention batch 16/16).

**Se si vuole un risultato nuovo da presentare:**

- il soup cross-recipe è la strada più economica e più "accademica" (Model
  Soups, Wortsman et al. 2022): zero nuovi token, dev CE migliore di entrambi
  i genitori, e migliori su tutti i metrici ALFA/NL2Bash (Sezione 4). È il
  nuovo modello consigliato, ma va ri-valutato con il proxy primario e con la
  retention dichiarata (L2 3.887 vs 3.734 del curated 1ep: trade-off, non
  free lunch).
- Il follow-up base-anchored (Sezione 4.6) è la variante retention-first:
  `base005` porta L2 a 3.777 con ALFA invariato, al costo di NL2Bash template
  (88 vs 98). Non è il default; è la scelta giusta se il criterio primario è
  la retention.
- Il run `5ep` completo con patience 0 (Sezione 5) non batte il 2ep
  (0.9737 vs 0.9368) e chiude la questione con un negativo ben controllato.

---

## Appendice — comandi

```bash
# Test
~/.venvs/sft-cuda/bin/python -m unittest discover -s tests
NL2BASH_ROOT="$PWD/../nl2bash_ext" \
MINIPLE_NL2BASH_DATA="$PWD/data/nl2bash/processed" \
~/.venvs/sft-cuda/bin/python -m unittest discover -s eval_nl2bash/tests

# Soup: selezione su dev + valutazione
~/.venvs/sft-cuda/bin/python scripts/soup_cross_search.py
bash scripts/eval_cross_soup.sh

# Retention (se eseguita)
bash scripts/eval_cross_retention.sh

# Base anchor: griglia, checkpoint, valutazione, retention
~/.venvs/sft-cuda/bin/python scripts/soup_base_anchor_search.py
~/.venvs/sft-cuda/bin/python scripts/soup_base_anchor_make.py \
  --weights 0.05 0.19 0.76 --out runs/base_anchor_soup/base005.pt
bash scripts/eval_model_full.sh base005 runs/base_anchor_soup/base005.pt
bash scripts/eval_base_anchor_retention.sh base005 base010
```
