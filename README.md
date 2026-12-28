<p align="center">
  <img src="./assets/readme/hero.svg" width="100%" alt="MiniPLE Track E: data quality vs. quantity in NL-to-Bash fine-tuning. Primary ALFA embed result: curated 27.00% versus control 26.42%, five-seed difference +1.25 pp with 95% CI from -1.82 to +4.32. A real training example shows the natural-language request for the top five CPU-consuming processes and its Bash command.">
</p>

<p align="center">
  <strong>Luca Scutigliani · Simone Mazzi · Alessio Marini</strong><br>
  Sapienza University of Rome · MiniPLE Challenge 2026
</p>

<p align="center">
  <a href="docs/sft/report.md">📄 Full report</a> ·
  <a href="docs/sft/experiment-ledger.md">📓 Experiment ledger</a> ·
  <a href="docs/sft/eval/README.md">📊 Evaluation</a> ·
  <a href="docs/sft/factorial/README.md">🧪 Factorial</a> ·
  <a href="docs/sft/ensemble/README.md">🧩 Ensemble</a>
</p>

---

## ✨ TL;DR

> **The headline is a clean, controlled negative result.** Full supervised
> fine-tuning dramatically improves NL→Bash behaviour over the supplied
> 50B-token checkpoint, but the **curated data recipe does not beat a
> token-matched random control**: primary ALFA `icalfa` `embed` accuracy is
> **27.00% curated vs 26.42% control** (paired 80 vs 79 on 299 shared tasks,
> exact McNemar `p = 1.0`), confirmed across **five seeds per arm**
> (`+1.25 pp`, 95% CI `[−1.82, +4.32]`).

The project is a complete Track E study: controlled SFT, full evaluation on
InterCode-ALFA and NL2Bash, five-seed replication, IFEval, blind human
calibration, a post-hoc 2×2 factorial, and an exploratory cross-model selector —
with all raw evidence, failed pilots, hashes, and costs preserved.

## 🎯 What we tested

Can full supervised fine-tuning turn the supplied 50B-token MiniPLE checkpoint
(`146,496,016` parameters) into a useful natural-language-to-Bash assistant,
and does a curated data recipe beat a random sample of the same clean pool at
a fixed assistant-token budget?

<p align="center">
  <img src="./assets/readme/study-map.svg" width="100%" alt="Study at a glance: base 50B MiniPLE with 146,496,016 parameters; token-matched curated and control SFT arms with 489,884 and 489,875 assistant tokens; evaluation with ALFA embed proxy as primary, TF-IDF, exact match, retention, five seeds, IFEval and human calibration; and follow-up post-hoc factorial and exploratory ensemble analyses.">
</p>

- Both arms start from `baselines/50b/final_l3_mix.pt` (`957249a4…a7898`) and
  use the frozen tokenizer/chat template, assistant-only shifted loss, seed
  1337, one epoch, and a fresh MuonAdamW optimizer.
- **Curated** — `27,899` examples, `489,884` assistant tokens, `872` unique
  updates (plus a documented 20-update restart replay).
- **Control** — `24,777` examples, `489,875` assistant tokens, `775` updates.
- **What changes** — four filters at once: syntax validity, placeholder
  removal, length limits, and a per-utility cap. The comparison therefore tests
  the **curation bundle**, not one isolated filter; the main result is
  replicated with seeds 1338–1341.

## 🚀 Results at a glance

| Metric | Curated SFT | Control SFT | Base 50B |
| --- | ---: | ---: | ---: |
| ALFA `embed`, proxy (primary) | **81/300 = 27.00%** | **79/299 = 26.42%** | 6/300 = 2.00% |
| ALFA TF-IDF | 56/300 = 18.67% | 51/300 = 17.00% | 1/300 = 0.33% |
| ALFA exact match | 19/300 = 6.33% | 16/300 = 5.33% | 0/300 = 0.00% |
| ALFA masked CE | 0.9407 | 0.9026 | 3.9688 |
| Frozen L2 CE | 3.7344 | 3.6199 | 2.7996 |
| NL2Bash template match | 68/606 = 11.22% | 86/606 = 14.19% | 1/606 = 0.17% |

The primary `embed` row excludes benchmark errors; control has one `icalfa`
error (task 185) and no value is imputed. All other ALFA rows use the
errors-as-wrong convention. The truncating-proxy re-score is the primary
`embed` result; the earlier legacy-endpoint run (78 vs 78 on 292 shared tasks)
is kept as a historical record.

- **Primary paired test** — tie: curated `80` vs control `79` on 299 shared
  tasks (`p = 1.0`); legacy endpoint `78` vs `78` on 292 (`p = 1.0`). Against
  base (`6/300` on proxy `embed`), SFT is decisive.
- **Likelihood and retention** — control has lower held-out assistant CE on
  `dev` (`0.9599` vs `1.0268`), ALFA (`0.9026` vs `0.9407`), NL2Bash (`0.9263`
  vs `1.0023`), and audit-clean subsets; the five-seed `dev` CE difference is
  `+0.0755` nats `[+0.0674, +0.0836]`. Both arms forget relative to base:
  frozen L2 CE is `2.7996` (base), `3.6199` (control), `3.7344` (curated), and
  HellaSwag, PIQA, and ARC-Easy also decline.
- **Five-seed replication** (seeds 1337–1341) — `embed` difference `+1.25 pp`
  (curated mean 25.20% vs control 23.95%), 95% CI `[−1.82, +4.32]`,
  `p = 0.358`; TF-IDF `+0.32 pp`, `[−2.86, +3.51]`. Control keeps lower dev,
  ALFA, and L2 CE across seeds.
- **IFEval** (541 prompts, 834 instructions) — prompt-level strict accuracy:
  curated `13.0%`, control `13.3%`, base `13.5%`, all below the `25.0%` echo
  floor; the SFT training prefix `Write a bash command for: ` is confounded
  with fine-tuning in this measurement.
- **Human calibration** (100 stratified curated/control predictions) — Cohen's
  κ `0.54` for `embed`, `0.55` for TF-IDF; human-estimated accuracy `19.1%`
  curated vs `28.3%` control (post hoc, interval includes zero).
- **Post-hoc 2×2 factorial** — on proxy `embed`: control `26.42%`, cap-only
  `24.00%`, quality-only `24.00%`, curated `27.00%`; primary interaction
  `+5.35 pp` `[−2.34, +13.04]` on 299 common tasks (legacy endpoint `+6.92 pp`
  on 289). TF-IDF interaction `+9.69 pp` `[+3.11, +16.61]`. On NL2Bash,
  quality-only is strongest (template `89/606` vs curated `68/606`); cap-only
  is worse than control. One seed, post hoc: a mechanism and a trade-off, not a
  globally best arm.
- **Exploratory candidate selection** — legacy-endpoint oracle union `108/292 =
  36.99%` versus `78/292`, but label-free selectors do not recover the gap.
  Not re-scored through the proxy; no deployable ensemble win claimed.

## 📈 Key figures

<p align="center">
  <img src="docs/sft/figures/main_arms_curves.png" width="100%" alt="Development assistant cross-entropy and training loss curves for the curated and control SFT arms; control has lower dev CE throughout.">
</p>

<p align="center"><em>Development assistant CE and training loss for the two main arms. Curated is worse on held-out assistant likelihood at every checkpoint and every seed.</em></p>

<p align="center">
  <img src="assets/readme/five-seeds.svg" width="100%" alt="Five-seed ALFA embed proxy accuracy per seed and arm; curated mean 25.20 percent, control mean 23.95 percent, difference +1.25 percentage points with 95% confidence interval from -1.82 to +4.32 crossing zero.">
</p>

<p align="center"><em>Five-seed replication on ALFA <code>embed</code> (proxy): the confidence interval crosses zero.</em></p>

## 🧭 Where the evidence lives

- **📄 [Full report](docs/sft/report.md)** — IEEE-style report: method, data,
  protocol, results, ablations, discussion, limitations, reproducibility, and
  references.
- **📓 [Experiment ledger](docs/sft/experiment-ledger.md)** — runs, configs,
  commands, hashes, token accounting, GPU costs, failed/superseded pilots, and
  decisions.
- **📊 [Evaluation records](docs/sft/eval/README.md)** — primary snapshot,
  five-seed/IFEval/calibration summaries, reproduction commands, plus
  `result_curated.json`, `result_control.json`, `proxy_rescore.json`,
  `seed_summary.json`, `generation_variability.json`, and `audit-clean.json`.
- **🧪 [Factorial](docs/sft/factorial/README.md)** — post-hoc 2×2 design,
  splits, audit, results, figures, and per-arm records.
- **🧩 [Ensemble](docs/sft/ensemble/README.md)** — exploratory oracle
  complementarity and label-free candidate selection (legacy-endpoint `embed`).
- **🗂 [Data pipeline](docs/data/README.md)** — NL2Bash/InterCode-ALFA
  acquisition, decontamination, splits, token accounting, provenance, masks,
  and plots.
- **📦 Raw archives** — [`eval_for_simone.tgz`](eval_for_simone.tgz) (Linux proxy
  evaluation runs) and [`seeds_ifeval.tgz`](seeds_ifeval.tgz) (seed replication
  and IFEval outputs), referenced by the report.
- **📚 Course references** — assignment protocol, setup, tracks, deliverables,
  and baseline material remain in `docs/` and `baselines/`; frozen references
  were not modified.

## 🗺 Repository map

```text
assets/readme/            Pure-SVG README hero, study map, and five-seed figure
docs/sft/                 Track E report, ledger, eval, factorial, ensemble, figures
docs/data/                Data-pipeline documentation, provenance, masks, plots
eval_nl2bash/             Evaluation pipeline, tests, calibration/IFEval, proxy
data_pipeline/            Data processing and exact split/token accounting
scripts/                  SFT launcher, evaluation, factorial/ensemble helpers
tests/                    CPU correctness and regression checks
baselines/                Frozen assignment references (tokenizer, validation, 50B metadata)
runs/                     Local experiment outputs (git-ignored)
```

## 📦 Model artifacts

Large checkpoints are not committed to Git. The base 50B-token checkpoint can be
downloaded with:

```bash
python3 scripts/download_checkpoints.py --checkpoint 50b
```

The final Track E SFT checkpoints are intended for GitHub Release assets:

- **Curated SFT** — `runs/sft_curated_full/best_dev.pt` (= `last.pt`) ·
  `586,062,197` bytes<br>
  SHA256 `02f133e3a2136352a4fb71e4b20dbb85274bcc2136d49fc0b2606b9146a85328`
- **Control SFT** — `runs/sft_control_full/best_dev.pt` (= `last.pt`) ·
  `586,062,133` bytes<br>
  SHA256 `9d8325afbc28f6693472db46196e013e1e4a80c74d0240754465990b4483498b`

Both are generation/eval-ready (`miniple_sft_checkpoint_v1`). Full resume states
and all recorded hashes are listed in `docs/sft/report.md` Table XVII and in
each run's `run_config.json` / `dataset_manifest.json`. Load checkpoints with
the repository code; do not load untrusted `.pt` files.

## ⚡ Quickstart

Use a Python environment with the project requirements installed; for GPU
training/evaluation, activate the `sft-cuda` environment and export its `bin`
directory as `SFT_ENV_BIN`.

```bash
python3 scripts/check_starter.py
python3 scripts/verify_artifacts.py --checkpoints none
python -m unittest discover -s tests -q
```

Evaluation tests need the final NL2Bash splits and a pinned NL2Bash checkout:

```bash
PYTHONPATH="$PWD" \
MINIPLE_NL2BASH_DATA="$PWD/data/nl2bash/processed" \
NL2BASH_ROOT="$PWD/../nl2bash_ext" \
python -m unittest discover -s eval_nl2bash/tests -t . -q
```

Rebuild the data splits from pinned sources (CPU/network; environment with
`requirements-data.txt`):

```bash
python prepare_nl2bash_data.py download
python prepare_nl2bash_data.py build
python prepare_nl2bash_data.py analyze
```

Training/evaluation commands, environment variables, and per-analysis
reproduction steps are in `docs/sft/report.md` Section XI-B and the
[ledger](docs/sft/experiment-ledger.md). Key checks:

```bash
python -m eval_nl2bash.update_result_records --check
python -m unittest tests.test_sft -q
```

## 🧱 Scope and honest limitations

- **Public development benchmarks, not a private held-out test.** ALFA and
  NL2Bash test labels are public; decontamination is lexical (exact and
  character n-gram), semantic duplicates may remain, and base pretraining
  contamination is unknown. Audit-clean sensitivity analyses are reported.
- **Uneven replication.** The main arms have five seeds per arm; the
  factorial and ensemble analyses are single-seed and post-hoc. The ensemble
  uses legacy-endpoint `embed` scores only.
- **Prompt-format differences.** Base uses a 5-shot plain-text prompt; SFT uses
  the chat template; IFEval uses the SFT training prefix, so prefix and
  fine-tuning are confounded.
- **Narrow task scope.** Single-turn English NL→Bash only; results do not
  establish general instruction following, multi-turn behaviour, or Italian
  ability.
- **Adaptation costs retention.** Both SFT arms forget relative to base on the
  four retention benchmarks and frozen L2 CE; the report treats this as a
  first-class result, not a footnote.
- **All raw evidence is preserved.** Failed/superseded pilots, costs, and
  hashes live in the ledger and raw archives.

---

<p align="center"><sub>MiniPLE Challenge 2026 · Track E · Sapienza University of Rome — full protocol and audit trail in the <a href="docs/sft/report.md">report</a> and <a href="docs/sft/experiment-ledger.md">ledger</a>.</sub></p>
