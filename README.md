<div align="center">

# ⚡ MiniPLE · Track E

### NL→Bash instruction tuning of a 146.5M-parameter model

**Luca Scutigliani · Simone Mazzi · Alessio Marini**

[📄 Full report](docs/sft/report.md) · [📓 Experiment ledger](docs/sft/experiment-ledger.md) · [📊 Evaluation](docs/sft/eval/README.md) · [🧪 Factorial](docs/sft/factorial/README.md) · [🧩 Ensemble](docs/sft/ensemble/README.md)

</div>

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

- Both arms start from `baselines/50b/final_l3_mix.pt` (`957249a4…a7898`) and
  use the frozen tokenizer/chat template, assistant-only shifted loss, seed
  1337, one epoch, and a fresh MuonAdamW optimizer.
- **Curated** — `27,899` examples, `489,884` assistant tokens, `872` unique
  updates (plus a documented 20-update restart replay).
- **Control** — `24,777` examples, `489,875` assistant tokens, `775` updates.

## 🚀 Results at a glance

- **Curated SFT** — **27.00%** ALFA `embed` (proxy, `81/300`), **18.67%** TF-IDF,
  **6.33%** exact match.
- **Control SFT** — **26.42%** ALFA `embed` (proxy, `79/299`; only task 185, an
  `icalfa` bug, errors), **17.00%** TF-IDF, **5.33%** exact match.
- **Base 50B** — **2.00%** ALFA `embed` (proxy, `6/300`), **0.33%** TF-IDF,
  **0%** exact match.
- **Primary paired test** — tie: curated 80 vs control 79 on 299 shared tasks
  (`p = 1.0`); legacy endpoint 78 vs 78 on 292 (`p = 1.0`).
- **Likelihood and retention** — control has lower held-out assistant CE on
  dev, ALFA, NL2Bash, and audit-clean subsets; both arms forget relative to base
  (frozen L2 CE: base `2.7996`, control `3.6199`, curated `3.7344`).
- **Five-seed replication** (seeds 1337–1341) — `embed` difference `+1.25 pp`,
  95% CI `[−1.82, +4.32]`; TF-IDF `+0.32 pp`, `[−2.86, +3.51]`. Control keeps
  lower dev, ALFA, and L2 CE across seeds.
- **IFEval** (541 prompts, 834 instructions) — prompt-level strict accuracy:
  curated 13.0%, control 13.3%, base 13.5%, all below the 25.0% echo floor;
  the SFT training prefix `Write a bash command for: ` is confounded with
  fine-tuning in this measurement.
- **Human calibration** (100 stratified curated/control predictions) — Cohen's
  κ 0.54 for `embed`, 0.55 for TF-IDF; human-estimated accuracy 19.1% curated
  vs 28.3% control (post hoc, interval includes zero).
- **Post-hoc 2×2 factorial** — on proxy `embed`: control 26.42%, cap-only 24.00%,
  quality-only 24.00%, curated 27.00%; primary interaction `+5.35 pp`
  `[−2.34, +13.04]` on 299 common tasks (legacy endpoint `+6.92 pp` on 289).
  TF-IDF interaction `+9.69 pp` `[+3.11, +16.61]`. On NL2Bash, quality-only is
  strongest (template `89/606` vs curated `68/606`); cap-only is worse than
  control. One seed, post hoc: a mechanism and a trade-off, not a globally best
  arm.
- **Exploratory candidate selection** — legacy-endpoint oracle union `108/292 =
  36.99%` versus `78/292`, but label-free selectors do not recover the gap.
  Not re-scored through the proxy; no deployable ensemble win claimed.

## 📈 Key figures

<p align="center">
  <img src="docs/sft/figures/main_arms_curves.png" width="49%" alt="Development CE curves for the curated and control SFT arms">
  <img src="docs/sft/figures/seeds_alfa_embed.png" width="49%" alt="ALFA embed accuracy across five seeds per arm">
</p>

<p align="center"><em>Left: development assistant CE for the main SFT arms. Right: five-seed ALFA proxy <code>embed</code> accuracy.</em></p>

## 🧭 Where the evidence lives

- **📄 [Full report](docs/sft/report.md)** — IEEE-style report: method, data,
  protocol, results, ablations, limitations, reproducibility, references.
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
- **📦 Raw archives** — `eval_for_simone.tgz` (Linux proxy evaluation runs) and
  `seeds_ifeval.tgz` (seed replication and IFEval outputs), referenced by the
  report.
- **📚 Course references** — assignment protocol, setup, tracks, deliverables,
  and baseline material remain in `docs/` and `baselines/`; frozen references
  were not modified.

## 🗺 Repository map

```text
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
downloaded with `python3 scripts/download_checkpoints.py --checkpoint 50b`.
The final Track E SFT checkpoints are intended for release-asset storage:

- `runs/sft_curated_full/best_dev.pt` (= `last.pt`) · `586,062,197` bytes
  - SHA256 `02f133e3a2136352a4fb71e4b20dbb85274bcc2136d49fc0b2606b9146a85328`
- `runs/sft_control_full/best_dev.pt` (= `last.pt`) · `586,062,133` bytes
  - SHA256 `9d8325afbc28f6693472db46196e013e1e4a80c74d0240754465990b4483498b`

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

- Public NL→Bash development benchmarks (ALFA and NL2Bash) with public test
  labels; decontamination is lexical (exact and character n-gram), semantic
  duplicates may remain, and base pretraining contamination is unknown.
- Main arms have five seeds each; factorial and ensemble are single-seed and
  post-hoc. Ensemble uses legacy-endpoint `embed` scores only.
- Base uses a 5-shot plain-text prompt; SFT uses the chat template; IFEval uses
  the SFT training prefix, so prefix and fine-tuning are confounded.
- Single-turn English NL→Bash: results do not establish general instruction
  following, multi-turn behaviour, or Italian ability.
- All raw evidence, failed/superseded pilots, and costs are preserved in the
  ledger and archives.
