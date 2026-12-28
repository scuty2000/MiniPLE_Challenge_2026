# Track E — NL→Bash instruction tuning of MiniPLE

Final submission for the MiniPLE challenge, Track E (instruction tuning).
Team: Luca Scutigliani, Simone Mazzi, Alessio Marini.

## What we tested

Can full supervised fine-tuning (SFT) turn the supplied 50B-token MiniPLE
checkpoint (`146,496,016` parameters) into a useful natural-language-to-Bash
assistant, and does a curated data recipe beat a token-matched random sample of
the same clean pool? Both SFT arms start from
`baselines/50b/final_l3_mix.pt` and use the frozen tokenizer/chat template,
assistant-only shifted loss, seed 1337, one epoch, and a fresh MuonAdamW
optimizer.

- **Curated** (`27,899` examples, `489,884` assistant tokens, `872` unique
  updates plus a documented 20-update restart replay) reaches **27.00% ALFA
  `icalfa` `embed`** on the primary truncating-proxy re-score (`81/300`),
  18.67% TF-IDF, and 6.33% ALFA exact match.
- **Control** (`24,777` examples, `489,875` assistant tokens, `775` updates)
  reaches **26.42% proxy `embed`** (`79/299`; only task 185, an `icalfa` bug,
  errors), 17.00% TF-IDF, and 5.33% exact match.
- **Base 50B** reaches 2.00% proxy `embed` (`6/300`), 0.33% TF-IDF, and 0% exact
  match.

The primary paired comparison is a tie: curated solves 80 and control 79 of the
299 shared ALFA tasks (`p = 1.0`, exact McNemar; legacy endpoint: 78 vs 78 on
292, `p = 1.0`). Control has lower held-out assistant CE on dev, ALFA, NL2Bash,
and audit-clean subsets, and retains slightly better. The only unadjusted
`p < 0.05` is NL2Bash template match, where control is better (`86/606` vs
`68/606`, `p = 0.0153`), and it does not survive Bonferroni correction over the
eight paired tests. The result is **negative/inconclusive for this curation
bundle at this budget**, not a claim that curation is generally harmful.

## Key follow-up evidence

- **Five-seed replication (pre-registered, seeds 1337–1341):** curated − control
  on proxy `embed` is `+1.25 pp`, 95% CI `[−1.82, +4.32]`; TF-IDF `+0.32 pp`
  `[−2.86, +3.51]`. Control keeps reliably lower dev, ALFA, and L2 CE. Seed 1337
  was one of the strongest seeds for both arms.
- **IFEval (541 prompts, 834 instructions):** prompt-level strict accuracy is
  13.0% curated, 13.3% control, and 13.5% base, all below the 25.0% echo floor;
  neither SFT arm beats base. SFT checkpoints receive the training prompt prefix
  `Write a bash command for: `, so prefix and fine-tuning are confounded.
- **Blind human calibration (100 stratified curated/control predictions):**
  both judges agree only moderately with humans (Cohen's κ 0.54 for `embed`,
  0.55 for TF-IDF). Human-estimated accuracy is 19.1% curated vs 28.3% control;
  this difference is post hoc and its interval reaches zero.
- **Post-hoc 2x2 factorial (utility cap × quality filters):** on proxy `embed`,
  control 26.42%, cap-only 24.00%, quality-only 24.00%, curated 27.00%; the
  primary interaction is `+5.35 pp [−2.34, +13.04]` on 299 common tasks (legacy
  endpoint `+6.92 pp [−1.04, +14.88]` on 289). TF-IDF interaction is `+9.69 pp
  [+3.11, +16.61]`. On NL2Bash, quality-only is strongest (`89/606` template vs
  curated `68/606`) and cap-only is worse than control. This is a one-seed,
  post-hoc mechanism result and trade-off, not a globally best arm.
- **Exploratory cross-model candidate selection:** the oracle union is
  `108/292 = 36.99%` (legacy-endpoint embed) versus `78/292`, but label-free
  confidence selectors do not recover the gap and the `shorter` prior is
  non-significant. These ensemble scores were not re-scored through the proxy;
  no deployable ensemble win is claimed.
- **Retention cost:** both SFT arms forget relative to base on the four
  retention benchmarks and frozen L2 CE (base 2.7996, control 3.6199, curated
  3.7344).

## Where the evidence lives

- `docs/sft/report.md` — full Track E report: method, data, protocol, results,
  ablations, limitations, reproducibility, references.
- `docs/sft/README.md` — short guide to the SFT evidence and result summary.
- `docs/sft/experiment-ledger.md` — ledger of runs, configs, commands, hashes,
  token accounting, costs, failed/superseded pilots, and decisions.
- `docs/sft/eval/` — primary evaluation records
  (`result_curated.json`, `result_control.json`), `proxy_rescore.json`,
  `seed_summary.json`, `generation_variability.json`, `audit-clean.json`, and
  [`README.md`](docs/sft/eval/README.md).
- `docs/sft/factorial/` — post-hoc 2x2 design, splits, audit, figures, summary,
  and per-arm result records.
- `docs/sft/ensemble/` — exploratory candidate-selection records (legacy-endpoint
  embed only).
- `docs/sft/figures/` — main-arm training curves and seed/IFEval figures.
- `docs/data/` — NL2Bash/InterCode-ALFA data pipeline documentation, provenance,
  generated split summary, masks, and plots.
- `eval_nl2bash/` — evaluation pipeline, tests, calibration/IFEval analyses,
  proxy re-score utilities, and result-record updater.
- `eval_for_simone.tgz` and `seeds_ifeval.tgz` — archived raw evaluation/seed
  outputs referenced by the report.
- Assignment reference material remains in `docs/` (`PROTOCOL.md`, `SETUP.md`,
  `TRACKS.md`, `DELIVERABLES.md`, `BASELINE.md`, etc.) and `baselines/`; those
  frozen references were not modified.

## Model artifacts and checkpoints

Large checkpoints are not committed to Git. The base 50B checkpoint can be
downloaded with `python3 scripts/download_checkpoints.py --checkpoint 50b`.
The final Track E SFT checkpoints are suitable for release-asset storage:

- `runs/sft_curated_full/best_dev.pt` (= `last.pt`), `586,062,197` bytes,
  SHA256 `02f133e3a2136352a4fb71e4b20dbb85274bcc2136d49fc0b2606b9146a85328`
- `runs/sft_control_full/best_dev.pt` (= `last.pt`), `586,062,133` bytes,
  SHA256 `9d8325afbc28f6693472db46196e013e1e4a80c74d0240754465990b4483498b`

Both are generation/eval-ready (`miniple_sft_checkpoint_v1`). Full resume states
and all recorded SHA256 hashes are listed in `docs/sft/report.md` Table XVII and
in each run's `run_config.json`/`dataset_manifest.json`. Load a checkpoint with
the evaluation/training code in this repository; do not load untrusted `.pt`
files.

## Reproducing the checks

Use a Python environment with the project requirements installed; for GPU
training/evaluation, activate the `sft-cuda` environment and export its `bin`
directory as `SFT_ENV_BIN`.

```bash
python3 scripts/check_starter.py
python3 scripts/verify_artifacts.py --checkpoints none
python -m unittest discover -s tests -q          # tracked repository tests
python -m unittest discover -s eval_nl2bash/tests -t . -q
```

The evaluation tests need the final NL2Bash splits and a pinned NL2Bash
checkout:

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

Training and evaluation commands, environment variables, hashes, and the
proxy/seed/IFEval/calibration analyses are documented in
`docs/sft/report.md` Section XI-B and `docs/sft/experiment-ledger.md`. The main
quantitative checks are:

```bash
python -m eval_nl2bash.update_result_records --check
python -m unittest tests.test_sft -q
```

## Scope and limitations

The main arms were run on public NL→Bash development benchmarks (ALFA and
NL2Bash) with public test labels; decontamination is lexical (exact and
character n-gram), semantic duplicates may remain, and base pretraining
contamination is unknown. The main comparison has five seeds per arm; the
factorial and ensemble analyses are single-seed and post-hoc. The ensemble
uses legacy-endpoint embed scores. The base model uses a 5-shot plain-text
prompt while SFT uses the chat template, and IFEval uses the training prefix.
The task is single-turn English NL→Bash; the results do not establish general
instruction following, multi-turn behavior, or Italian ability. All raw
evidence, failed/superseded pilots, and costs are preserved in the ledger and
archives.
