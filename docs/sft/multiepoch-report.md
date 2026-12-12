# Multi-epoch SFT and ALFA/NL2Bash evaluation report

**Branch:** `feature/sft-multiepoch`  
**Base:** `main` at `4a8434b`  
**Code commits:** `51e934d`, `405e836`, `ade96c8`, `38f9643`  
**Date:** 2026-12-12

## Summary

This branch adds multi-epoch training, early stopping, W&B logging, per-epoch
LR cycles, peak decay, epoch-end evaluation, and the audit-driven accounting,
resume, early-stop, and split-integrity fixes.

The main empirical result is negative for a simple “train longer” story. The
2-epoch control is the best control on dev CE, but its ALFA advantage over the
old curated one-epoch model is not statistically significant. A model soup
improves dev CE and is tied with the old curated model on ALFA, but does not
beat it. The single best NL2Bash model is the 2-epoch control seed 1338.

The old curated one-epoch baseline was re-evaluated under the current pipeline.
Its recorded ALFA `embed` score of 26.94% was not reproduced: the same
checkpoint scored 29.39%. This is an evaluation-backend/record-stability issue,
not a training improvement. Official records that still use the legacy numbers
must be regenerated with a clearly labelled same-pipeline comparison.

## What changed in the trainer

- Multi-epoch training: `--epochs`, repeated-exposure accounting, crossing
  epoch boundaries, resume across epochs.
- Early stopping: `--early-stop-patience`, `--early-stop-min-delta`, best-dev
  checkpointing, stop-step metadata.
- W&B logging: optional, disabled by default; init failure falls back to local
  logging; `run_config.json` and checkpoints record the W&B run.
- LR schedules: `--lr-cycle total|epoch`, `--lr-cycle-peak-decay`,
  `--eval-at-epoch-end`.
- Audit fixes (`38f9643`): mid-epoch `repeated_examples`; resume preserves
  `best_step`/`bad_evals`/`early_stopped` and checks schedule/eval geometry;
  early-stop final-step and pre-warmup edge cases; split-name normalization and
  published SHA256 guard; non-finite dev CE rejection.
- Tests: `130` passed, `20` skipped; `scripts/check_starter.py` PASS.

## Experiments and results

### Dev CE: horizon

| Run | Dev CE |
|---|---:|
| Control 2ep seed 1338 | **0.9232751** |
| Control 2ep seed 1337 | 0.9368064 |
| Control 2ep seed 1339 | 0.93638 |
| Control 2ep seed 1340 | 0.94161 |
| Control 3ep seed 1337 | 0.9545955 |
| Control 5ep seed 1338 | 0.962401 |
| Control 5ep seed 1337 | 0.9723686 |
| Curated 1ep (old) | 1.02683 |
| Curated 2ep seed 1337 | 0.9979316 |

The 2-epoch horizon is clearly better than 3/5 epochs on dev. The 2ep run
reaches LR near zero at step 1550; the 3ep run is still at higher LR and
overfits.

> **Post-review control (12 Dec 2026).** The 3/5ep rows above stop before their
> nominal horizon, so they compare schedules rather than horizons. A complete
> 5ep control with `LR_CYCLE=total`, `EARLY_STOP_PATIENCE=0`, seed 1337 (3,875
> updates) reached its best dev **0.973672 at step 1550** (end of epoch 2) and
> then overfit to **1.349503 at step 3875**. The 2ep value 0.936806 remains
> better. The conclusion should therefore be read as "2 epochs is the best
> horizon under this linear total-horizon schedule", not as a causal effect of
> data exposure. See `docs/review/track_e_review_2026-12-12.md`, Section 5.

### Dev CE: LR and batch

- LR 1e-4 AdamW / 2e-4 Muon is best tested.
- LR 2e-4 / 4e-4: 0.9466611.
- LR 5e-5 / 1e-4: 0.9643738.
- 8×4 vs 16×2 at effective batch 32: 0.9365895 vs 0.9368064 (tie).
- Effective batch 64 (16×4) at fixed LR: 0.94932 (worse; underfit with 775
  updates). Effective batch is the real batch-size variable; micro-batch
  geometry only affects speed/memory.

### Soups

- Control 3-seed soup (0.15 seed1337 / 0.70 seed1338 / 0.15 seed1339):
  dev **0.9101559**.
- 4-seed soup: 0.9111100 (seed1340 weak).
- Curated soup (old curated 1ep 0.4 + curated 2ep 0.6): dev **0.9757058**.
- Soup improves dev CE but does not produce a statistically significant ALFA
  win.

### ALFA, 300 tasks

| Model | Exact | Template | Syntax | TF-IDF | Embed |
|---|---:|---:|---:|---:|---:|
| Old curated 1ep, re-eval | 18/300 = 6.0% | 30/300 = 10.0% | 293/300 = 97.67% | 57/300 = 19.0% | **87/296 = 29.39%** |
| Curated soup | 18/300 = 6.0% | 29/300 = 9.67% | 295/300 = 98.33% | 57/300 = 19.0% | 83/294 = 28.23% |
| Control 3-seed soup | **19/300 = 6.33%** | **31/300 = 10.33%** | **296/300 = 98.67%** | 48/300 = 16.0% | 75/293 = 25.60% |
| Control seed 1338 | 15/300 = 5.0% | 27/300 = 9.0% | 293/300 = 97.67% | 55/300 = 18.33% | 76/293 = 25.94% |

Old curated vs curated soup, paired on ALFA:
- exact/template/string p=1.0; syntax p=0.6875;
- TF-IDF p=1.0; embed p=0.6778.

There is no significant ALFA difference between the old curated one-epoch
checkpoint and the curated soup. The old checkpoint is simpler and has the
slightly higher embed point estimate.

### NL2Bash, 606 tasks

| Model | Exact | Template | Syntax | String |
|---|---:|---:|---:|---:|
| Control 2ep seed 1338 | **6.93%** | **15.18%** | **98.51%** | **8.75%** |
| Curated soup | 5.78% | 12.38% | 98.35% | 6.77% |
| Old curated 1ep | 5.12% | 11.55% | 98.35% | 5.94% |

No single model wins both benchmarks: old curated is best/tied on ALFA
icalfa; seed1338 is clearly best on NL2Bash.

## Training audit

The reported epoch-boundary pattern is real in the logs but is not a trainer
bug:

- Training events are 10-step window aggregates, not per-step losses. At step
  1550 the 3ep control window has 297 examples / 5,742 supervised tokens; at
  1560 it has 320 / 6,189. The 1550 window ends epoch 2 and includes the short
  final update; the 1560 window starts epoch 3.
- LR does not reset. At step 1550 the 2ep run is at ~6.7e-8 (end of decay); the
  3ep run is at ~3.4e-5 and continues training, which overfits.
- `run_optimizer_step` is token-weighted; `ShuffleLoader` reshuffles each
  epoch; `evaluate_dataset` restores `model.train()` in `finally`.
- `grad_norm` is PyTorch’s pre-clipping total norm; values >1 are expected
  with clipping active. No NaN/inf was found.
- Best 2ep seed1338 ends still improving on dev; the degradation appears after
  ~2 epochs in longer runs.

## Evaluation caveats

- ALFA is 300 tasks; n=300 gives wide CIs. Many differences are 1–4 tasks and
  are not significant.
- The old curated recorded embed 26.94% was not reproduced under the current
  pipeline (29.39%). The old record used a legacy icalfa/Ollama endpoint; the
  current run is legacy too, but judge/backend and generated predictions can
  differ. Official result JSON/README/ledger still mix legacy and proxy numbers
  and must be regenerated with a same-pipeline protocol.
- Soup weights and horizons were selected on dev; ALFA/NL2Bash are development
  benchmarks, not a private held-out test. Treat the soup as variance
  reduction, not a demonstrated generalization gain.
- NL2Bash has 606 tasks but 8 rows overlap ALFA test (2 prompts, 4 commands, 1
  exact pair); report the two benchmarks separately.

## Recommendation

1. For Track E with ALFA icalfa as the primary metric, keep the **old curated
   one-epoch checkpoint** as the simplest defensible choice. The curated soup
   is statistically tied; do not present it as an improvement.
2. If NL2Bash is weighted materially, the **control 2-epoch seed 1338**
   checkpoint is the best secondary-benchmark model, but it is worse on ALFA.
3. Do not adopt “train 2 epochs” or “soup” as a claimed ALFA win. The 2ep
   control is a strong dev-CE result and a good NL2Bash result, not a proven
   ALFA improvement.
4. Regenerate the official result records with the current same-pipeline
   numbers; keep legacy and proxy results in clearly labelled sections.
5. If further work is justified, prioritize a declared primary metric and a
   same-pipeline paired comparison; more seeds/soups are unlikely to resolve
   the ALFA-vs-NL2Bash tradeoff.

## Artifacts (not committed; `runs/` and `data/` are gitignored)

- `runs/sft_control_2ep_mb16_s1338/best_dev.pt` — best control dev 0.9232751
- `runs/sft_control_2ep_mb16_s1337/best_dev.pt` — 0.9368064
- `runs/sft_control_2ep_mb16_s1339/best_dev.pt` — 0.93638
- `runs/sft_control_2ep_mb16_s1340/best_dev.pt` — 0.94161
- `runs/soup_control_2ep_3seed_best.pt` — control soup 0.9101559
- `runs/sft_curated_2ep_mb16_s1337/best_dev.pt` — curated 2ep 0.9979316
- `runs/soup_curated_1ep_2ep_best.pt` — curated soup 0.9757058
- `runs/sft_curated_full/best_dev.pt` — old curated one-epoch baseline
- `runs/eval_final_oldcurated/`, `runs/eval_final_curatedsoup/`,
  `runs/eval_final_seed1338/`, `runs/eval_final_soup/`,
  `runs/eval_nl2bash_final/`

W&B project: `miniple-track-e`, entity `lucascutigliani2`. Key runs:
- control 2ep seed1337: `zjnt73b4`
- control 2ep seed1338: `9prdysis`
- control 2ep seed1339: `eh1xistu`
- control 2ep seed1340: `ci38igsj`
- curated 2ep: `3w0k49in`

## Reproduction commands

```bash
# 2ep control, seed 1338 (best control dev)
PYTHON=~/.venvs/sft-cuda/bin/python GPU_ID=0 \
OUT_DIR=runs/sft_control_2ep_mb16_s1338 \
DATA_DIR=data/nl2bash/processed TRAIN_SPLIT=train_control_matched EVAL_SPLIT=dev \
MICRO_BATCH=16 GRAD_ACCUM=2 LR=1e-4 MUON_LR=2e-4 WARMUP_STEPS=50 \
MAX_STEPS=0 EPOCHS=2 LR_CYCLE=total EARLY_STOP_PATIENCE=0 \
EVAL_INTERVAL=100 EVAL_AT_EPOCH_END=1 SAVE_INTERVAL=100 LOG_INTERVAL=10 \
EVAL_BATCH_SIZE=8 SEED=1338 DTYPE=bf16 MAX_SEQ_LEN=2048 GRAD_CLIP=1.0 \
WANDB_PROJECT=miniple-track-e WANDB_MODE=online \
WANDB_RUN_NAME=control-2ep-mb16-s1338 \
bash scripts/train_sft.sh

# ALFA/NL2Bash evaluation
python -m eval_nl2bash.generate_predictions --checkpoint <ckpt> \
  --model-kind sft --test alfa --out <out>/predictions.jsonl \
  --max-new-tokens 128 --batch-size 16
python -m eval_nl2bash.classic_metrics --predictions <out>/predictions.jsonl \
  --nl2bash-root ../nl2bash_ext --out-dir <out>/classic
python -m eval_nl2bash.icalfa_scorer --predictions <out>/predictions.jsonl \
  --mode tfidf --out-dir <out>/icalfa_tfidf --task-timeout 120 --max-attempts 2
python -m eval_nl2bash.icalfa_scorer --predictions <out>/predictions.jsonl \
  --mode embed --out-dir <out>/icalfa_embed --task-timeout 120 --max-attempts 2
```
