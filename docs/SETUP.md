# Setup and first experiment

After cloning, run the commands below from the repository root, the directory containing `train.py` and `scripts/`. Use your allocated GPU number; examples use GPU 0. Training and generation require the course Linux/NVIDIA environment. CPU checks can run on a laptop, but CPU timing is not a 3090 result.

## 1. Get the source and inspect it before allocating GPU time

See [distribution and downloads](DISTRIBUTION.md) for the public GitHub repository, release, and download instructions. The repository includes the frozen validation file and tokenizer; it does not include the pretrained checkpoint files or training corpus.

```bash
git clone --branch v1.1.0 https://github.com/spindro/miniple-challenge.git
cd miniple-challenge
python3 scripts/check_starter.py
python3 scripts/verify_artifacts.py --checkpoints none
```

This standard-library check validates syntax and 3B defaults and exercises the launcher with inert stand-ins. It neither downloads data nor starts training. Read `AGENTS.md`, [the track briefs](TRACKS.md), and [the protocol](PROTOCOL.md).

**No pretrained checkpoint is needed for the default scratch run.** Each optional reference checkpoint is about 1.4 GB; obtain only the one needed for reference evaluation or adaptation. Allow roughly 6 GB for the prepared default training corpus, additional space for dataset/download caches and the environment, and several roughly 1.4 GB output checkpoints per experiment. The frozen validation/tokenizer reference is included in the source checkout. **Training data is not included:** students download and tokenize it with the supplied preparation code.

## 2. Install on Linux x86_64 with Python 3.12

```bash
bash scripts/install.sh
source .venv/bin/activate
python -m pip freeze > environment.txt
nvidia-smi
```

The installer uses PyTorch 2.8.0/CUDA 12.8, FlashAttention 2.8.3.post1, and Liger 0.8.4. A working NVIDIA driver is required. The FlashAttention wheel is specific to the documented Python/PyTorch platform. If it is unavailable, use a compatible CUDA 12.8 toolkit and compiler to build the same version:

```bash
python -m pip install packaging ninja psutil einops
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
FLASH_ATTENTION_FORCE_BUILD=TRUE MAX_JOBS=4 NVCC_THREADS=2 \
  python -m pip install --no-build-isolation --no-binary=flash-attn flash-attn==2.8.3.post1
```

For CPU-only development, use a compatible PyTorch installation and `python -m pip install -r requirements.txt`. CPU fallback supports small correctness checks; the production launcher still requires CUDA. Existing custom MiniPLE weights are not directly loadable by Transformers or TRL without an adapter/conversion.

The installer includes **`datasets==5.0.1`**, the verified version pinned in `requirements.txt`. Preparation checks this dependency before any dataset download to keep the validation stream reproducible. Use the same environment for installation, preparation, and the launcher.

## 3. Select and verify reference assets

For scratch training, verify the bundled validation/tokenizer without downloading model weights:

```bash
python3 scripts/verify_artifacts.py --checkpoints none
python -m unittest discover -s tests -v
```

The artifact verifier **always** checks the frozen validation/tokenizer reference. It checks only the checkpoint selection requested with `--checkpoints none|3b|50b|all`; the default is `none`. Missing unselected checkpoints are expected. These checks do not require training data or use a GPU. The unit tests exercise frozen loss evaluation on a tiny CPU model, including batch-size invariance and rejection of modified data. They do not run the full pretrained model.

For 3B reference evaluation:

```bash
python3 scripts/download_checkpoints.py --checkpoint 3b
python3 scripts/verify_artifacts.py --checkpoints 3b
```

For E/F adaptation from the 50B-token model:

```bash
python3 scripts/download_checkpoints.py --checkpoint 50b
python3 scripts/verify_artifacts.py --checkpoints 50b
```

Use `--checkpoint all` and `--checkpoints all` only when both references are needed. Downloads use `distribution.json` and write to `baselines/3b/final_l3_mix.pt` or `baselines/50b/final_l3_mix.pt`. Both are **full training checkpoints**, preserving their original optimizer/RNG state and hashes. They have not been converted into weights-only exports. See [distribution](DISTRIBUTION.md) for repository/tag overrides and private-release access.

## 4. Reconstruct training data

Run preparation separately so you can inspect the result before allocating a long training job:

```bash
python -u prepare_data.py --out-dir data/ultrafineweb_3b
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)
```

Preparation uses CPU, disk, and network access; it does not train or require a GPU. It streams the pinned L2/L3 source revisions, tokenizes documents, writes document-disjoint packed files and metadata, and checks that regenerated validation exactly matches the frozen reference. The second command verifies the prepared files on CPU before you start training. Preserve the resulting files and metadata for both control and candidate.

The bundled tokenizer and validation files are the defaults for both standalone preparation and the training launcher. Missing or modified references fail before dataset downloads. Preparation prints package versions and shuffle settings and shows progress for each output file. It reads only the configured text column with buffered Parquet I/O. Initial streaming needs to fetch large source chunks and fill the 20,000-document shuffle buffer before token progress appears; this can take minutes and transfer much more than the 10 MB validation output.

For an optional data-access check before full preparation, reconstruct only the validation stream:

```bash
python -u prepare_data.py --out-dir data/validation_check --check-validation-only
```

This reconstructs all 5,000,001 validation tokens and checks the full SHA256. It uses CPU/network and can take minutes, but never loads L3 data or starts training. It creates no training metadata; use a separate directory for full preparation.

The default `scripts/train.sh` also performs full preparation automatically if the selected `DATA_DIR` has no metadata. It requires the bundled references and validates prepared data on CPU before querying or waiting for a GPU. Unlike the separate preparation command, it proceeds to training afterward. It uses `.venv/bin/python` unless `PYTHON` is set; activate that environment for standalone commands too.

For A/B, you may use the supplied assignment baseline as the unchanged control without retraining it after all four full training-stream SHA256s match its canonical data manifest. Keep the frozen tokenizer/validation, source order, mixture, token accounting and seed 1337 fixed, and disclose software and numerical differences. Otherwise run an unchanged control on your corpus. For C, use the supplied timing only when the documented hardware, software, cache state, timer boundaries and comparison endpoint match; otherwise run a matched reference. The supplied complete-run endpoint is not a verified earliest saved time-to-target. For D, the supplied default-data run may be the control arm when other conditions match; otherwise run a control that isolates the intentional data change. The hash list covers four training streams plus the frozen validation/tokenizer. Prepared metadata is retained as provenance and may contain machine-specific paths. The CPU validator alone checks lengths and frozen references; the separate SHA256 command establishes training-byte parity.

## 5. Train your candidate or reproduce the reference

The published A/B reference need not be retrained after parity checks. Make and record your experimental change before launching your candidate, and use a fresh output directory. Running unchanged source is an optional reference reproduction when needed. Check configuration and CUDA availability with `bash scripts/debug.sh` before an allocated training job.

```bash
GPU_ID=0 OUT_DIR=runs/my_candidate_3b bash scripts/train.sh
```

Defaults: random initialization, seed 1337, 20 sequences per microbatch, four accumulation steps, context 2048, Muon plus AdamW, BF16, FlashAttention, Liger, compiled execution, and the 3B schedule. See BASELINE.md for the measured assignment-run timing; other machines and compiler-cache states can differ. Use the course scheduler or a persistent session for long jobs.

The launcher refuses to overwrite an existing run and waits if the selected GPU has a compute process. It does not reserve the GPU against another simultaneous launcher; follow the allocation system. An output-directory lock only protects that one directory.

Inspect and plot a run:

```bash
tail -n 20 runs/my_candidate_3b/train.log
python loss_plots.py runs/my_candidate_3b
# Optional, ongoing refresh in another terminal:
python loss_plots.py --watch runs/my_candidate_3b
```

Outputs include `metrics.jsonl`, `status`, `train.log`, `latest.pt`, milestone checkpoints, and `final_l3_mix.pt`. The plotter writes `losses.png` and `losses.svg`. Start/validation/completion events and token counters are in the JSONL log.

To change optimizer, architecture, batch geometry, or validation behavior, edit the corresponding student copy and record the diff. `scripts/train.sh` accepts only `--resume` as a positional option; arbitrary `train.py` flags are not forwarded as a general experiment interface. Read its actual command before modifying it. `STAGE1_TOKENS`, `DECAY_TOKENS`, `MIX_START_TOKENS`, and `WARMUP_TOKENS` are explicit environment overrides, but prepared metadata and complete mixture cycles must match.

## 6. Resume your own interrupted run

```bash
GPU_ID=0 OUT_DIR=runs/my_candidate_3b bash scripts/train.sh \
  --resume runs/my_candidate_3b/latest.pt
```

Keep the original data, model, schedule, optimizer settings, output directory, and batch geometry. For Track E SFT, also keep the resolved attention/loss backend and gradient-checkpointing flag; resume rejects a mismatch instead of silently changing kernels. The loader/RNG/optimizer state is restored. The checkpoint can lag behind the log: preserve the original log, reconcile records after the saved step, and account for replayed compute before making plots or timing claims. The starter does not automatically repair duplicate log segments after a crash.

Do not use `--resume` on a completed reference checkpoint to start SFT, change data, or extend a zero-LR schedule. E/F load model weights into a deliberate new stage with a fresh optimizer and schedule. Preserve data fingerprints when resuming your own interrupted run.

## 7. Evaluate a checkpoint

Download and verify the selected reference as described in section 3, or use your own saved checkpoint. Frozen validation loss (batch 20 matches the original monitoring geometry; use a smaller batch if required and record it):

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_loss.py \
  --checkpoint baselines/3b/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 20 \
  --out runs/reference_3b_validation.json
```

Use `baselines/50b/final_l3_mix.pt` for the other reference, or your own checkpoint. The evaluator defaults to `baselines/validation`, so it works before training data is prepared. It reads the model configuration and weights, validates frozen inputs, and reports the checkpoint hash and loss. For changed architectures, implement a compatible next-token evaluation path and verify it against this reference protocol. Its reported `training_tokens = completed_steps × tokens_per_step` assumes the original constant-batch format; use your explicit exposure counter for variable-batch or resumed/replayed experiments.

Full benchmark suite:

```bash
python -m pip install -r requirements-eval.txt
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py \
  --checkpoint runs/my_candidate_3b/final_l3_mix.pt \
  --data-dir baselines/validation --batch-size 8 \
  --out runs/my_candidate_3b/evaluation.json
```

`--limit 2` is useful for a functional pilot only. Omit it for reported scores. This evaluator scores multiple-choice likelihoods; it does not implement IFEval, chat evaluation, or arbitrary Italian tasks. Extend it or add a separate evaluator for those tracks without changing the reference scoring.

## 8. Generate a base-model continuation

This example requires the optional 50B-token checkpoint; download and verify it using section 3 first.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 \
  python scripts/generate.py \
  --checkpoint baselines/50b/final_l3_mix.pt \
  --data-dir baselines/validation \
  --prompt "The most important discovery was" --max-new-tokens 128 \
  --temperature 1.0 --top-p 0.95 --top-k 20
```

The supplied models are base language models, not chat assistants. The generator uses a CUDA KV-cache runtime specific to the existing architecture; architecture changes may require matching inference changes. Prompt plus generation must fit the 2048-token context. Use fixed prompts, sampling settings, and seeds for comparisons.

Only load instructor-provided or self-produced `.pt` files: these full training checkpoints contain Python optimizer/RNG state and are loaded with pickle support.

## 9. SFT (Track E)

Track E starts a deliberate new SFT stage from the **model weights** of `baselines/50b/final_l3_mix.pt`. The pretraining optimizer, schedule, and loader state are not resumed. `train_sft.py` uses `ChatTemplate.encode`, trains only assistant content plus `<|assistant_end|>`, right-pads without packing, and refuses the exact `test`, `test_alfa`, and `test_nl2bash` split names. A base checkpoint whose SHA256 is not the known 50B reference is rejected unless `--allow-unverified-base`/`ALLOW_UNVERIFIED_BASE=1` is passed; its declared token budget and completion step are still recorded. SFT checkpoints cannot be used as a base.

```bash
# One shuffled epoch with the default geometry (about 872 updates on train_curated).
GPU_ID=0 OUT_DIR=runs/sft_curated bash scripts/train_sft.sh

# Resume the same interrupted job from its full state.
GPU_ID=0 OUT_DIR=runs/sft_curated bash scripts/train_sft.sh \
  --resume runs/sft_curated/last_state.pt
```

The launcher exposes `MICRO_BATCH`, `GRAD_ACCUM`, `LR`, `MUON_LR`, `WARMUP_STEPS`, `MAX_STEPS`, `EVAL_INTERVAL`, `SAVE_INTERVAL`, `MAX_SEQ_LEN`, `DTYPE`, `DEVICE`, `ATTN`, `LOSS_BACKEND`, `GRAD_CHECKPOINTING`, `ALLOW_UNVERIFIED_BASE`, and related documented settings as environment variables. Full fine-tuning keeps FP32 masters, uses BF16 autocast on CUDA, builds a fresh `MuonAdamW`, and applies linear warmup/decay. `--dtype fp16` is rejected for now; `auto` selects BF16 on CUDA GPUs that support it and FP32 otherwise. `--weight-decay` applies only to the Muon hidden-matrix group; embeddings, norms, PLE tables, sinks, and other auxiliary parameters use `wd=0`. `GRAD_CHECKPOINTING=1` trades compute for activation memory. The launcher does not reserve or wait for a GPU; confirm that the selected allocation is yours before starting.

Data contract: every row is encoded as `<|bos|><|user_start|>...<|user_end|><|assistant_start|>{bash}<|assistant_end|>`, then shifted once (`input_ids[:-1]` against `labels[1:]`). Prompt and padding labels are `-1`; command tokens and `assistant_end` are supervised. The trainer logs non-padding input tokens and unmasked assistant targets separately. `runs/<name>/dataset_manifest.json` records the split/tokenizer hashes and token counts. Its split-manifest fingerprint removes preparation-time absolute paths, so the same corpus can resume from a different host directory.

One run consumes at most one shuffled epoch. The final optimizer update may contain fewer than `GRAD_ACCUM` microbatches and a shorter last microbatch; it never wraps into the next epoch and never repeats an example. `schedule` records `epochs_completed`, `train_examples`, and `repeated_examples` (expected 0).

Checkpoints:

- `best_dev.pt` and `last.pt` are generation/eval-ready (`model`, `model_config`, `step`, `schedule`) and load with `scripts/evaluate.py` and `scripts/evaluate_loss.py`.
- `last_state.pt` is the separate full-state resume file (optimizer, scaler, loader position, counters, RNG). `--resume` verifies the base checkpoint hash, architecture, data manifest, tokenizer, resolved attention/loss/gradient-checkpointing backends, and training schedule before restoring it. An existing `dataset_manifest.json` is preserved as `.prev` and replaced only after those checks pass.
- `step` is the count of completed SFT updates, including `0` before the first update. SFT-aware readers detect `format == "miniple_sft_checkpoint_v1"` and do not add one; pretraining checkpoints keep their historical `step + 1` convention. `schedule` records `base_checkpoint_sha256`, `base_step`, `base_declared_total_tokens`, the inherited pretraining budget **49,999,872,000** for the known 50B base separately from `sft_train_tokens`/`sft_assistant_tokens`, `dataset_manifest_sha256`, `val_loss`, resolved `backends`, and a `provenance` block (git commit/dirty, source hashes, chat-template provenance, environment/GPU/threads). Because SFT batches are variable-length, `tokens_per_step` is a mean; use the explicit SFT counters for accounting.

Use `dev`/the frozen eval-val split for decisions only:

```bash
python -m eval_nl2bash.val_loss \
  --checkpoint runs/sft_curated/best_dev.pt --split val --out runs/sft_curated/val.json
python scripts/evaluate_loss.py \
  --checkpoint runs/sft_curated/best_dev.pt --data-dir baselines/validation \
  --batch-size 20 --out runs/sft_curated/retention_loss.json
```

`scripts/evaluate_loss.py` reports SFT `step` as completed updates (no `+1`) and uses `schedule.sft_train_tokens` for `training_tokens`; for pretraining checkpoints it keeps `completed_steps × tokens_per_step`. `sft_train_tokens` and `sft_assistant_tokens` in the checkpoint schedule are the authoritative SFT counters. Keep the 300-row test splits untouched until the final report; NL→Bash generation scoring lives in `eval_nl2bash/`.
