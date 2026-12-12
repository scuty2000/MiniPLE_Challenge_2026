#!/usr/bin/env bash
# Retention + frozen L2 CE for the new 2-epoch / soup models, same protocol as
# eval_nl2bash/run_all.sh (scripts/evaluate.py default batch 16; L2 batch 20).
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD"
export HF_HOME=/tmp/opencode/hf-cache
export HF_DATASETS_CACHE=/tmp/opencode/hf-cache/datasets
export MINIPLE_NL2BASH_DATA="$PWD/data/nl2bash/processed"
PY="$HOME/.venvs/sft-cuda/bin/python"

run_one() {
  name="$1"; ckpt="$2"; out="$3"
  mkdir -p "$out"
  echo "[$(date -u +%FT%TZ)] $name retention"
  "$PY" scripts/evaluate.py --checkpoint "$ckpt" --data-dir baselines/validation \
    --out "$out/benchmarks.json" || echo "$name retention failed"
  echo "[$(date -u +%FT%TZ)] $name frozen L2 CE"
  "$PY" scripts/evaluate_loss.py --checkpoint "$ckpt" --data-dir baselines/validation \
    --batch-size 20 --out "$out/l2_ce.json" || echo "$name l2 failed"
}

run_one seed1338 runs/sft_control_2ep_mb16_s1338/best_dev.pt runs/eval_cross_retention/seed1338
run_one soup runs/soup_cross_curated1_control2ep_s1338.pt runs/eval_cross_retention/soup
echo "[$(date -u +%FT%TZ)] done"
