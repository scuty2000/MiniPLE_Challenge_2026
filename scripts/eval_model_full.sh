#!/usr/bin/env bash
# Full ALFA + NL2Bash evaluation for a fresh checkpoint, legacy endpoint,
# matching the 2026-12-12 final re-evaluations.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD"
export HF_HOME=/home/scutigliani/.cache/huggingface-open
export HF_DATASETS_CACHE=/home/scutigliani/.cache/huggingface-open/datasets
PY="$HOME/.venvs/sft-cuda/bin/python"
NAME="${1:?name}"
CKPT="${2:?checkpoint}"
OUT="runs/eval_${NAME}"
mkdir -p "$OUT/eval_alfa" "$OUT/nl2bash"

echo "[$(date -u +%FT%TZ)] $NAME ALFA generation"
"$PY" -m eval_nl2bash.generate_predictions \
  --checkpoint "$CKPT" --model-kind sft --test alfa \
  --data-dir data/nl2bash/processed \
  --out "$OUT/eval_alfa/predictions.jsonl" \
  --max-new-tokens 128 --batch-size 16 || exit 1

echo "[$(date -u +%FT%TZ)] $NAME ALFA classic"
"$PY" -m eval_nl2bash.classic_metrics \
  --predictions "$OUT/eval_alfa/predictions.jsonl" \
  --nl2bash-root ../nl2bash_ext \
  --out-dir "$OUT/eval_alfa/classic" || echo "classic exit $?"

echo "[$(date -u +%FT%TZ)] $NAME ALFA tfidf"
"$PY" -m eval_nl2bash.icalfa_scorer \
  --predictions "$OUT/eval_alfa/predictions.jsonl" \
  --mode tfidf --out-dir "$OUT/eval_alfa/icalfa_tfidf" \
  --task-timeout 120 --max-attempts 2 || echo "tfidf exit $?"

echo "[$(date -u +%FT%TZ)] $NAME ALFA embed"
"$PY" -m eval_nl2bash.icalfa_scorer \
  --predictions "$OUT/eval_alfa/predictions.jsonl" \
  --mode embed --out-dir "$OUT/eval_alfa/icalfa_embed" \
  --task-timeout 120 --max-attempts 2 || echo "embed exit $?"

echo "[$(date -u +%FT%TZ)] $NAME NL2Bash generation"
"$PY" -m eval_nl2bash.generate_predictions \
  --checkpoint "$CKPT" --model-kind sft --test nl2bash \
  --data-dir data/nl2bash/processed \
  --out "$OUT/nl2bash/predictions.jsonl" \
  --max-new-tokens 128 --batch-size 16 || exit 1
echo "[$(date -u +%FT%TZ)] $NAME NL2Bash classic"
"$PY" -m eval_nl2bash.classic_metrics \
  --predictions "$OUT/nl2bash/predictions.jsonl" \
  --nl2bash-root ../nl2bash_ext \
  --out-dir "$OUT/nl2bash/classic" || echo "classic exit $?"

echo "[$(date -u +%FT%TZ)] done"
