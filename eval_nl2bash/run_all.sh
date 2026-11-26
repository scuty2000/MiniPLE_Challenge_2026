#!/usr/bin/env bash
# Full evaluation of one model on the Linux/3090 host (repository root).
#   bash eval_nl2bash/run_all.sh <base|sft> <checkpoint.pt> <out-dir> <nl2bash-root>
# Layout written to <out-dir> (read by report.py):
#   predictions.jsonl (+ .meta.json)      phase 4, GPU
#   icalfa/{summary,scores}_{embed,tfidf}  phase 1 scorer, Docker (sequential)
#   classic/                               phase 5, CPU
#   masked_loss_test.json                  phase 3, GPU
#   retention/benchmarks.json, l2_ce.json  phase 6, GPU (full suites, no --limit)
# Each step is skipped when its output exists; delete it to recompute.
# For the SFT model, the feature/data worktree must be on PYTHONPATH (or
# MINIPLE_DATA_WORKTREE set) for the chat template.
set -euo pipefail
KIND="$1"; CKPT="$2"; OUT="$3"; NL2BASH="$4"
mkdir -p "$OUT/retention" "$OUT/logs"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/logs/run_all.log"; }
run() { log "RUN $*"; "$@" 2>&1 | tee -a "$OUT/logs/run_all.log"; }

[ -s "$OUT/predictions.jsonl" ] || run python -m eval_nl2bash.generate_predictions \
  --checkpoint "$CKPT" --model-kind "$KIND" --out "$OUT/predictions.jsonl"

for MODE in tfidf embed; do
  [ -s "$OUT/icalfa/summary_$MODE.json" ] || run python -m eval_nl2bash.icalfa_scorer \
    --predictions "$OUT/predictions.jsonl" --mode "$MODE" --out-dir "$OUT/icalfa" || \
    log "icalfa $MODE finished with benchmark errors (exit $?); see $OUT/icalfa/errors_$MODE.jsonl"
done

[ -s "$OUT/classic/classic_summary.json" ] || run python -m eval_nl2bash.classic_metrics \
  --predictions "$OUT/predictions.jsonl" --nl2bash-root "$NL2BASH" --out-dir "$OUT/classic"

[ -s "$OUT/masked_loss_test.json" ] || run python -m eval_nl2bash.val_loss \
  --checkpoint "$CKPT" --split test --out "$OUT/masked_loss_test.json"

EVAL_CKPT="$CKPT"
if [ "$KIND" = sft ]; then
  ADAPTED="$OUT/retention/eval_checkpoint.pt"
  python -m eval_nl2bash.make_eval_checkpoint --source "$CKPT" --out "$ADAPTED" | tee -a "$OUT/logs/run_all.log"
  [ -f "$ADAPTED" ] && EVAL_CKPT="$ADAPTED"
fi
[ -s "$OUT/retention/benchmarks.json" ] || run python scripts/evaluate.py \
  --checkpoint "$EVAL_CKPT" --data-dir baselines/validation --out "$OUT/retention/benchmarks.json"
[ -s "$OUT/retention/l2_ce.json" ] || run python scripts/evaluate_loss.py \
  --checkpoint "$EVAL_CKPT" --data-dir baselines/validation --batch-size 20 --out "$OUT/retention/l2_ce.json"
log "done: $OUT"
