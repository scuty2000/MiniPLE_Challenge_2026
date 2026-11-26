#!/usr/bin/env bash
# Full evaluation of one model on the Linux/3090 host (repository root).
#   bash eval_nl2bash/run_all.sh <base|sft> <checkpoint.pt> <out-dir> <nl2bash-root> <splits-dir>
# <splits-dir> = feature/data processed splits (prepare_nl2bash_data.py build --out-dir),
# hash-checked by data_splits.py. Layout written to <out-dir> (read by report.py):
#   predictions.jsonl (+ .meta.json)          ALFA (icalfa-aligned), GPU
#   icalfa/{summary,scores}_{embed,tfidf}      icalfa scorer, Docker (sequential)
#   classic/                                   EM, bash -n, bashlint template (ALFA)
#   masked_loss_test.json                      masked CE on ALFA (icalfa-aligned), GPU
#   masked_loss_dev.json                       masked CE on feature/data dev, GPU
#   nl2bash/predictions.jsonl, nl2bash/classic/, nl2bash/masked_loss.json   secondary test
#   retention/benchmarks.json, l2_ce.json      4 benchmarks (no --limit) + frozen L2 CE, GPU
# Each step is skipped when its output exists; delete it to recompute.
set -euo pipefail
KIND="$1"; CKPT="$2"; OUT="$3"; NL2BASH="$4"; SPLITS="$5"
export MINIPLE_NL2BASH_DATA="$SPLITS"
mkdir -p "$OUT/retention" "$OUT/logs" "$OUT/nl2bash"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/logs/run_all.log"; }
run() { log "RUN $*"; "$@" 2>&1 | tee -a "$OUT/logs/run_all.log"; }

# --- primary: InterCode-ALFA ------------------------------------------------
[ -s "$OUT/predictions.jsonl" ] || run python -m eval_nl2bash.generate_predictions \
  --checkpoint "$CKPT" --model-kind "$KIND" --test alfa --out "$OUT/predictions.jsonl"
for MODE in tfidf embed; do
  [ -s "$OUT/icalfa/summary_$MODE.json" ] || run python -m eval_nl2bash.icalfa_scorer \
    --predictions "$OUT/predictions.jsonl" --mode "$MODE" --out-dir "$OUT/icalfa" || \
    log "icalfa $MODE finished with benchmark errors; see $OUT/icalfa/errors_$MODE.jsonl"
done
[ -s "$OUT/classic/classic_summary.json" ] || run python -m eval_nl2bash.classic_metrics \
  --predictions "$OUT/predictions.jsonl" --nl2bash-root "$NL2BASH" --out-dir "$OUT/classic"
[ -s "$OUT/masked_loss_test.json" ] || run python -m eval_nl2bash.val_loss \
  --checkpoint "$CKPT" --split alfa_icalfa --out "$OUT/masked_loss_test.json"
[ -s "$OUT/masked_loss_dev.json" ] || run python -m eval_nl2bash.val_loss \
  --checkpoint "$CKPT" --split dev --out "$OUT/masked_loss_dev.json"

# --- secondary: NL2Bash official test (offline metrics only) ----------------
[ -s "$OUT/nl2bash/predictions.jsonl" ] || run python -m eval_nl2bash.generate_predictions \
  --checkpoint "$CKPT" --model-kind "$KIND" --test nl2bash --out "$OUT/nl2bash/predictions.jsonl"
[ -s "$OUT/nl2bash/classic/classic_summary.json" ] || run python -m eval_nl2bash.classic_metrics \
  --predictions "$OUT/nl2bash/predictions.jsonl" --nl2bash-root "$NL2BASH" --out-dir "$OUT/nl2bash/classic"
[ -s "$OUT/nl2bash/masked_loss.json" ] || run python -m eval_nl2bash.val_loss \
  --checkpoint "$CKPT" --split test_nl2bash --out "$OUT/nl2bash/masked_loss.json"

# --- retention ----------------------------------------------------------------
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
