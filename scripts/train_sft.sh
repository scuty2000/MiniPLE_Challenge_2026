#!/usr/bin/env bash
# Track E SFT launcher. Loads model weights only and starts a fresh SFT stage.
# Override the documented defaults with environment variables (including ATTN,
# LOSS_BACKEND, GRAD_CHECKPOINTING, and ALLOW_UNVERIFIED_BASE). The only
# positional option accepted is --resume FULL_STATE_PATH.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_bin="${PYTHON:-$PWD/.venv/bin/python}"
base_checkpoint="${BASE_CHECKPOINT:-baselines/50b/final_l3_mix.pt}"
data_dir="${DATA_DIR:-data/nl2bash/processed}"
train_split="${TRAIN_SPLIT:-train_curated}"
eval_split="${EVAL_SPLIT:-dev}"
tokenizer="${TOKENIZER:-baselines/validation/tokenizer.json}"
out_dir="${OUT_DIR:-runs/sft_curated}"

micro_batch="${MICRO_BATCH:-8}"
grad_accum="${GRAD_ACCUM:-4}"
lr="${LR:-1e-4}"
muon_lr="${MUON_LR:-2e-4}"
warmup_steps="${WARMUP_STEPS:-50}"
max_steps="${MAX_STEPS:-0}"
epochs="${EPOCHS:-1}"
lr_cycle="${LR_CYCLE:-total}"
lr_cycle_peak_decay="${LR_CYCLE_PEAK_DECAY:-1.0}"
eval_at_epoch_end="${EVAL_AT_EPOCH_END:-0}"
early_stop_patience="${EARLY_STOP_PATIENCE:-0}"
early_stop_min_delta="${EARLY_STOP_MIN_DELTA:-0.0}"
wandb_project="${WANDB_PROJECT:-miniple-track-e}"
wandb_entity="${WANDB_ENTITY:-}"
wandb_run_name="${WANDB_RUN_NAME:-}"
wandb_mode="${WANDB_MODE:-online}"
eval_interval="${EVAL_INTERVAL:-100}"
save_interval="${SAVE_INTERVAL:-100}"
log_interval="${LOG_INTERVAL:-10}"
eval_batch_size="${EVAL_BATCH_SIZE:-8}"
seed="${SEED:-1337}"
device="${DEVICE:-auto}"
dtype="${DTYPE:-auto}"
grad_clip="${GRAD_CLIP:-1.0}"
max_seq_len="${MAX_SEQ_LEN:-2048}"
too_long="${TOO_LONG:-skip}"
grad_checkpointing="${GRAD_CHECKPOINTING:-0}"
attn="${ATTN:-auto}"
loss_backend="${LOSS_BACKEND:-auto}"
allow_unverified_base="${ALLOW_UNVERIFIED_BASE:-0}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export PYTHONUNBUFFERED=1
# Preserve an explicitly exported visibility; otherwise select GPU_ID (default 0).
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${GPU_ID-0}"
fi

for path in "$base_checkpoint" "$tokenizer" "$data_dir/$train_split.jsonl" "$data_dir/$eval_split.jsonl"; do
  [[ -f "$path" ]] || { echo "Missing required file: $path" >&2; exit 1; }
done

mkdir -p "$out_dir"
exec 9>"$out_dir/job.lock"
flock -n 9 || { echo "A job already owns $out_dir" >&2; exit 1; }

resume=0
if (( $# > 0 )); then
  if (( $# == 2 )) && [[ "$1" == --resume ]]; then
    resume=1
    [[ -f "$2" ]] || { echo "Full SFT state not found: $2" >&2; exit 1; }
  elif (( $# == 1 )) && [[ "$1" == --resume=* ]]; then
    resume=1
    [[ -f "${1#--resume=}" ]] || { echo "Full SFT state not found: ${1#--resume=}" >&2; exit 1; }
  else
    echo "Usage: GPU_ID=0 OUT_DIR=runs/my_sft bash scripts/train_sft.sh [--resume runs/my_sft/last_state.pt]" >&2
    exit 2
  fi
fi
if (( ! resume )) && [[ -e "$out_dir/metrics.jsonl" || -e "$out_dir/last.pt" ]]; then
  echo "Output directory already contains SFT output. Use a fresh OUT_DIR or --resume last_state.pt." >&2
  exit 1
fi

grad_checkpoint_args=()
if [[ "$grad_checkpointing" == "1" ]]; then
  grad_checkpoint_args+=(--grad-checkpointing)
fi
lineage_args=()
if [[ "$allow_unverified_base" == "1" ]]; then
  lineage_args+=(--allow-unverified-base)
fi
eval_epoch_args=()
if [[ "$eval_at_epoch_end" == "1" ]]; then
  eval_epoch_args+=(--eval-at-epoch-end)
fi

trap 'code=$?; if (( code != 0 )); then printf "failed (exit %s)\n" "$code" >"$out_dir/status"; fi' EXIT
printf '%s\n' training >"$out_dir/status"

"$python_bin" -u train_sft.py \
  --base-checkpoint "$base_checkpoint" \
  --data-dir "$data_dir" \
  --train-split "$train_split" \
  --eval-split "$eval_split" \
  --tokenizer "$tokenizer" \
  --out-dir "$out_dir" \
  --micro-batch "$micro_batch" \
  --grad-accum "$grad_accum" \
  --lr "$lr" \
  --muon-lr "$muon_lr" \
  --warmup-steps "$warmup_steps" \
  --max-steps "$max_steps" \
  --epochs "$epochs" \
  --lr-cycle "$lr_cycle" \
  --lr-cycle-peak-decay "$lr_cycle_peak_decay" \
  "${eval_epoch_args[@]}" \
  --early-stop-patience "$early_stop_patience" \
  --early-stop-min-delta "$early_stop_min_delta" \
  --wandb-project "$wandb_project" \
  --wandb-entity "$wandb_entity" \
  --wandb-run-name "$wandb_run_name" \
  --wandb-mode "$wandb_mode" \
  --eval-interval "$eval_interval" \
  --save-interval "$save_interval" \
  --log-interval "$log_interval" \
  --eval-batch-size "$eval_batch_size" \
  --seed "$seed" \
  --device "$device" \
  --dtype "$dtype" \
  --grad-clip "$grad_clip" \
  --max-seq-len "$max_seq_len" \
  --too-long "$too_long" \
  --attn "$attn" \
  --loss-backend "$loss_backend" \
  "${grad_checkpoint_args[@]}" \
  "${lineage_args[@]}" \
  "$@" 2>&1 | tee -a "$out_dir/train.log"
printf '%s\n' complete >"$out_dir/status"
