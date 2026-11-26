#!/usr/bin/env python3
"""Assistant-only supervised fine-tuning for the 146M MiniPLE model (Track E).

The checkpoint produced here is a new SFT stage: it loads **model weights only**
from a pretrained full training checkpoint, builds a fresh ``MuonAdamW``
optimizer, and uses a new warmup/decay schedule.  The pretraining optimizer,
schedule, and loader state are deliberately never restored.

Sequence contract (shared with ``eval_nl2bash.masked_loss``):

    <|bos|><|user_start|>Write a bash command for: {NL}<|user_end|>
    <|assistant_start|>{BASH}<|assistant_end|>

* ``ChatTemplate.encode`` supplies ``input_ids``, ``labels``, and ``loss_mask``.
* The trainer shifts them once: ``x = input_ids[:-1]``, ``y = labels[1:]``,
  ``mask = loss_mask[1:]``.  No packing, no left padding.
* ``y == -1`` marks prompt/padding positions.  Right-pad input positions hold
  ``<|bos|>`` (32759); padded labels stay ``-1`` and never reach the loss.
* The first assistant token is predicted from ``<|assistant_start|>`` and
  ``<|assistant_end|>`` is a supervised target.

Training loss is the token-weighted mean assistant CE.  For an optimizer step
with ``G`` microbatches, ``N`` is the total number of supervised tokens and
microbatch ``i`` contributes ``loss_i * n_i / N`` to backward.  This makes
gradient accumulation exactly equivalent to one large token-weighted batch.

Checkpoints:

* ``best_dev.pt`` / ``last.pt`` are generation/eval-ready: ``model``,
  ``model_config``, ``step`` (completed SFT updates), and a ``schedule`` with
  lineage and token accounting.
* ``last_state.pt`` is the separate full-state file used by ``--resume``.  It
  also contains the optimizer, GradScaler, loader position, counters, and RNG
  states.  It is not needed for generation.

Only development/eval splits may be used for decisions.  Names containing
``test`` are rejected for both training and evaluation.
"""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Iterable, Sequence

try:  # Keep --help importable on machines without the training environment.
    import numpy as np
except ImportError:  # pragma: no cover - reported by main()
    np = None
try:
    import torch
except ImportError:  # pragma: no cover - reported by main()
    torch = None

try:  # model import needs torch; keep module importable for --help and tests.
    from model import MiniPLE, MiniPLEConfig
    from muon import MuonAdamW
except ImportError:  # pragma: no cover
    MiniPLE = MiniPLEConfig = MuonAdamW = None


BOS = 32759
USER_START = 32760
USER_END = 32761
ASSISTANT_START = 32762
ASSISTANT_END = 32763
IGNORE_INDEX = -1
INHERITED_TRAINING_TOKENS = 49_999_872_000
SFT_CHECKPOINT_FORMAT = "miniple_sft_checkpoint_v1"
SFT_STATE_FORMAT = "miniple_sft_full_state_v1"


# --------------------------------------------------------------------- CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Supervised fine-tuning of the pretrained MiniPLE model on the "
            "NL2Bash/InterCode-ALFA chat splits. Loads model weights only and "
            "starts a fresh optimizer/schedule."
        )
    )
    parser.add_argument("--base-checkpoint", type=Path,
                        default=Path("baselines/50b/final_l3_mix.pt"),
                        help="Trusted pretrained full checkpoint; only its model weights are used")
    parser.add_argument("--data-dir", type=Path, default=Path("data/nl2bash/processed"),
                        help="Directory containing <split>.jsonl files")
    parser.add_argument("--train-split", default="train_curated",
                        help="JSONL split name without .jsonl; test splits are refused")
    parser.add_argument("--eval-split", default="dev",
                        help="Development JSONL split name; test splits are refused")
    parser.add_argument("--tokenizer", type=Path,
                        default=Path("baselines/validation/tokenizer.json"),
                        help="Frozen course tokenizer")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/sft_curated"),
                        help="Fresh run directory for checkpoints, metrics, and logs")

    parser.add_argument("--micro-batch", type=int, default=8,
                        help="Maximum examples per microbatch (variable length, right-padded)")
    parser.add_argument("--grad-accum", type=int, default=4,
                        help="Microbatches accumulated per optimizer update")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Peak AdamW LR for embeddings, norms, and other auxiliary parameters")
    parser.add_argument("--muon-lr", type=float, default=2e-4,
                        help="Peak Muon LR for hidden matrices")
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--muon-ns-steps", type=int, default=5)
    parser.add_argument("--warmup-steps", type=int, default=50,
                        help="Linear warmup updates; 0 disables warmup")
    parser.add_argument("--max-steps", type=int, default=0,
                        help="Optimizer updates; 0 means one epoch over the shuffled training split")
    parser.add_argument("--eval-interval", type=int, default=100,
                        help="Evaluate on --eval-split every N updates; 0 disables intermediate evaluation")
    parser.add_argument("--save-interval", type=int, default=100,
                        help="Save last.pt/last_state.pt every N updates; 0 saves only at the end")
    parser.add_argument("--log-interval", type=int, default=10,
                        help="Print/log every N updates; the final update is always logged")
    parser.add_argument("--eval-batch-size", type=int, default=8,
                        help="Examples per evaluation batch (does not affect the token-weighted CE)")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:0, mps, cpu, ...")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto",
                        help="Autocast compute dtype; parameters and optimizer remain FP32")
    parser.add_argument("--grad-clip", type=float, default=1.0,
                        help="Global gradient-norm clip after unscaling, before the optimizer step")
    parser.add_argument("--max-seq-len", type=int, default=2048,
                        help="Encode/keep examples up to this length (<= checkpoint max_seq_len)")
    parser.add_argument("--too-long", choices=["skip", "error"], default="skip",
                        help="Skip over-length rows (logged) or abort")
    parser.add_argument("--grad-checkpointing", action="store_true",
                        help="Trade compute for activation memory in the decoder")
    parser.add_argument("--attn", choices=["auto", "flash", "sdpa"], default="auto",
                        help="Attention backend override for training")
    parser.add_argument("--loss-backend", choices=["auto", "torch", "liger", "chunked"],
                        default="auto", help="Linear-CE backend override for training")
    parser.add_argument("--resume", type=Path, default=None,
                        help="Full-state checkpoint (last_state.pt) from an interrupted SFT run")
    return parser.parse_args(argv)


# ------------------------------------------------------------------- utils


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def choose_device(spec: str):
    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def choose_dtype(spec: str, device):
    if spec == "bf16":
        return torch.bfloat16
    if spec == "fp16":
        return torch.float16
    if spec == "fp32":
        return torch.float32
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float16
    return torch.float32


def autocast_context(device, dtype):
    if device.type in {"cuda", "mps"} and dtype in {torch.float16, torch.bfloat16}:
        return torch.autocast(device_type=device.type, dtype=dtype)
    return contextlib.nullcontext()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    if np is not None:
        np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def log_metrics(out_dir: Path, event: str, **values) -> None:
    record = {"time_unix": time.time(), "event": event, **_jsonable(values)}
    with (out_dir / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")


def lr_factor(step: int, max_steps: int, warmup_steps: int) -> float:
    """Linear warmup followed by linear decay over the planned horizon.

    ``step`` is the zero-based index of the update about to run.  The last
    update keeps a small residual LR rather than being a zero-LR no-op; the
    linear curve would reach zero at ``max_steps`` (one step after the run).
    """
    if max_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    denominator = max_steps - warmup_steps
    if denominator <= 0:
        return 1.0
    return max(0.0, (max_steps - step) / denominator)


# -------------------------------------------------------------------- data


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict) or not isinstance(row.get("nl"), str) \
                    or not isinstance(row.get("bash"), str):
                raise ValueError(
                    f"{path}:{line_number}: expected object with string 'nl' and 'bash'"
                )
            rows.append({
                "id": row.get("id"),
                "nl": row["nl"],
                "bash": row["bash"],
            })
    if not rows:
        raise ValueError(f"{path} contains no examples")
    return rows


def encode_rows(
    rows: Iterable[dict[str, Any]],
    template,
    tokenizer,
    *,
    max_seq_len: int,
    too_long: str,
) -> tuple[list[dict[str, list[int]]], int]:
    """Encode rows with ChatTemplate and enforce the documented mask contract."""
    from eval_nl2bash.common import check_encoding

    encoded: list[dict[str, list[int]]] = []
    skipped = 0
    for row in rows:
        label = row.get("id") or row.get("nl", "")[:60]
        try:
            enc = template.encode(tokenizer, row["nl"], row["bash"],
                                  max_seq_len=max_seq_len)
        except Exception as exc:
            raise ValueError(f"Failed to encode row {label!r}: {exc}") from exc
        if enc["too_long"]:
            if too_long == "error":
                raise ValueError(
                    f"Row {label!r} encodes to {enc['n_input_tokens']} tokens, "
                    f"above --max-seq-len {max_seq_len}"
                )
            skipped += 1
            continue
        clean = {
            "input_ids": [int(token) for token in enc["input_ids"]],
            "labels": [int(token) for token in enc["labels"]],
            "loss_mask": [int(flag) for flag in enc["loss_mask"]],
        }
        try:
            check_encoding(clean, max_seq_len)
        except AssertionError as exc:
            raise ValueError(f"Row {label!r} violates the chat/mask contract: {exc}") from exc
        encoded.append(clean)
    if not encoded:
        raise ValueError("No training/evaluation examples remain after encoding")
    return encoded, skipped


def collate(examples: Sequence[dict[str, list[int]]], pad_id: int = BOS):
    """Right-pad shifted SFT examples.

    ``x = input_ids[:-1]``, ``y = labels[1:]``, ``mask = loss_mask[1:]``.
    Padding uses ``pad_id`` for x, -1 for y, and 0 for the mask.
    """
    if not examples:
        raise ValueError("Cannot collate an empty batch")
    pairs = []
    for example in examples:
        ids = list(example["input_ids"])
        labels = list(example["labels"])
        mask = list(example["loss_mask"])
        if not (len(ids) == len(labels) == len(mask)):
            raise ValueError("input_ids, labels, and loss_mask lengths differ")
        pairs.append((ids[:-1], labels[1:], mask[1:]))
    width = max(len(x) for x, _, _ in pairs)
    x_out = torch.full((len(pairs), width), pad_id, dtype=torch.long)
    y_out = torch.full((len(pairs), width), IGNORE_INDEX, dtype=torch.long)
    mask_out = torch.zeros((len(pairs), width), dtype=torch.bool)
    for row, (ids, labels, mask) in enumerate(pairs):
        x_out[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        y_out[row, :len(labels)] = torch.tensor(labels, dtype=torch.long)
        mask_out[row, :len(mask)] = torch.tensor(mask, dtype=torch.bool)
    return x_out, y_out, mask_out


def split_stats(encoded: Sequence[dict[str, list[int]]]) -> dict[str, int]:
    return {
        "examples": len(encoded),
        "encoded_sequence_tokens": sum(len(e["input_ids"]) for e in encoded),
        "nonpadding_input_tokens": sum(len(e["input_ids"]) - 1 for e in encoded),
        "assistant_tokens": sum(sum(e["loss_mask"][1:]) for e in encoded),
        "max_input_tokens": max(len(e["input_ids"]) - 1 for e in encoded),
        "max_assistant_tokens": max(sum(e["loss_mask"][1:]) for e in encoded),
    }


def build_dataset_manifest(
    *,
    train_split: str,
    eval_split: str,
    train_path: Path,
    eval_path: Path,
    train_stats: dict[str, int],
    eval_stats: dict[str, int],
    train_skipped: int,
    eval_skipped: int,
    tokenizer_sha256: str,
    max_seq_len: int,
    too_long: str,
) -> tuple[dict[str, Any], str]:
    """Describe exactly the bytes and token counts the trainer consumes."""
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "train_split": train_split,
        "eval_split": eval_split,
        "train_file": train_path.name,
        "train_file_sha256": sha256_file(train_path),
        "eval_file": eval_path.name,
        "eval_file_sha256": sha256_file(eval_path),
        "train_skipped_too_long": train_skipped,
        "eval_skipped_too_long": eval_skipped,
        "train": train_stats,
        "eval": eval_stats,
        "tokenizer_sha256": tokenizer_sha256,
        "max_seq_len": max_seq_len,
        "too_long_policy": too_long,
    }
    split_manifest = train_path.parent / "split_manifest.json"
    if split_manifest.exists():
        manifest["split_manifest_sha256"] = sha256_file(split_manifest)
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    return manifest, hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- training


def masked_lm_loss(model, x, y):
    """Mean CE over ``y != -1`` and that supervised-token count.

    Only selected hidden rows reach ``model._linear_ce``; ``-1`` is never a
    target.  The returned loss is a mean over supervised tokens, so callers
    multiply it by the count to obtain a sum.
    """
    flat_y = y.reshape(-1)
    keep = flat_y != IGNORE_INDEX
    supervised = int(keep.sum())
    if supervised == 0:
        raise ValueError("Batch has no supervised assistant tokens")
    hidden = model._decoder(x)
    flat_hidden = hidden.reshape(-1, hidden.size(-1))
    loss = model._linear_ce(flat_hidden[keep], flat_y[keep])
    return loss, supervised


def run_optimizer_step(
    model,
    optimizer,
    scaler,
    microbatches: Sequence[tuple[Any, Any]],
    *,
    grad_clip: float,
    device,
    dtype,
) -> dict[str, float | int]:
    """One token-weighted accumulated update using prebuilt microbatches."""
    counts = [int((y != IGNORE_INDEX).sum()) for _, y in microbatches]
    total_supervised = sum(counts)
    if total_supervised <= 0:
        raise ValueError("Optimizer step has no supervised assistant tokens")

    step_loss = None
    for (x, y), count in zip(microbatches, counts):
        with autocast_context(device, dtype):
            loss, supervised = masked_lm_loss(model, x, y)
        if supervised != count:
            raise RuntimeError("Supervised-token count changed during the step")
        scaled = loss * (count / total_supervised)
        if not bool(torch.isfinite(scaled).all()):
            raise FloatingPointError(f"Non-finite SFT loss at count={count}")
        scaler.scale(scaled).backward()
        detached = scaled.detach().float()
        step_loss = detached if step_loss is None else step_loss + detached

    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), grad_clip,
        foreach=(device.type == "cuda"),
        error_if_nonfinite=True,
    )
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return {
        "loss": float(step_loss),
        "supervised_tokens": total_supervised,
        "grad_norm": float(grad_norm),
    }


def evaluate_dataset(
    model,
    encoded: Sequence[dict[str, list[int]]],
    *,
    batch_size: int,
    device,
    dtype,
    pad_id: int = BOS,
) -> dict[str, Any]:
    """Token-weighted assistant CE over a development split."""
    if batch_size <= 0:
        raise ValueError("--eval-batch-size must be positive")
    was_training = model.training
    model.eval()
    order = sorted(range(len(encoded)),
                   key=lambda index: (len(encoded[index]["input_ids"]), index))
    total_ce = 0.0
    supervised_tokens = 0
    input_tokens = 0
    try:
        with torch.inference_mode():
            for start in range(0, len(order), batch_size):
                indices = order[start:start + batch_size]
                batch = [encoded[index] for index in indices]
                x, y, mask = collate(batch, pad_id=pad_id)
                count = int(mask.sum())
                if count != int((y != IGNORE_INDEX).sum()):
                    raise RuntimeError("Loss mask and shifted labels disagree")
                input_tokens += sum(len(example["input_ids"]) - 1 for example in batch)
                x = x.to(device)
                y = y.to(device)
                with autocast_context(device, dtype):
                    loss, supervised = masked_lm_loss(model, x, y)
                if supervised != count:
                    raise RuntimeError("Evaluation supervised-token count mismatch")
                total_ce += float(loss.float()) * supervised
                supervised_tokens += supervised
    finally:
        model.train(was_training)
    if supervised_tokens == 0:
        raise ValueError("Evaluation split has no supervised assistant tokens")
    ce = total_ce / supervised_tokens
    return {
        "ce": ce,
        "perplexity": math.exp(min(ce, 20.0)),
        "supervised_tokens": supervised_tokens,
        "nonpadding_input_tokens": input_tokens,
        "examples": len(encoded),
        "unit": "nats per supervised assistant token",
    }


class ShuffleLoader:
    """Deterministic epoch-wise shuffling with resumable position."""

    def __init__(self, examples, micro_batch: int, seed: int,
                 epoch: int = 0, cursor: int = 0):
        if not examples:
            raise ValueError("ShuffleLoader needs at least one example")
        if micro_batch <= 0:
            raise ValueError("micro_batch must be positive")
        self.examples = list(examples)
        self.micro_batch = micro_batch
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.cursor = int(cursor)
        self._order: list[int] | None = None
        self._order_epoch: int | None = None
        if not 0 <= self.cursor <= len(self.examples):
            raise ValueError("Invalid loader cursor")

    def _permutation(self, epoch: int) -> list[int]:
        order = list(range(len(self.examples)))
        # A string seed is hashed stably by Python's random module.
        random.Random(f"{self.seed}:{epoch}").shuffle(order)
        return order

    def _ensure_order(self) -> None:
        if self._order is None or self._order_epoch != self.epoch:
            self._order = self._permutation(self.epoch)
            self._order_epoch = self.epoch

    def next_microbatch(self) -> list[dict[str, list[int]]]:
        self._ensure_order()
        if self.cursor >= len(self.examples):
            self.epoch += 1
            self.cursor = 0
            self._ensure_order()
        assert self._order is not None
        indices = self._order[self.cursor:self.cursor + self.micro_batch]
        if not indices:
            raise RuntimeError("ShuffleLoader produced an empty microbatch")
        self.cursor += len(indices)
        return [self.examples[index] for index in indices]

    def state_dict(self) -> dict[str, int]:
        return {"epoch": self.epoch, "cursor": self.cursor}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        epoch = int(state["epoch"])
        cursor = int(state["cursor"])
        if epoch < 0 or not 0 <= cursor <= len(self.examples):
            raise ValueError("Resume loader state is out of range")
        self.epoch = epoch
        self.cursor = cursor
        self._order = None
        self._order_epoch = None


def resolve_max_steps(requested: int, examples: int, micro_batch: int,
                      grad_accum: int) -> int:
    if requested > 0:
        return requested
    if requested < 0:
        raise ValueError("--max-steps must be nonnegative")
    per_step = micro_batch * grad_accum
    return max(1, math.ceil(examples / per_step))


# -------------------------------------------------------------- checkpoints


def _strip_compile_prefix(state_dict: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    prefix = "_orig_mod."
    if state_dict and all(key.startswith(prefix) for key in state_dict):
        return {key[len(prefix):]: value for key, value in state_dict.items()}, True
    return dict(state_dict), False


def _raw_model_state(model) -> dict[str, Any]:
    """CPU state dict with compile prefixes removed and no live CUDA tensors."""
    stripped, _ = _strip_compile_prefix(model.state_dict())
    return {key: value.detach().to("cpu") for key, value in stripped.items()}


def build_schedule(
    *,
    args: argparse.Namespace,
    max_steps: int,
    base_checkpoint_sha256: str,
    dataset_manifest_sha256: str,
    tokenizer_sha256: str,
    step: int,
    train_tokens: int,
    assistant_tokens: int,
    examples: int,
    val_loss: float | None,
    val_loss_step: int | None,
    dtype,
) -> dict[str, Any]:
    """Lineage and accounting stored in generation checkpoints."""
    tokens_per_step = (
        int(round(train_tokens / step)) if step > 0 else 0
    )
    args_dict = _jsonable(vars(args))
    return {
        # evaluate_loss.py reads this key.  Batches are variable-length, so it is
        # the mean non-padding input tokens per completed SFT update; the exact
        # counters below are authoritative.
        "tokens_per_step": tokens_per_step,
        "tokens_per_step_semantics": (
            "mean non-padding input tokens per completed SFT update; "
            "sft_train_tokens is exact"
        ),
        "step_semantics": "completed SFT optimizer updates",
        "base_checkpoint": str(args.base_checkpoint),
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "inherited_training_tokens": INHERITED_TRAINING_TOKENS,
        "sft_train_tokens": int(train_tokens),
        "sft_assistant_tokens": int(assistant_tokens),
        "sft_examples": int(examples),
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "train_split": args.train_split,
        "eval_split": args.eval_split,
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "max_seq_len": args.max_seq_len,
        "max_steps": int(max_steps),
        "warmup_steps": args.warmup_steps,
        "lr": args.lr,
        "muon_lr": args.muon_lr,
        "weight_decay": args.weight_decay,
        "beta1": args.beta1,
        "beta2": args.beta2,
        "muon_momentum": args.muon_momentum,
        "muon_ns_steps": args.muon_ns_steps,
        "grad_clip": args.grad_clip,
        "seed": args.seed,
        "dtype": str(dtype),
        "too_long": args.too_long,
        "val_loss": None if val_loss is None else float(val_loss),
        "val_loss_step": None if val_loss_step is None else int(val_loss_step),
        "args": args_dict,
    }


def _atomic_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def save_generation_checkpoint(
    path: Path,
    model,
    *,
    step: int,
    schedule: dict[str, Any],
    args: argparse.Namespace,
    val_loss: float | None,
) -> None:
    payload = {
        "format": SFT_CHECKPOINT_FORMAT,
        "model": _raw_model_state(model),
        "model_config": asdict(model.cfg),
        "step": int(step),
        "schedule": schedule,
        "args": _jsonable(vars(args)),
        "val_loss": None if val_loss is None else float(val_loss),
    }
    _atomic_save(payload, path)


def save_full_state(
    path: Path,
    model,
    optimizer,
    scaler,
    *,
    step: int,
    schedule: dict[str, Any],
    args: argparse.Namespace,
    loader_state: dict[str, Any],
    counters: dict[str, int],
    val_loss: float | None,
    best_val_loss: float | None,
) -> None:
    payload = {
        "format": SFT_STATE_FORMAT,
        "model": _raw_model_state(model),
        "model_config": asdict(model.cfg),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "step": int(step),
        "schedule": schedule,
        "args": _jsonable(vars(args)),
        "loader": dict(loader_state),
        "counters": {key: int(value) for key, value in counters.items()},
        "val_loss": None if val_loss is None else float(val_loss),
        "best_val_loss": None if best_val_loss is None else float(best_val_loss),
        "torch_rng": torch.get_rng_state(),
        "python_rng": random.getstate(),
    }
    if np is not None:
        payload["numpy_rng"] = np.random.get_state()
    if torch.cuda.is_available():
        payload["cuda_rng"] = torch.cuda.get_rng_state_all()
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        payload["mps_rng"] = torch.mps.get_rng_state()
    _atomic_save(payload, path)


def check_resume_metadata(
    saved_schedule: dict[str, Any],
    *,
    base_checkpoint_sha256: str,
    dataset_manifest_sha256: str,
    expected: dict[str, Any],
) -> None:
    """Reject a resume that would silently change the SFT experiment."""
    required = (
        "tokens_per_step", "base_checkpoint_sha256", "inherited_training_tokens",
        "sft_train_tokens", "sft_assistant_tokens", "dataset_manifest_sha256",
        "args", "val_loss",
    )
    missing = [key for key in required if key not in saved_schedule]
    if missing:
        raise ValueError(f"Resume schedule is missing keys: {missing}")
    checks = {
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "inherited_training_tokens": INHERITED_TRAINING_TOKENS,
    }
    for key, value in expected.items():
        checks[key] = value
    for key, value in checks.items():
        if saved_schedule.get(key) != value:
            raise ValueError(
                f"Resume mismatch for {key}: checkpoint={saved_schedule.get(key)!r}, "
                f"current={value!r}. Use the original base checkpoint, data, and "
                "training geometry/schedule."
            )


def restore_full_state(
    path: Path,
    model,
    optimizer,
    scaler,
    *,
    args: argparse.Namespace,
    base_checkpoint_sha256: str,
    dataset_manifest_sha256: str,
    max_steps: int,
    tokenizer_sha256: str,
    dtype,
    device,
) -> dict[str, Any]:
    """Restore model/optimizer/step/RNG/loader for an interrupted SFT run."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or state.get("format") != SFT_STATE_FORMAT:
        raise ValueError(
            f"{path} is not a full SFT state file ({SFT_STATE_FORMAT}); "
            "generation checkpoints cannot restore an optimizer"
        )
    for key in ("model", "model_config", "optimizer", "scaler", "step",
                "schedule", "args", "loader", "counters", "val_loss",
                "best_val_loss", "torch_rng", "python_rng"):
        if key not in state:
            raise ValueError(f"Resume checkpoint is missing {key!r}")

    saved_schedule = state["schedule"]
    check_resume_metadata(
        saved_schedule,
        base_checkpoint_sha256=base_checkpoint_sha256,
        dataset_manifest_sha256=dataset_manifest_sha256,
        expected={
            "tokenizer_sha256": tokenizer_sha256,
            "dtype": str(dtype),
            "max_steps": max_steps,
            "micro_batch": args.micro_batch,
            "grad_accum": args.grad_accum,
            "max_seq_len": args.max_seq_len,
            "warmup_steps": args.warmup_steps,
            "lr": args.lr,
            "muon_lr": args.muon_lr,
            "weight_decay": args.weight_decay,
            "beta1": args.beta1,
            "beta2": args.beta2,
            "muon_momentum": args.muon_momentum,
            "muon_ns_steps": args.muon_ns_steps,
            "grad_clip": args.grad_clip,
            "seed": args.seed,
            "too_long": args.too_long,
            "train_split": args.train_split,
            "eval_split": args.eval_split,
        },
    )

    saved_cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    architecture_fields = (
        "architecture_version", "vocab_size", "max_seq_len", "n_layers",
        "d_model", "d_ff", "n_heads", "n_kv_heads", "head_dim", "local_window",
        "attention_pattern", "global_nope", "ple_dim", "dropout", "rope_base",
        "rms_eps",
    )
    current_cfg = asdict(model.cfg)
    saved_cfg_dict = asdict(saved_cfg)
    for field in architecture_fields:
        if saved_cfg_dict[field] != current_cfg[field]:
            raise ValueError(
                f"Resume architecture mismatch for {field}: "
                f"checkpoint={saved_cfg_dict[field]!r}, current={current_cfg[field]!r}"
            )

    model_state, _ = _strip_compile_prefix(state["model"])
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(state["optimizer"])
    if "scaler" in state:
        scaler.load_state_dict(state["scaler"])

    step = int(state["step"])
    if not 0 <= step <= max_steps:
        raise ValueError(f"Resume step {step} is outside [0, {max_steps}]")
    if step == max_steps:
        raise ValueError("Resume checkpoint has already completed the planned SFT updates")

    torch.set_rng_state(state["torch_rng"].cpu())
    random.setstate(state["python_rng"])
    if np is not None and "numpy_rng" in state:
        np.random.set_state(state["numpy_rng"])
    if device.type == "cuda" and "cuda_rng" in state:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    if device.type == "mps" and "mps_rng" in state:
        torch.mps.set_rng_state(state["mps_rng"])

    counters = {key: int(value) for key, value in state["counters"].items()}
    for key in ("train_tokens", "assistant_tokens", "examples"):
        if key not in counters:
            raise ValueError(f"Resume counters are missing {key!r}")
    if int(saved_schedule["sft_train_tokens"]) != counters["train_tokens"]:
        raise ValueError("Resume schedule/counter mismatch for sft_train_tokens")
    if int(saved_schedule["sft_assistant_tokens"]) != counters["assistant_tokens"]:
        raise ValueError("Resume schedule/counter mismatch for sft_assistant_tokens")

    return {
        "step": step,
        "loader": state["loader"],
        "counters": counters,
        "val_loss": state["val_loss"],
        "val_loss_step": saved_schedule.get("val_loss_step"),
        "best_val_loss": state["best_val_loss"],
    }


# --------------------------------------------------------------------- main


def _validate_args(args: argparse.Namespace) -> None:
    for name in ("micro_batch", "grad_accum", "eval_batch_size", "max_steps",
                 "warmup_steps", "eval_interval", "save_interval", "log_interval",
                 "max_seq_len", "muon_ns_steps"):
        value = getattr(args, name)
        if value < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be nonnegative")
    for name in ("micro_batch", "grad_accum", "eval_batch_size", "max_seq_len",
                 "muon_ns_steps"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    for name in ("lr", "muon_lr", "grad_clip"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.weight_decay < 0:
        raise ValueError("--weight-decay must be nonnegative")
    if not 0 <= args.muon_momentum < 1:
        raise ValueError("--muon-momentum must be in [0, 1)")
    for name in ("train_split", "eval_split"):
        split = getattr(args, name).lower()
        if "test" in split:
            raise ValueError(
                f"--{name.replace('_', '-')} {getattr(args, name)!r} is a test split. "
                "Use dev/eval-val for SFT decisions; the test split is final-report only."
            )
    if args.train_split == args.eval_split:
        raise ValueError("Training and evaluation splits must differ")


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if torch is None:
        raise SystemExit(
            "PyTorch is required for SFT. Install the course environment "
            "(requirements.txt; torch>=2.5) and retry."
        )
    if np is None:
        raise SystemExit("NumPy is required for SFT. Install requirements.txt and retry.")
    _validate_args(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    if device.type == "cpu" and dtype != torch.float32:
        raise ValueError("CPU SFT supports --dtype auto or fp32")

    print(f"device: {device}; autocast dtype: {dtype}")
    print(f"base checkpoint: {args.base_checkpoint}")
    base_checkpoint_sha256 = sha256_file(args.base_checkpoint)
    print(f"base checkpoint SHA256: {base_checkpoint_sha256}")

    # ------------------------------------------------------- base weights only
    base_state = torch.load(args.base_checkpoint, map_location="cpu",
                            weights_only=False)
    if not isinstance(base_state, dict) or "model" not in base_state \
            or "model_config" not in base_state:
        raise ValueError(
            f"{args.base_checkpoint} is not a readable MiniPLE full checkpoint"
        )
    base_schedule = base_state.get("schedule") or {}
    declared_inherited = base_schedule.get("total_scheduled_tokens")
    if declared_inherited is not None and int(declared_inherited) != INHERITED_TRAINING_TOKENS:
        raise ValueError(
            f"Base checkpoint declares {int(declared_inherited):,} pretraining tokens; "
            f"Track E expects the supplied 50B checkpoint ({INHERITED_TRAINING_TOKENS:,})."
        )
    cfg = MiniPLEConfig.from_checkpoint(base_state["model_config"])
    cfg.attn_backend = args.attn
    cfg.loss_backend = args.loss_backend
    cfg.gradient_checkpointing = args.grad_checkpointing
    cfg.dropout = 0.0
    if args.max_seq_len > cfg.max_seq_len:
        raise ValueError(
            f"--max-seq-len {args.max_seq_len} exceeds checkpoint context {cfg.max_seq_len}"
        )
    model_state, prefix_stripped = _strip_compile_prefix(base_state["model"])
    model = MiniPLE(cfg)
    model.load_state_dict(model_state, strict=True)
    model.to(device)
    del base_state
    print(f"trainable parameters: {model.num_parameters():,} "
          f"({model.num_parameters() / 1e6:.3f}M)")
    if declared_inherited is None:
        print("note: base checkpoint has no pretraining schedule; using the documented "
              f"inherited budget {INHERITED_TRAINING_TOKENS:,}")
    if prefix_stripped:
        print("note: stripped a uniform _orig_mod. prefix from base weights")

    # --------------------------------------------------------------- dataset
    from data_pipeline.chat import ChatTemplate, load_tokenizer

    tokenizer = load_tokenizer(args.tokenizer)
    template = ChatTemplate()
    tokenizer_sha256 = sha256_file(args.tokenizer)
    train_path = args.data_dir / f"{args.train_split}.jsonl"
    eval_path = args.data_dir / f"{args.eval_split}.jsonl"
    for path in (train_path, eval_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing split file: {path}")
    train_rows = load_jsonl(train_path)
    eval_rows = load_jsonl(eval_path)
    train_encoded, train_skipped = encode_rows(
        train_rows, template, tokenizer,
        max_seq_len=args.max_seq_len, too_long=args.too_long,
    )
    eval_encoded, eval_skipped = encode_rows(
        eval_rows, template, tokenizer,
        max_seq_len=args.max_seq_len, too_long=args.too_long,
    )
    train_stats = split_stats(train_encoded)
    eval_stats = split_stats(eval_encoded)
    manifest, dataset_manifest_sha256 = build_dataset_manifest(
        train_split=args.train_split,
        eval_split=args.eval_split,
        train_path=train_path,
        eval_path=eval_path,
        train_stats=train_stats,
        eval_stats=eval_stats,
        train_skipped=train_skipped,
        eval_skipped=eval_skipped,
        tokenizer_sha256=tokenizer_sha256,
        max_seq_len=args.max_seq_len,
        too_long=args.too_long,
    )
    manifest_payload = {
        "manifest": manifest,
        "manifest_sha256": dataset_manifest_sha256,
    }
    manifest_path = args.out_dir / "dataset_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest_path.with_name(manifest_path.name + ".tmp")
    temporary.write_text(json.dumps(manifest_payload, indent=2) + "\n")
    os.replace(temporary, manifest_path)
    print(f"train split {args.train_split}: {train_stats['examples']:,} examples, "
          f"{train_stats['nonpadding_input_tokens']:,} non-padding input tokens, "
          f"{train_stats['assistant_tokens']:,} assistant targets"
          + (f" ({train_skipped:,} skipped too long)" if train_skipped else ""))
    print(f"eval split  {args.eval_split}: {eval_stats['examples']:,} examples, "
          f"{eval_stats['nonpadding_input_tokens']:,} non-padding input tokens, "
          f"{eval_stats['assistant_tokens']:,} assistant targets"
          + (f" ({eval_skipped:,} skipped too long)" if eval_skipped else ""))
    print(f"dataset manifest SHA256: {dataset_manifest_sha256}")

    max_steps = resolve_max_steps(
        args.max_steps, len(train_encoded), args.micro_batch, args.grad_accum,
    )
    if args.max_steps == 0:
        print(f"--max-steps 0 -> one epoch = {max_steps:,} optimizer updates")
    if args.warmup_steps >= max_steps:
        raise ValueError("--warmup-steps must be smaller than --max-steps")
    print(f"updates: {max_steps:,}; micro-batch {args.micro_batch}; "
          f"grad-accum {args.grad_accum}; max-seq-len {args.max_seq_len}")

    # ------------------------------------------------------------- optimizer
    optimizer = MuonAdamW(
        model,
        lr=args.lr,
        muon_lr=args.muon_lr,
        weight_decay=args.weight_decay,
        betas=(args.beta1, args.beta2),
        momentum=args.muon_momentum,
        ns_steps=args.muon_ns_steps,
        compile_ns=False,
    )
    for group in optimizer.param_groups:
        print(f"optimizer {group['kind']}: "
              f"{sum(p.numel() for p in group['params']):,} parameters; "
              f"peak_lr={group['initial_lr']}")
    scaler = torch.amp.GradScaler(
        device.type,
        enabled=(device.type in {"cuda", "mps"} and dtype == torch.float16),
    )
    loader = ShuffleLoader(train_encoded, args.micro_batch, args.seed)

    counters = {"train_tokens": 0, "assistant_tokens": 0, "examples": 0}
    start_step = 0
    last_val_loss = None
    last_val_step = None
    best_val_loss = None
    loader_state = loader.state_dict()
    if args.resume is not None:
        restored = restore_full_state(
            args.resume,
            model,
            optimizer,
            scaler,
            args=args,
            base_checkpoint_sha256=base_checkpoint_sha256,
            dataset_manifest_sha256=dataset_manifest_sha256,
            max_steps=max_steps,
            tokenizer_sha256=tokenizer_sha256,
            dtype=dtype,
            device=device,
        )
        start_step = restored["step"]
        loader.load_state_dict(restored["loader"])
        loader_state = loader.state_dict()
        counters = restored["counters"]
        last_val_loss = restored["val_loss"]
        last_val_step = restored["val_loss_step"]
        best_val_loss = restored["best_val_loss"]
        print(f"resumed {args.resume} at completed SFT step {start_step:,}")

    # ------------------------------------------------------------- run setup
    args_dict = _jsonable(vars(args))
    log_metrics(
        args.out_dir, "start",
        step=start_step,
        max_steps=max_steps,
        resume=str(args.resume) if args.resume else None,
        base_checkpoint_sha256=base_checkpoint_sha256,
        dataset_manifest_sha256=dataset_manifest_sha256,
        inherited_training_tokens=INHERITED_TRAINING_TOKENS,
        train_stats=train_stats,
        eval_stats=eval_stats,
        parameters=model.num_parameters(),
        device=str(device),
        dtype=str(dtype),
        args=args_dict,
    )
    (args.out_dir / "run_config.json").write_text(
        json.dumps({
            "args": args_dict,
            "max_steps": max_steps,
            "base_checkpoint_sha256": base_checkpoint_sha256,
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "inherited_training_tokens": INHERITED_TRAINING_TOKENS,
            "train_stats": train_stats,
            "eval_stats": eval_stats,
        }, indent=2) + "\n"
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    run_start = time.perf_counter()
    window_start = run_start
    window_examples = 0
    window_input_tokens = 0
    window_assistant_tokens = 0
    window_loss_sum = 0.0
    window_supervised = 0
    peak_allocated_gib = 0.0
    peak_reserved_gib = 0.0
    recent_step_loss = None

    def schedule_for(step: int, val_loss, val_step) -> dict[str, Any]:
        return build_schedule(
            args=args,
            max_steps=max_steps,
            base_checkpoint_sha256=base_checkpoint_sha256,
            dataset_manifest_sha256=dataset_manifest_sha256,
            tokenizer_sha256=tokenizer_sha256,
            step=step,
            train_tokens=counters["train_tokens"],
            assistant_tokens=counters["assistant_tokens"],
            examples=counters["examples"],
            val_loss=val_loss,
            val_loss_step=val_step,
            dtype=dtype,
        )

    for step_index in range(start_step, max_steps):
        factor = lr_factor(step_index, max_steps, args.warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * factor
        lr_now = float(optimizer.param_groups[0]["lr"])
        aux_lr_now = float(optimizer.param_groups[1]["lr"])

        microbatches = []
        step_examples = 0
        step_input_tokens = 0
        step_assistant_tokens = 0
        for _ in range(args.grad_accum):
            examples = loader.next_microbatch()
            x, y, _ = collate(examples)
            microbatches.append((x.to(device), y.to(device)))
            step_examples += len(examples)
            step_input_tokens += sum(len(example["input_ids"]) - 1 for example in examples)
            step_assistant_tokens += sum(
                sum(example["loss_mask"][1:]) for example in examples
            )

        stats = run_optimizer_step(
            model,
            optimizer,
            scaler,
            microbatches,
            grad_clip=args.grad_clip,
            device=device,
            dtype=dtype,
        )
        completed = step_index + 1
        if int(stats["supervised_tokens"]) != step_assistant_tokens:
            raise RuntimeError(
                "Supervised-token accounting mismatch: "
                f"{stats['supervised_tokens']} vs {step_assistant_tokens}"
            )
        counters["train_tokens"] += step_input_tokens
        counters["assistant_tokens"] += step_assistant_tokens
        counters["examples"] += step_examples
        recent_step_loss = float(stats["loss"])
        window_examples += step_examples
        window_input_tokens += step_input_tokens
        window_assistant_tokens += step_assistant_tokens
        window_loss_sum += recent_step_loss * int(stats["supervised_tokens"])
        window_supervised += int(stats["supervised_tokens"])

        is_final = completed == max_steps
        do_eval = is_final or (
            args.eval_interval > 0 and completed % args.eval_interval == 0
        )
        if do_eval:
            evaluation = evaluate_dataset(
                model,
                eval_encoded,
                batch_size=args.eval_batch_size,
                device=device,
                dtype=dtype,
            )
            last_val_loss = float(evaluation["ce"])
            last_val_step = completed
            improved = best_val_loss is None or last_val_loss < best_val_loss
            if improved:
                best_val_loss = last_val_loss
                best_schedule = schedule_for(completed, last_val_loss, last_val_step)
                save_generation_checkpoint(
                    args.out_dir / "best_dev.pt",
                    model,
                    step=completed,
                    schedule=best_schedule,
                    args=args,
                    val_loss=last_val_loss,
                )
            print(f"  eval completed step {completed:,}: "
                  f"assistant CE {last_val_loss:.5f} | "
                  f"ppl {evaluation['perplexity']:.2f} | "
                  f"{evaluation['supervised_tokens']:,} supervised tokens"
                  + (" | new best" if improved else ""))
            log_metrics(
                args.out_dir, "eval",
                step=completed,
                ce=last_val_loss,
                perplexity=evaluation["perplexity"],
                supervised_tokens=evaluation["supervised_tokens"],
                nonpadding_input_tokens=evaluation["nonpadding_input_tokens"],
                examples=evaluation["examples"],
                best_val_loss=best_val_loss,
                improved=improved,
            )

        if (args.log_interval > 0 and completed % args.log_interval == 0) or is_final:
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - window_start
            if device.type == "cuda":
                peak_allocated_gib = max(
                    peak_allocated_gib,
                    torch.cuda.max_memory_allocated() / 2**30,
                )
                peak_reserved_gib = max(
                    peak_reserved_gib,
                    torch.cuda.max_memory_reserved() / 2**30,
                )
                memory = (
                    f" | peak {peak_allocated_gib:.2f} GiB allocated / "
                    f"{peak_reserved_gib:.2f} GiB reserved"
                )
                torch.cuda.reset_peak_memory_stats()
            else:
                memory = ""
            window_loss = window_loss_sum / max(1, window_supervised)
            examples_per_second = window_examples / max(elapsed, 1e-9)
            input_tokens_per_second = window_input_tokens / max(elapsed, 1e-9)
            assistant_tokens_per_second = window_assistant_tokens / max(elapsed, 1e-9)
            print(
                f"step {completed:6d}/{max_steps} | loss {window_loss:.4f} | "
                f"lr {aux_lr_now:.2e} | muon {lr_now:.2e} | "
                f"grad {stats['grad_norm']:.2f} | "
                f"{examples_per_second:,.1f} ex/s | "
                f"{input_tokens_per_second:,.0f} in-tok/s | "
                f"{assistant_tokens_per_second:,.0f} asst-tok/s{memory}"
            )
            log_metrics(
                args.out_dir, "train",
                step=completed,
                loss=window_loss,
                lr=aux_lr_now,
                muon_lr=lr_now,
                grad_norm=stats["grad_norm"],
                examples_per_second=examples_per_second,
                input_tokens_per_second=input_tokens_per_second,
                assistant_tokens_per_second=assistant_tokens_per_second,
                examples=window_examples,
                nonpadding_input_tokens=window_input_tokens,
                assistant_tokens=window_assistant_tokens,
                supervised_tokens=window_supervised,
                cumulative_train_tokens=counters["train_tokens"],
                cumulative_assistant_tokens=counters["assistant_tokens"],
                peak_allocated_gib=peak_allocated_gib,
                peak_reserved_gib=peak_reserved_gib,
            )
            window_examples = 0
            window_input_tokens = 0
            window_assistant_tokens = 0
            window_loss_sum = 0.0
            window_supervised = 0
            window_start = time.perf_counter()

        do_save = is_final or (
            args.save_interval > 0 and completed % args.save_interval == 0
        )
        if do_save:
            loader_state = loader.state_dict()
            current_schedule = schedule_for(completed, last_val_loss, last_val_step)
            save_generation_checkpoint(
                args.out_dir / "last.pt",
                model,
                step=completed,
                schedule=current_schedule,
                args=args,
                val_loss=last_val_loss,
            )
            save_full_state(
                args.out_dir / "last_state.pt",
                model,
                optimizer,
                scaler,
                step=completed,
                schedule=current_schedule,
                args=args,
                loader_state=loader_state,
                counters=counters,
                val_loss=last_val_loss,
                best_val_loss=best_val_loss,
            )
            log_metrics(
                args.out_dir, "checkpoint",
                step=completed,
                path=str(args.out_dir / "last.pt"),
                state_path=str(args.out_dir / "last_state.pt"),
                val_loss=last_val_loss,
                val_loss_step=last_val_step,
                sft_train_tokens=counters["train_tokens"],
                sft_assistant_tokens=counters["assistant_tokens"],
            )

    elapsed = time.perf_counter() - run_start
    print(
        f"completed {max_steps - start_step:,} SFT updates this segment; "
        f"total {counters['train_tokens']:,} non-padding input tokens and "
        f"{counters['assistant_tokens']:,} assistant targets; "
        f"last loss {recent_step_loss:.4f}"
    )
    print(f"best dev assistant CE: {best_val_loss:.5f}"
          if best_val_loss is not None else "best dev assistant CE: not evaluated")
    print(f"saved {args.out_dir / 'best_dev.pt'} and {args.out_dir / 'last.pt'}")
    print(f"saved full resume state: {args.out_dir / 'last_state.pt'}")
    log_metrics(
        args.out_dir, "complete",
        step=max_steps,
        sft_train_tokens=counters["train_tokens"],
        sft_assistant_tokens=counters["assistant_tokens"],
        sft_examples=counters["examples"],
        best_val_loss=best_val_loss,
        last_val_loss=last_val_loss,
        segment_elapsed_seconds=elapsed,
        checkpoint=str(args.out_dir / "last.pt"),
    )


if __name__ == "__main__":
    main()
