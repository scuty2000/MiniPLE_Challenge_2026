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

By default a run consumes one shuffled epoch.  ``--epochs N`` (when
``--max-steps`` is 0) explicitly repeats the shuffled training split N times;
``--max-steps`` can also be set above one epoch.  Each epoch has the same
number of optimizer updates, and the final update of an epoch may be short
(fewer than ``grad_accum`` microbatches and/or a smaller last microbatch).  The
schedule records ``epochs_completed`` and ``repeated_examples`` so repeated
exposures are never disguised as fresh data.  ``--early-stop-patience`` stops
after consecutive dev evaluations without a CE improvement; the best dev
checkpoint is still selected on dev CE.

Checkpoints:

* ``best_dev.pt`` / ``last.pt`` are generation/eval-ready: ``model``,
  ``model_config``, ``step`` (count of completed SFT updates, including 0), and
  a ``schedule`` with lineage, resolved backends, provenance, epoch/exposure
  accounting, and token counts.
* ``last_state.pt`` is the separate full-state file used by ``--resume``.  It
  also contains the optimizer, GradScaler, loader position, counters, and RNG
  states.  It is not needed for generation.

Only development/eval splits may be used for decisions.  The exact split names
``test``, ``test_alfa``, and ``test_nl2bash`` are rejected.
"""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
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
KNOWN_50B_SHA256 = "957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898"
SFT_CHECKPOINT_FORMAT = "miniple_sft_checkpoint_v1"
SFT_STATE_FORMAT = "miniple_sft_full_state_v1"
TEST_SPLIT_NAMES = frozenset({"test", "test_alfa", "test_nl2bash"})
PROVENANCE_SOURCES = (
    "train_sft.py",
    "model.py",
    "muon.py",
    "data_pipeline/chat.py",
)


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
    parser.add_argument("--allow-unverified-base", action="store_true",
                        help="Accept a base checkpoint whose SHA256 is not the known 50B reference "
                             "(lineage is still recorded and checked on resume)")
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
    parser.add_argument("--weight-decay", type=float, default=0.1,
                        help="Decoupled weight decay for Muon hidden matrices only; "
                             "embeddings, norms, and other auxiliary parameters use wd=0")
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--muon-ns-steps", type=int, default=5)
    parser.add_argument("--warmup-steps", type=int, default=50,
                        help="Linear warmup updates; 0 disables warmup")
    parser.add_argument("--max-steps", type=int, default=0,
                        help="Optimizer updates; 0 means --epochs passes over the shuffled split. "
                             "A positive value is an explicit update budget and may exceed one epoch.")
    parser.add_argument("--epochs", type=int, default=1,
                        help="Number of passes used when --max-steps is 0; >1 repeats examples explicitly")
    parser.add_argument("--lr-cycle", choices=["total", "epoch"], default="total",
                        help="Linear decay over the total horizon (total) or repeat the "
                             "one-epoch warmup/decay profile each epoch (epoch)")
    parser.add_argument("--lr-cycle-peak-decay", type=float, default=1.0,
                        help="For --lr-cycle epoch, multiply each later epoch's peak LR "
                             "by this factor (e.g. 0.25)")
    parser.add_argument("--eval-at-epoch-end", action="store_true",
                        help="Evaluate at every epoch boundary in addition to --eval-interval")
    parser.add_argument("--early-stop-patience", type=int, default=0,
                        help="Stop after this many consecutive evals without a CE improvement; "
                             "0 disables early stopping")
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0,
                        help="Minimum dev-CE improvement that resets early-stop patience")
    parser.add_argument("--wandb-project", default=None,
                        help="Weights & Biases project; empty disables W&B logging")
    parser.add_argument("--wandb-entity", default=None,
                        help="W&B entity/team; default is the logged-in user")
    parser.add_argument("--wandb-run-name", default=None,
                        help="W&B run name; default is the output directory basename")
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"],
                        default="online",
                        help="W&B mode; disabled turns logging off even if a project is set")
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
                        help="Autocast compute dtype; parameters and optimizer remain FP32. "
                             "FP16 is rejected for now (use bf16 or fp32); auto picks bf16 on "
                             "CUDA GPUs that support it")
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
    if spec == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(spec)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def cuda_device_index(device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def cuda_bf16_supported(device) -> bool:
    """Check BF16 for the requested device, not whichever CUDA device is current."""
    if not torch.cuda.is_available():
        return False
    try:
        major, _ = torch.cuda.get_device_capability(cuda_device_index(device))
        return major >= 8
    except Exception:  # pragma: no cover - defensive for unusual CUDA builds
        return False


def choose_dtype(spec: str, device):
    if spec == "bf16":
        return torch.bfloat16
    if spec == "fp16":
        return torch.float16
    if spec == "fp32":
        return torch.float32
    if device.type == "cuda":
        return torch.bfloat16 if cuda_bf16_supported(device) else torch.float32
    return torch.float32


def _flash_attention_available() -> bool:
    try:
        import attention_sinks
        return bool(getattr(attention_sinks, "FLASH_ATTN_AVAILABLE", False))
    except ImportError:  # pragma: no cover
        return False


def _liger_available() -> bool:
    try:
        import model as model_module
        return bool(getattr(model_module, "_LIGER_AVAILABLE", False))
    except ImportError:  # pragma: no cover
        return False


def resolve_backends(cfg, device, dtype) -> dict[str, Any]:
    """Resolve ``auto`` backends exactly as the model will execute them.

    The resolved values are recorded in checkpoints so a resume cannot silently
    switch kernels or precision paths.
    """
    requested_attn = cfg.attn_backend
    flash_ok = (
        _flash_attention_available()
        and device.type == "cuda"
        and dtype in {torch.float16, torch.bfloat16}
    )
    if requested_attn == "flash":
        if not flash_ok:
            raise ValueError(
                "--attn flash requires CUDA, BF16/FP16 autocast, and flash-attn"
            )
        attn_backend = "flash"
    elif requested_attn == "sdpa":
        attn_backend = "sdpa"
    elif requested_attn == "auto":
        attn_backend = "flash" if flash_ok else "sdpa"
    else:  # pragma: no cover - MiniPLEConfig validates this
        raise ValueError(f"Unknown attention backend {requested_attn!r}")

    requested_loss = cfg.loss_backend
    liger_ok = _liger_available() and device.type == "cuda"
    torch_ok = MiniPLE._torch_memory_efficient_ce_available()
    if requested_loss == "liger":
        if not liger_ok:
            raise ValueError("--loss-backend liger requires CUDA and the Liger Kernel")
        loss_backend = "liger"
    elif requested_loss == "torch":
        if not torch_ok:
            raise ValueError(
                "--loss-backend torch requires PyTorch's memory-efficient "
                "linear_cross_entropy API; use --loss-backend chunked instead"
            )
        loss_backend = "torch"
    elif requested_loss == "chunked":
        loss_backend = "chunked"
    elif requested_loss == "auto":
        loss_backend = "liger" if liger_ok else "torch" if torch_ok else "chunked"
    else:  # pragma: no cover - MiniPLEConfig validates this
        raise ValueError(f"Unknown loss backend {requested_loss!r}")

    cfg.attn_backend = attn_backend
    cfg.loss_backend = loss_backend
    return {
        "attn_backend": attn_backend,
        "loss_backend": loss_backend,
        "gradient_checkpointing": bool(cfg.gradient_checkpointing),
        "ce_chunk_size": int(cfg.ce_chunk_size),
        "dtype": str(dtype),
        "device_type": device.type,
    }


def _git_state(root: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True, text=True, check=False,
            ).stdout.strip()
        except OSError:  # pragma: no cover
            return ""

    return {
        "commit": run("rev-parse", "HEAD") or None,
        "dirty": bool(run("status", "--porcelain")),
    }


def _package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _gpu_provenance(device) -> dict[str, Any] | None:
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    index = cuda_device_index(device)
    properties = torch.cuda.get_device_properties(index)
    driver = None
    try:
        driver = subprocess.run(
            ["nvidia-smi", f"--id={index}", "--query-gpu=driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, check=False, timeout=10,
        ).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):  # pragma: no cover
        driver = None
    return {
        "name": properties.name,
        "uuid": str(getattr(properties, "uuid", "") or "") or None,
        "driver": driver,
        "capability": f"{properties.major}.{properties.minor}",
        "total_memory_bytes": int(properties.total_memory),
    }


def build_provenance(*, device, dtype, backends: dict[str, Any],
                     template_instruction: str | None = None) -> dict[str, Any]:
    """Source, template, environment, and hardware block stored with every run."""
    root = Path(__file__).resolve().parent
    try:
        from eval_nl2bash.common import template_provenance
        template = dict(template_provenance())
    except Exception:  # pragma: no cover - keep training importable without eval deps
        template = {"worktree": None}
    template["instruction"] = template_instruction
    return {
        "git": _git_state(root),
        "source_sha256": {
            name: (sha256_file(root / name) if (root / name).exists() else None)
            for name in PROVENANCE_SOURCES
        },
        "chat_template": template,
        "backends": dict(backends),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "flash_attn": _package_version("flash-attn"),
            "liger_kernel": _package_version("liger-kernel"),
            "gpu": _gpu_provenance(device),
            "threads": {
                "torch": torch.get_num_threads(),
                "torch_interop": torch.get_num_interop_threads(),
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            },
            "dtype": str(dtype),
        },
    }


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


def lr_factor_for_step(
    step: int,
    max_steps: int,
    one_epoch_steps: int,
    warmup_steps: int,
    cycle: str,
    peak_decay: float = 1.0,
) -> float:
    """LR factor for total-horizon or per-epoch linear decay.

    ``epoch`` repeats the one-epoch warmup/decay profile, so the first epoch
    is identical to a one-epoch run and later epochs get a warm restart.
    ``peak_decay`` scales the peak of each later epoch (0.25 = quarter peak).
    """
    if cycle == "total":
        return lr_factor(step, max_steps, warmup_steps)
    if cycle == "epoch":
        if one_epoch_steps <= 0:
            raise ValueError("one_epoch_steps must be positive for epoch LR cycling")
        if not 0 < peak_decay <= 1:
            raise ValueError("peak_decay must be in (0, 1]")
        epoch = step // one_epoch_steps
        scale = peak_decay**epoch
        return scale * lr_factor(step % one_epoch_steps, one_epoch_steps, warmup_steps)
    raise ValueError(f"Unknown LR cycle {cycle!r}")


def should_evaluate(
    completed: int,
    *,
    eval_interval: int,
    epoch_finished: bool,
    is_final: bool,
    eval_at_epoch_end: bool,
) -> bool:
    """Whether an eval should run after ``completed`` updates."""
    return (
        is_final
        or (eval_interval > 0 and completed % eval_interval == 0)
        or (eval_at_epoch_end and epoch_finished)
    )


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


def _path_independent(value: Any) -> Any:
    """Drop host directories while preserving file names and corpus statistics."""
    if isinstance(value, dict):
        return {
            key: _path_independent(item)
            for key, item in value.items()
            if key not in {"out_dir", "raw_dir"}
        }
    if isinstance(value, list):
        return [_path_independent(item) for item in value]
    if isinstance(value, str) and os.path.isabs(value):
        return os.path.basename(value)
    return value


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
        # split_manifest.json records an absolute out_dir from preparation.
        # Hash its path-independent content so the same corpus resumes at a new host path.
        try:
            split_payload = json.loads(split_manifest.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            split_payload = {"unreadable": sha256_file(split_manifest)}
        canonical_split = json.dumps(
            _path_independent(split_payload), sort_keys=True, separators=(",", ":"),
        )
        manifest["split_manifest_content_sha256"] = hashlib.sha256(
            canonical_split.encode("utf-8")
        ).hexdigest()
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
    microbatches: Sequence[tuple[Any, ...]],
    *,
    grad_clip: float,
    device,
    dtype,
) -> dict[str, float | int]:
    """One token-weighted accumulated update using prebuilt microbatches.

    Each item is ``(x, y)`` or ``(x, y, loss_mask)``.  When a mask is supplied,
    it must equal ``(y != -1)``; the trainer passes it so the serialized mask
    contract is checked on the actual training path.
    """
    prepared: list[tuple[Any, Any]] = []
    for batch in microbatches:
        if len(batch) == 2:
            x, y = batch
        elif len(batch) == 3:
            x, y, mask = batch
            if not torch.equal(mask, y != IGNORE_INDEX):
                raise RuntimeError("Training loss mask does not equal (labels != -1)")
        else:
            raise ValueError("Microbatches must be (x, y) or (x, y, mask) tuples")
        prepared.append((x, y))
    counts = [int((y != IGNORE_INDEX).sum()) for _, y in prepared]
    total_supervised = sum(counts)
    if total_supervised <= 0:
        raise ValueError("Optimizer step has no supervised assistant tokens")

    step_loss = None
    for (x, y), count in zip(prepared, counts):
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
    if not math.isfinite(ce):
        raise FloatingPointError(f"Non-finite development CE: {ce!r}")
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

    @property
    def epoch_finished(self) -> bool:
        return self.cursor >= len(self.examples)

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


def epoch_updates(examples: int, micro_batch: int, grad_accum: int) -> int:
    """Optimizer updates needed to consume one epoch without repeating data."""
    if examples <= 0 or micro_batch <= 0 or grad_accum <= 0:
        raise ValueError("examples, micro_batch, and grad_accum must be positive")
    per_step = micro_batch * grad_accum
    return max(1, math.ceil(examples / per_step))


def resolve_max_steps(requested: int, examples: int, micro_batch: int,
                      grad_accum: int, epochs: int = 1) -> int:
    """Resolve an explicit update budget; zero means ``epochs`` full passes."""
    if requested < 0:
        raise ValueError("--max-steps must be nonnegative")
    if epochs < 1:
        raise ValueError("--epochs must be positive")
    one_epoch = epoch_updates(examples, micro_batch, grad_accum)
    if requested == 0:
        return one_epoch * epochs
    return requested


def early_stop_decision(
    best_val_loss: float | None,
    current_val_loss: float,
    bad_evals: int,
    *,
    min_delta: float,
    patience: int,
) -> tuple[bool, int, bool]:
    """Return (improved, new_bad_evals, should_stop).

    ``patience=0`` disables stopping.  The first evaluation is always an
    improvement; a change must be strictly larger than ``min_delta`` to reset
    the counter.
    """
    if best_val_loss is None or current_val_loss < best_val_loss - min_delta:
        return True, 0, False
    bad_evals += 1
    return False, bad_evals, patience > 0 and bad_evals >= patience


def next_accumulation(loader: ShuffleLoader, grad_accum: int):
    """Collect up to ``grad_accum`` microbatches without crossing an epoch.

    Returns ``(examples_per_microbatch, epoch_finished)``.  The final update of
    an epoch may contain fewer than ``grad_accum`` microbatches and its last
    microbatch may be shorter than ``micro_batch``.
    """
    if grad_accum <= 0:
        raise ValueError("grad_accum must be positive")
    microbatches: list[list[dict[str, list[int]]]] = []
    epoch_finished = False
    while len(microbatches) < grad_accum:
        microbatches.append(loader.next_microbatch())
        if loader.epoch_finished:
            epoch_finished = True
            break
    return microbatches, epoch_finished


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
    epochs_completed: int = 0,
    repeated_examples: int = 0,
    train_split_examples: int | None = None,
    base_step: int | None = None,
    base_declared_total_tokens: int | None = None,
    inherited_training_tokens: int | None = INHERITED_TRAINING_TOKENS,
    requested_max_steps: int | None = None,
    early_stopped: bool = False,
    best_step: int | None = None,
    stop_step: int | None = None,
    bad_evals: int = 0,
    wandb: dict[str, Any] | None = None,
    backends: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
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
        "step_semantics": "completed SFT optimizer updates (0-based count)",
        "base_checkpoint": str(args.base_checkpoint),
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "base_step": None if base_step is None else int(base_step),
        "base_declared_total_tokens": (
            None if base_declared_total_tokens is None
            else int(base_declared_total_tokens)
        ),
        "inherited_training_tokens": (
            None if inherited_training_tokens is None
            else int(inherited_training_tokens)
        ),
        "sft_train_tokens": int(train_tokens),
        "sft_assistant_tokens": int(assistant_tokens),
        "sft_examples": int(examples),
        "train_examples": int(examples),
        "epochs_completed": int(epochs_completed),
        "repeated_examples": int(repeated_examples),
        "train_split_examples": (
            None if train_split_examples is None else int(train_split_examples)
        ),
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "train_split": args.train_split,
        "eval_split": args.eval_split,
        "micro_batch": args.micro_batch,
        "grad_accum": args.grad_accum,
        "max_seq_len": args.max_seq_len,
        "max_steps": int(max_steps),
        "requested_max_steps": (
            int(args.max_steps) if requested_max_steps is None
            else int(requested_max_steps)
        ),
        "requested_epochs": int(args.epochs),
        "lr_cycle": args.lr_cycle,
        "lr_cycle_peak_decay": float(args.lr_cycle_peak_decay),
        "eval_at_epoch_end": bool(args.eval_at_epoch_end),
        "eval_interval": int(args.eval_interval),
        "eval_batch_size": int(args.eval_batch_size),
        "bad_evals": int(bad_evals),
        "early_stop_patience": int(args.early_stop_patience),
        "early_stop_min_delta": float(args.early_stop_min_delta),
        "early_stopped": bool(early_stopped),
        "best_step": None if best_step is None else int(best_step),
        "stop_step": None if stop_step is None else int(stop_step),
        "warmup_steps": args.warmup_steps,
        "lr": args.lr,
        "muon_lr": args.muon_lr,
        "weight_decay": args.weight_decay,
        "weight_decay_scope": "Muon hidden-matrix group only; AdamW group wd=0",
        "beta1": args.beta1,
        "beta2": args.beta2,
        "muon_momentum": args.muon_momentum,
        "muon_ns_steps": args.muon_ns_steps,
        "grad_clip": args.grad_clip,
        "seed": args.seed,
        "dtype": str(dtype),
        "too_long": args.too_long,
        "backends": dict(backends or {}),
        "provenance": dict(provenance or {}),
        "val_loss": None if val_loss is None else float(val_loss),
        "val_loss_step": None if val_loss_step is None else int(val_loss_step),
        "wandb": dict(wandb) if wandb else None,
        "args": args_dict,
    }


def validate_base_checkpoint(
    base_state: dict[str, Any],
    *,
    path: Path,
    sha256: str,
    allow_unverified: bool,
) -> dict[str, Any]:
    """Reject SFT states, unfinished bases, and undeclared lineage."""
    if not isinstance(base_state, dict) or "model" not in base_state \
            or "model_config" not in base_state:
        raise ValueError(f"{path} is not a readable MiniPLE full checkpoint")
    if base_state.get("format") in {SFT_CHECKPOINT_FORMAT, SFT_STATE_FORMAT}:
        raise ValueError(
            f"{path} is an SFT checkpoint; --base-checkpoint must be the "
            "pretrained model that starts the new SFT stage"
        )

    schedule = base_state.get("schedule") or {}
    if not isinstance(schedule, dict):
        schedule = {}
    base_step = base_state.get("step")
    total_steps = schedule.get("total_steps")
    declared_total = schedule.get("total_scheduled_tokens")
    verified = sha256 == KNOWN_50B_SHA256

    if verified:
        if declared_total is None:
            raise ValueError(
                "The known 50B base checkpoint must declare schedule.total_scheduled_tokens"
            )
        if int(declared_total) != INHERITED_TRAINING_TOKENS:
            raise ValueError(
                f"Base checkpoint declares {int(declared_total):,} pretraining tokens; "
                f"Track E expects the supplied 50B checkpoint "
                f"({INHERITED_TRAINING_TOKENS:,})."
            )
        if base_step is None or total_steps is None:
            raise ValueError(
                "The known 50B base checkpoint must record its completed step and total_steps"
            )
    elif not allow_unverified:
        raise ValueError(
            f"Base checkpoint SHA256 {sha256} is not the known 50B reference "
            f"{KNOWN_50B_SHA256}. Pass --allow-unverified-base only if you have "
            "verified the checkpoint yourself."
        )

    if base_step is not None and total_steps is not None \
            and int(base_step) + 1 != int(total_steps):
        raise ValueError(
            f"Base checkpoint is not complete: step={int(base_step):,}, "
            f"total_steps={int(total_steps):,}"
        )
    if verified and (base_step is None or total_steps is None):  # pragma: no cover
        raise ValueError("Verified 50B base lacks completion metadata")

    inherited = int(declared_total) if declared_total is not None else None
    return {
        "base_checkpoint_sha256": sha256,
        "base_step": None if base_step is None else int(base_step),
        "base_total_steps": None if total_steps is None else int(total_steps),
        "base_declared_total_tokens": (
            None if declared_total is None else int(declared_total)
        ),
        "base_verified_50b": bool(verified),
        "inherited_training_tokens": inherited,
    }


def load_base_model(base_state: dict[str, Any], cfg, device):
    """Build the SFT model from base weights only; optimizer/RNG are ignored."""
    model_state, prefix_stripped = _strip_compile_prefix(base_state["model"])
    model = MiniPLE(cfg)
    model.load_state_dict(model_state, strict=True)
    model.to(device)
    # Do not retain ~0.6 GB of CPU master tensors after the strict load.
    del model_state
    return model, prefix_stripped


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def write_dataset_manifest(path: Path, payload: dict[str, Any]) -> None:
    """Replace the manifest only after validation, keeping a ``.prev`` copy."""
    if path.exists():
        os.replace(path, path.with_name(path.name + ".prev"))
    _atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def check_fresh_out_dir(out_dir: Path) -> None:
    markers = (
        "metrics.jsonl", "best_dev.pt", "last.pt", "last_state.pt",
        "dataset_manifest.json", "run_config.json",
    )
    existing = [name for name in markers if (out_dir / name).exists()]
    if existing:
        raise ValueError(
            f"Output directory {out_dir} already contains {existing}. Use a fresh "
            "directory or --resume runs/<name>/last_state.pt."
        )


class RunLock:
    """Non-blocking POSIX lock held for the lifetime of a direct trainer run."""

    def __init__(self, fd: int):
        self.fd: int | None = fd

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def __del__(self):  # pragma: no cover - best-effort cleanup on exceptions
        self.close()


def acquire_run_lock(out_dir: Path):
    """Hold a non-blocking direct-trainer lock (the launcher also uses job.lock)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:  # pragma: no cover - non-POSIX
        return None
    fd = os.open(out_dir / ".train_sft.lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        raise ValueError(f"Another SFT process owns {out_dir}") from exc
    return RunLock(fd)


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
    best_step: int | None = None,
    bad_evals: int = 0,
    early_stopped: bool = False,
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
        "best_step": None if best_step is None else int(best_step),
        "bad_evals": int(bad_evals),
        "early_stopped": bool(early_stopped),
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
    expected: dict[str, Any] | None = None,
    inherited_training_tokens: int | None = INHERITED_TRAINING_TOKENS,
) -> None:
    """Reject a resume that would silently change the SFT experiment."""
    required = (
        "tokens_per_step", "base_checkpoint_sha256", "inherited_training_tokens",
        "sft_train_tokens", "sft_assistant_tokens", "sft_examples",
        "train_examples", "epochs_completed", "repeated_examples",
        "dataset_manifest_sha256", "args", "val_loss", "backends",
    )
    missing = [key for key in required if key not in saved_schedule]
    if missing:
        raise ValueError(f"Resume schedule is missing keys: {missing}")
    checks = {
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "inherited_training_tokens": inherited_training_tokens,
    }
    for key, value in (expected or {}).items():
        checks[key] = value
    for key, value in checks.items():
        if saved_schedule.get(key) != value:
            raise ValueError(
                f"Resume mismatch for {key}: checkpoint={saved_schedule.get(key)!r}, "
                f"current={value!r}. Use the original base checkpoint, data, backend, "
                "and training geometry/schedule."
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
    backends: dict[str, Any] | None = None,
    inherited_training_tokens: int | None = INHERITED_TRAINING_TOKENS,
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
    expected = {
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
    }
    # These keys were added with multi-epoch support; old one-epoch states stay
    # resumable because max_steps already pins their schedule.
    if "requested_epochs" in saved_schedule:
        expected["requested_epochs"] = args.epochs
        expected["early_stop_patience"] = args.early_stop_patience
        expected["early_stop_min_delta"] = args.early_stop_min_delta
    for key, value in (
        ("lr_cycle", args.lr_cycle),
        ("lr_cycle_peak_decay", args.lr_cycle_peak_decay),
        ("eval_at_epoch_end", args.eval_at_epoch_end),
        ("eval_interval", args.eval_interval),
        ("eval_batch_size", args.eval_batch_size),
    ):
        if key in saved_schedule:
            expected[key] = value
    if backends is not None:
        expected["backends"] = dict(backends)
    check_resume_metadata(
        saved_schedule,
        base_checkpoint_sha256=base_checkpoint_sha256,
        dataset_manifest_sha256=dataset_manifest_sha256,
        expected=expected,
        inherited_training_tokens=inherited_training_tokens,
    )

    saved_cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
    architecture_fields = (
        "architecture_version", "vocab_size", "max_seq_len", "n_layers",
        "d_model", "d_ff", "n_heads", "n_kv_heads", "head_dim", "local_window",
        "attention_pattern", "global_nope", "ple_dim", "dropout", "rope_base",
        "rms_eps", "attn_backend", "loss_backend", "gradient_checkpointing",
        "ce_chunk_size",
    )
    current_cfg = asdict(model.cfg)
    saved_cfg_dict = asdict(saved_cfg)
    for field in architecture_fields:
        if saved_cfg_dict[field] != current_cfg[field]:
            raise ValueError(
                f"Resume architecture/backend mismatch for {field}: "
                f"checkpoint={saved_cfg_dict[field]!r}, current={current_cfg[field]!r}"
            )

    model_state, _ = _strip_compile_prefix(state["model"])
    model.load_state_dict(model_state, strict=True)
    del model_state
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
    for key in ("train_tokens", "assistant_tokens", "examples", "train_examples",
                "epochs_completed", "repeated_examples"):
        if key not in counters:
            raise ValueError(f"Resume counters are missing {key!r}")
    for schedule_key, counter_key in (
        ("sft_train_tokens", "train_tokens"),
        ("sft_assistant_tokens", "assistant_tokens"),
        ("sft_examples", "examples"),
        ("train_examples", "train_examples"),
        ("epochs_completed", "epochs_completed"),
        ("repeated_examples", "repeated_examples"),
    ):
        if int(saved_schedule[schedule_key]) != counters[counter_key]:
            raise ValueError(
                f"Resume schedule/counter mismatch for {schedule_key}"
            )
    saved_val_loss = saved_schedule.get("val_loss")
    checkpoint_val_loss = state["val_loss"]
    if (saved_val_loss is None) != (checkpoint_val_loss is None):
        raise ValueError("Resume schedule/state mismatch for val_loss")
    if saved_val_loss is not None and float(saved_val_loss) != float(checkpoint_val_loss):
        raise ValueError("Resume schedule/state mismatch for val_loss")
    saved_val_step = saved_schedule.get("val_loss_step")
    if saved_val_step is not None and int(saved_val_step) > step:
        raise ValueError("Resume schedule has a val_loss_step beyond the saved step")

    result = {
        "step": step,
        "loader": state["loader"],
        "counters": counters,
        "val_loss": state["val_loss"],
        "val_loss_step": saved_schedule.get("val_loss_step"),
        "best_val_loss": state["best_val_loss"],
        "best_step": state.get("best_step"),
        "bad_evals": int(state.get("bad_evals", 0) or 0),
        "early_stopped": bool(state.get("early_stopped", False)),
    }
    del state
    return result


# --------------------------------------------------------------------- main


def split_name(value: str) -> str:
    """Normalize a split name, rejecting path aliases like ./test_alfa.jsonl."""
    name = Path(str(value)).name
    if name.endswith(".jsonl"):
        name = name[:-6]
    return name.strip().lower()


def verify_split_hash(path: Path, split: str) -> None:
    """Refuse a split whose bytes differ from the published evaluation hash."""
    from eval_nl2bash.data_splits import EXPECTED_SHA256

    expected = EXPECTED_SHA256.get(split)
    if expected is None:
        return
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(
            f"Split {split!r} at {path} has SHA256 {actual}; expected {expected} "
            "(published hash mismatch)"
        )


def _validate_args(args: argparse.Namespace) -> None:
    for name in ("micro_batch", "grad_accum", "eval_batch_size", "max_steps",
                 "warmup_steps", "eval_interval", "save_interval", "log_interval",
                 "max_seq_len", "muon_ns_steps", "early_stop_patience"):
        value = getattr(args, name)
        if value < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be nonnegative")
    for name in ("micro_batch", "grad_accum", "eval_batch_size", "max_seq_len",
                 "muon_ns_steps", "epochs"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    for name in ("lr", "muon_lr", "grad_clip"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.weight_decay < 0:
        raise ValueError("--weight-decay must be nonnegative")
    if args.early_stop_min_delta < 0:
        raise ValueError("--early-stop-min-delta must be nonnegative")
    if args.lr_cycle not in {"total", "epoch"}:
        raise ValueError("--lr-cycle must be 'total' or 'epoch'")
    if not 0 < args.lr_cycle_peak_decay <= 1:
        raise ValueError("--lr-cycle-peak-decay must be in (0, 1]")
    if args.early_stop_patience > 0 and args.eval_interval <= 0:
        raise ValueError("--early-stop-patience requires a positive --eval-interval")
    if not 0 <= args.muon_momentum < 1:
        raise ValueError("--muon-momentum must be in [0, 1)")
    for name in ("train_split", "eval_split"):
        split = split_name(getattr(args, name))
        if split in TEST_SPLIT_NAMES:
            raise ValueError(
                f"--{name.replace('_', '-')} {getattr(args, name)!r} is a test split. "
                "Use dev/eval-val for SFT decisions; the test split is final-report only."
            )
    if args.train_split == args.eval_split:
        raise ValueError("Training and evaluation splits must differ")


def _wandb_enabled(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "wandb_project", None)) and (
        getattr(args, "wandb_mode", "disabled") != "disabled"
    )


def _wandb_metrics(event: str, values: dict[str, Any]) -> dict[str, float | int | bool]:
    """Flatten the numeric part of a metrics event for W&B."""
    payload: dict[str, float | int | bool] = {f"event/{event}": 1}
    for key, value in values.items():
        if key == "step":
            continue
        if isinstance(value, bool) or isinstance(value, (int, float)):
            payload[f"{event}/{key}"] = value
    return payload


def init_wandb(
    args: argparse.Namespace,
    config: dict[str, Any],
) -> tuple[Any, dict[str, Any] | None]:
    """Initialise W&B when a project is configured; otherwise return (None, None)."""
    if not _wandb_enabled(args):
        return None, None
    try:
        import wandb
    except ImportError:  # pragma: no cover - reported by the environment
        print(
            "W&B logging requested but the 'wandb' package is not installed; "
            "continuing without W&B."
        )
        return None, None
    project = str(args.wandb_project)
    entity = getattr(args, "wandb_entity", None) or None
    name = getattr(args, "wandb_run_name", None) or args.out_dir.name
    mode = getattr(args, "wandb_mode", "online")
    try:
        run = wandb.init(
            project=project,
            entity=entity,
            name=name,
            mode=mode,
            dir=str(args.out_dir),
            config=config,
            reinit="finish_previous",
        )
    except Exception as exc:  # pragma: no cover - network/auth dependent
        print(
            f"W&B init failed for project {project!r}: {type(exc).__name__}: {exc}; "
            "continuing without W&B."
        )
        return None, None
    info = {
        "project": project,
        "entity": entity,
        "run_id": getattr(run, "id", None),
        "run_name": getattr(run, "name", name),
        "url": getattr(run, "url", None),
        "mode": mode,
    }
    if info["url"]:
        print(f"W&B run: {info['url']}")
    return run, info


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
    _run_lock = acquire_run_lock(args.out_dir)
    if args.resume is None:
        check_fresh_out_dir(args.out_dir)
    device = choose_device(args.device)
    if device.type == "cuda":
        # Make every device query/monitor below use the requested GPU.
        torch.cuda.set_device(device)
    dtype = choose_dtype(args.dtype, device)
    if dtype == torch.float16:
        raise ValueError(
            "--dtype fp16 is not supported yet; use bf16 (recommended) or fp32"
        )
    if device.type == "cpu" and dtype != torch.float32:
        raise ValueError("CPU SFT supports --dtype auto or fp32")
    seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(f"device: {device}; autocast dtype: {dtype}")
    print(f"base checkpoint: {args.base_checkpoint}")
    base_checkpoint_sha256 = sha256_file(args.base_checkpoint)
    print(f"base checkpoint SHA256: {base_checkpoint_sha256}")

    # ------------------------------------------------------- base weights only
    base_state = torch.load(args.base_checkpoint, map_location="cpu",
                            weights_only=False)
    lineage = validate_base_checkpoint(
        base_state,
        path=args.base_checkpoint,
        sha256=base_checkpoint_sha256,
        allow_unverified=args.allow_unverified_base,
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
    backends = resolve_backends(cfg, device, dtype)
    model, prefix_stripped = load_base_model(base_state, cfg, device)
    del base_state
    print(f"trainable parameters: {model.num_parameters():,} "
          f"({model.num_parameters() / 1e6:.3f}M)")
    print(f"resolved backends: attention={backends['attn_backend']}, "
          f"loss={backends['loss_backend']}, "
          f"gradient_checkpointing={backends['gradient_checkpointing']}")
    print("weight decay applies only to Muon hidden matrices; "
          "embeddings/norms/auxiliary parameters use wd=0")
    if lineage["base_declared_total_tokens"] is None:
        print("note: unverified base has no declared token budget; lineage records it as null")
    else:
        print("base declared pretraining tokens: "
              f"{lineage['base_declared_total_tokens']:,} "
              f"(base step {lineage['base_step']})")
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
    verify_split_hash(train_path, split_name(args.train_split))
    verify_split_hash(eval_path, split_name(args.eval_split))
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
    print(f"train split {args.train_split}: {train_stats['examples']:,} examples, "
          f"{train_stats['nonpadding_input_tokens']:,} non-padding input tokens, "
          f"{train_stats['assistant_tokens']:,} assistant targets"
          + (f" ({train_skipped:,} skipped too long)" if train_skipped else ""))
    print(f"eval split  {args.eval_split}: {eval_stats['examples']:,} examples, "
          f"{eval_stats['nonpadding_input_tokens']:,} non-padding input tokens, "
          f"{eval_stats['assistant_tokens']:,} assistant targets"
          + (f" ({eval_skipped:,} skipped too long)" if eval_skipped else ""))
    print(f"dataset manifest SHA256: {dataset_manifest_sha256}")

    one_epoch_updates = epoch_updates(
        len(train_encoded), args.micro_batch, args.grad_accum,
    )
    if args.lr_cycle == "epoch" and args.warmup_steps >= one_epoch_updates:
        raise ValueError(
            "--warmup-steps must be smaller than one epoch when --lr-cycle=epoch; "
            f"got warmup {args.warmup_steps} vs one epoch {one_epoch_updates} updates"
        )
    max_steps = resolve_max_steps(
        args.max_steps, len(train_encoded), args.micro_batch, args.grad_accum,
        epochs=args.epochs,
    )
    if args.max_steps == 0:
        print(
            f"--max-steps 0 -> {args.epochs} epoch(s) = "
            f"{max_steps:,} optimizer updates"
        )
    else:
        print(
            f"explicit --max-steps {max_steps:,} = "
            f"{max_steps / one_epoch_updates:.3f} epochs"
        )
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

    counters = {
        "train_tokens": 0,
        "assistant_tokens": 0,
        "examples": 0,
        "train_examples": 0,
        "epochs_completed": 0,
        "repeated_examples": 0,
    }
    start_step = 0
    last_val_loss = None
    last_val_step = None
    best_val_loss = None
    best_step: int | None = None
    bad_evals = 0
    early_stopped = False
    loader_state = loader.state_dict()
    provenance = build_provenance(
        device=device,
        dtype=dtype,
        backends=backends,
        template_instruction=getattr(template, "instruction", None),
    )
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
            backends=backends,
            inherited_training_tokens=lineage["inherited_training_tokens"],
        )
        start_step = restored["step"]
        loader.load_state_dict(restored["loader"])
        loader_state = loader.state_dict()
        counters = restored["counters"]
        last_val_loss = restored["val_loss"]
        last_val_step = restored["val_loss_step"]
        best_val_loss = restored["best_val_loss"]
        best_step = restored["best_step"]
        bad_evals = restored["bad_evals"]
        early_stopped = restored["early_stopped"]
        consumed = loader.epoch * len(train_encoded) + loader.cursor
        if consumed != counters["train_examples"]:
            raise ValueError(
                "Resume loader/counter mismatch: loader has consumed "
                f"{consumed} examples, counters record {counters['train_examples']}"
            )
        print(f"resumed {args.resume} at completed SFT step {start_step:,}")

    # Validation (including resume lineage) passed; only now touch the manifest.
    write_dataset_manifest(manifest_path, manifest_payload)

    # ------------------------------------------------------------- run setup
    args_dict = _jsonable(vars(args))
    wandb_run, wandb_info = init_wandb(
        args,
        {
            "args": args_dict,
            "base_checkpoint_sha256": base_checkpoint_sha256,
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "train_stats": train_stats,
            "eval_stats": eval_stats,
        },
    )
    wandb_log_failed = False

    def log_event(event: str, **values: Any) -> None:
        nonlocal wandb_log_failed
        log_metrics(args.out_dir, event, **values)
        if wandb_run is None:
            return
        payload = _wandb_metrics(event, values)
        step = values.get("step")
        try:
            wandb_run.log(payload, step=int(step) if isinstance(step, int) else None)
        except Exception as exc:  # pragma: no cover - remote logging is auxiliary
            if not wandb_log_failed:
                print(f"W&B logging failed: {type(exc).__name__}: {exc}")
                wandb_log_failed = True

    log_event(
        "start",
        step=start_step,
        max_steps=max_steps,
        resume=str(args.resume) if args.resume else None,
        base_checkpoint_sha256=base_checkpoint_sha256,
        base_step=lineage["base_step"],
        base_declared_total_tokens=lineage["base_declared_total_tokens"],
        inherited_training_tokens=lineage["inherited_training_tokens"],
        dataset_manifest_sha256=dataset_manifest_sha256,
        train_stats=train_stats,
        eval_stats=eval_stats,
        parameters=model.num_parameters(),
        device=str(device),
        dtype=str(dtype),
        backends=backends,
        provenance=provenance,
        args=args_dict,
    )
    _atomic_write_text(
        args.out_dir / "run_config.json",
        json.dumps({
            "args": args_dict,
            "max_steps": max_steps,
            "requested_max_steps": args.max_steps,
            "epochs": args.epochs,
            "lr_cycle": args.lr_cycle,
            "lr_cycle_peak_decay": args.lr_cycle_peak_decay,
            "eval_at_epoch_end": args.eval_at_epoch_end,
            "early_stop_patience": args.early_stop_patience,
            "early_stop_min_delta": args.early_stop_min_delta,
            "base_checkpoint_sha256": base_checkpoint_sha256,
            "base_step": lineage["base_step"],
            "base_declared_total_tokens": lineage["base_declared_total_tokens"],
            "base_verified_50b": lineage["base_verified_50b"],
            "inherited_training_tokens": lineage["inherited_training_tokens"],
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "train_stats": train_stats,
            "eval_stats": eval_stats,
            "backends": backends,
            "provenance": provenance,
            "wandb": wandb_info,
        }, indent=2) + "\n",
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
    final_step = start_step

    def schedule_for(
        step: int,
        val_loss,
        val_step,
        *,
        stopped: bool = False,
        best: int | None = None,
        stop: int | None = None,
    ) -> dict[str, Any]:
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
            epochs_completed=counters["epochs_completed"],
            repeated_examples=counters["repeated_examples"],
            train_split_examples=len(train_encoded),
            base_step=lineage["base_step"],
            base_declared_total_tokens=lineage["base_declared_total_tokens"],
            inherited_training_tokens=lineage["inherited_training_tokens"],
            early_stopped=stopped,
            best_step=best,
            stop_step=stop,
            bad_evals=bad_evals,
            wandb=wandb_info,
            backends=backends,
            provenance=provenance,
        )

    for step_index in range(start_step, max_steps):
        factor = lr_factor_for_step(
            step_index,
            max_steps,
            one_epoch_updates,
            args.warmup_steps,
            args.lr_cycle,
            args.lr_cycle_peak_decay,
        )
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * factor
        lr_now = float(optimizer.param_groups[0]["lr"])
        aux_lr_now = float(optimizer.param_groups[1]["lr"])

        microbatches = []
        step_examples = 0
        step_input_tokens = 0
        step_assistant_tokens = 0
        example_batches, epoch_finished = next_accumulation(
            loader, args.grad_accum,
        )
        for examples in example_batches:
            x, y, mask = collate(examples)
            if not torch.equal(mask, y != IGNORE_INDEX):
                raise RuntimeError("Training loss mask does not equal (labels != -1)")
            microbatches.append((x.to(device), y.to(device), mask.to(device)))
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
        counters["train_examples"] += step_examples
        counters["repeated_examples"] = max(
            0, counters["train_examples"] - len(train_encoded)
        )
        recent_step_loss = float(stats["loss"])
        window_examples += step_examples
        window_input_tokens += step_input_tokens
        window_assistant_tokens += step_assistant_tokens
        window_loss_sum += recent_step_loss * int(stats["supervised_tokens"])
        window_supervised += int(stats["supervised_tokens"])
        if epoch_finished:
            counters["epochs_completed"] += 1
            expected_examples = len(train_encoded) * counters["epochs_completed"]
            if counters["train_examples"] != expected_examples:
                raise RuntimeError(
                    "Epoch-boundary example accounting mismatch: "
                    f"consumed {counters['train_examples']} vs "
                    f"{expected_examples} expected after "
                    f"{counters['epochs_completed']} epoch(s)"
                )
        final_step = completed
        is_final = completed == max_steps
        do_eval = should_evaluate(
            completed,
            eval_interval=args.eval_interval,
            epoch_finished=epoch_finished,
            is_final=is_final,
            eval_at_epoch_end=args.eval_at_epoch_end,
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
            improved, bad_evals, should_stop = early_stop_decision(
                best_val_loss,
                last_val_loss,
                bad_evals,
                min_delta=args.early_stop_min_delta,
                patience=args.early_stop_patience,
            )
            if completed <= args.warmup_steps:
                bad_evals = 0
                should_stop = False
            if improved:
                best_val_loss = last_val_loss
                best_step = completed
                best_schedule = schedule_for(
                    completed, last_val_loss, last_val_step, best=completed,
                )
                save_generation_checkpoint(
                    args.out_dir / "best_dev.pt",
                    model,
                    step=completed,
                    schedule=best_schedule,
                    args=args,
                    val_loss=last_val_loss,
                )
            if should_stop and completed < max_steps:
                early_stopped = True
                is_final = True
            print(f"  eval completed step {completed:,}: "
                  f"assistant CE {last_val_loss:.5f} | "
                  f"ppl {evaluation['perplexity']:.2f} | "
                  f"{evaluation['supervised_tokens']:,} supervised tokens"
                  + (" | new best" if improved else "")
                  + (" | early stop" if early_stopped else ""))
            log_event(
                "eval",
                step=completed,
                ce=last_val_loss,
                perplexity=evaluation["perplexity"],
                supervised_tokens=evaluation["supervised_tokens"],
                nonpadding_input_tokens=evaluation["nonpadding_input_tokens"],
                examples=evaluation["examples"],
                best_val_loss=best_val_loss,
                best_step=best_step,
                bad_evals=bad_evals,
                improved=improved,
                early_stopped=early_stopped,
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
            log_event(
                "train",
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
            current_schedule = schedule_for(
                completed,
                last_val_loss,
                last_val_step,
                stopped=early_stopped,
                best=best_step,
                stop=completed if early_stopped else None,
            )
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
                best_step=best_step,
                bad_evals=bad_evals,
                early_stopped=early_stopped,
            )
            log_event(
                "checkpoint",
                step=completed,
                path=str(args.out_dir / "last.pt"),
                state_path=str(args.out_dir / "last_state.pt"),
                val_loss=last_val_loss,
                val_loss_step=last_val_step,
                sft_train_tokens=counters["train_tokens"],
                sft_assistant_tokens=counters["assistant_tokens"],
            )

        if early_stopped:
            break

    elapsed = time.perf_counter() - run_start
    last_loss_text = (
        f"{recent_step_loss:.4f}" if recent_step_loss is not None else "n/a"
    )
    print(
        f"completed {final_step - start_step:,} SFT updates this segment"
        + (" (early stop)" if early_stopped else "")
        + f"; total {counters['train_tokens']:,} non-padding input tokens and "
        f"{counters['assistant_tokens']:,} assistant targets; "
        f"last loss {last_loss_text}"
    )
    print(f"best dev assistant CE: {best_val_loss:.5f}"
          if best_val_loss is not None else "best dev assistant CE: not evaluated")
    print(f"saved {args.out_dir / 'best_dev.pt'} and {args.out_dir / 'last.pt'}")
    print(f"saved full resume state: {args.out_dir / 'last_state.pt'}")
    log_event(
        "complete",
        step=final_step,
        max_steps=max_steps,
        early_stopped=early_stopped,
        best_step=best_step,
        sft_train_tokens=counters["train_tokens"],
        sft_assistant_tokens=counters["assistant_tokens"],
        sft_examples=counters["examples"],
        train_examples=counters["train_examples"],
        epochs_completed=counters["epochs_completed"],
        repeated_examples=counters["repeated_examples"],
        best_val_loss=best_val_loss,
        last_val_loss=last_val_loss,
        segment_elapsed_seconds=elapsed,
        checkpoint=str(args.out_dir / "last.pt"),
    )
    if wandb_run is not None:
        wandb_run.finish()
    if _run_lock is not None:
        _run_lock.close()


if __name__ == "__main__":
    main()
