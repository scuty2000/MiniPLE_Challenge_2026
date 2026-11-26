"""Shared helpers: chat template access, special-token checks, checkpoint loading.

The chat serialization comes ONLY from `data_pipeline.chat.ChatTemplate` on the
data owner's branch `feature/data`, checked out read-only as a git worktree
outside this repository and put on PYTHONPATH (or named by
$MINIPLE_DATA_WORKTREE). Nothing in eval_nl2bash rebuilds a prompt string by
hand.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOKENIZER = REPO_ROOT / "baselines" / "validation" / "tokenizer.json"
BASE_CHECKPOINT = REPO_ROOT / "baselines" / "50b" / "final_l3_mix.pt"
BASE_CHECKPOINT_SHA256 = "957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898"
SFT_CHECKPOINT_FORMAT = "miniple_sft_checkpoint_v1"

SPECIAL_TOKENS = {
    "<|bos|>": 32759,
    "<|user_start|>": 32760,
    "<|user_end|>": 32761,
    "<|assistant_start|>": 32762,
    "<|assistant_end|>": 32763,
}
BOS = SPECIAL_TOKENS["<|bos|>"]
ASSISTANT_START = SPECIAL_TOKENS["<|assistant_start|>"]
ASSISTANT_END = SPECIAL_TOKENS["<|assistant_end|>"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


# ------------------------------------------------------------- chat template

def _data_worktree() -> Path | None:
    env = os.environ.get("MINIPLE_DATA_WORKTREE")
    if env:
        return Path(env).resolve()
    try:
        import data_pipeline  # noqa: F401
    except ImportError:
        return None
    return Path(sys.modules["data_pipeline"].__file__).resolve().parents[1]


def import_chat():
    """Return (ChatTemplate, load_tokenizer) from the feature/data worktree."""
    root = _data_worktree()
    if root is not None and str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        from data_pipeline.chat import ChatTemplate, load_tokenizer
    except ImportError as exc:
        raise SystemExit(
            "data_pipeline.chat not importable. Create a read-only worktree of "
            "origin/feature/data outside the repo and put it on PYTHONPATH or set "
            f"MINIPLE_DATA_WORKTREE ({exc})")
    return ChatTemplate, load_tokenizer


def template_provenance() -> dict[str, Any]:
    """feature/data commit and chat.py hash, recorded in every output."""
    root = _data_worktree()
    if root is None:
        return {"worktree": None}
    chat = root / "data_pipeline" / "chat.py"
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip() or None
    dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                           capture_output=True, text=True).stdout.strip()
    # Directory name only: outputs must not carry host paths or user names.
    return {"worktree": root.name, "commit": commit, "dirty": bool(dirty),
            "chat_py_sha256": sha256_file(chat) if chat.exists() else None}


def check_special_tokens(tok) -> None:
    """Assert the documented special-token ids against the tokenizer file."""
    for name, expected in SPECIAL_TOKENS.items():
        got = tok.token_to_id(name)
        if got != expected:
            raise AssertionError(f"{name}: tokenizer id {got}, expected {expected}")


def load_template_and_tokenizer(tokenizer_path: Path = DEFAULT_TOKENIZER):
    ChatTemplate, load_tokenizer = import_chat()
    tok = load_tokenizer(str(tokenizer_path))
    check_special_tokens(tok)
    return ChatTemplate(), tok


def check_encoding(enc: dict, max_len: int | None = None) -> None:
    """Contract of tmpl.encode that the loss and prefix code rely on."""
    ids, labels, mask = enc["input_ids"], enc["labels"], enc["loss_mask"]
    ids, labels, mask = list(ids), list(labels), list(mask)
    if not (len(ids) == len(labels) == len(mask)):
        raise AssertionError("input_ids, labels and loss_mask lengths differ")
    for i, (t, y, m) in enumerate(zip(ids, labels, mask)):
        if m not in (0, 1):
            raise AssertionError(f"loss_mask[{i}]={m} is not 0/1")
        if y != (t if m == 1 else -1):
            raise AssertionError(f"labels[{i}]={y} violates labels = ids where mask==1 else -1")
    if ids[0] != BOS or ids[-1] != ASSISTANT_END or mask[-1] != 1:
        raise AssertionError("sequence must start with <|bos|> and end with supervised <|assistant_end|>")
    k = ids.index(ASSISTANT_START)
    if any(mask[: k + 1]) or not all(mask[k + 1:]):
        raise AssertionError("mask must be 0 up to <|assistant_start|> and 1 after it")
    if max_len is not None and len(ids) > max_len:
        raise AssertionError(f"sequence of {len(ids)} tokens exceeds context {max_len}")


# ------------------------------------------------------------ checkpoints

def is_sft_checkpoint(state: dict[str, Any]) -> bool:
    return state.get("format") == SFT_CHECKPOINT_FORMAT


def completed_steps(state: dict[str, Any]) -> int:
    """Completed optimizer updates for either checkpoint convention.

    Pretraining stores the zero-based index of the last completed update and
    readers report ``step + 1``.  SFT checkpoints already store the completed
    update count, including ``0`` before the first update.
    """
    step = int(state["step"])
    return step if is_sft_checkpoint(state) else step + 1


def _strip_compile_prefix(state_dict: dict) -> tuple[dict, bool]:
    prefix = "_orig_mod."
    if state_dict and all(k.startswith(prefix) for k in state_dict):
        return {k[len(prefix):]: v for k, v in state_dict.items()}, True
    return state_dict, False


def read_checkpoint(path: Path) -> dict[str, Any]:
    """Load a trusted checkpoint and normalize it to {model, model_config, step, ...}.

    Accepted formats: the trainer's full state (train.save_checkpoint), the
    SFT generation checkpoint (`miniple_sft_checkpoint_v1`), and a minimal
    {"model": state_dict, "model_config": dict}. A `_orig_mod.` prefix from
    torch.compile is stripped. Weights are never modified.
    """
    import torch

    # Only instructor or team-produced checkpoints: full states use pickle.
    state = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or "model" not in state or "model_config" not in state:
        keys = list(state)[:10] if isinstance(state, dict) else type(state).__name__
        raise ValueError(f"Unknown checkpoint format at {path}: {keys}")
    model_sd, stripped = _strip_compile_prefix(state["model"])
    return {"model": model_sd, "model_config": state["model_config"],
            "step": state.get("step"), "format": state.get("format"),
            "schedule": state.get("schedule"),
            "adapter_notes": ["stripped _orig_mod. prefix"] if stripped else []}


def load_model(path: Path, device, *, for_generation: bool = False):
    """Return (model, info). Attention backend follows the repo's scripts."""
    import torch

    sys.path.insert(0, str(REPO_ROOT))
    from model import MiniPLE, MiniPLEConfig

    ckpt = read_checkpoint(path)
    cfg = MiniPLEConfig.from_checkpoint(ckpt["model_config"])
    device = torch.device(device)
    cfg.attn_backend = "flash" if (device.type == "cuda" and for_generation) else (
        "auto" if device.type == "cuda" else "sdpa")
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    info = {"checkpoint": str(path), "checkpoint_sha256": sha256_file(path),
            "step": ckpt["step"], "adapter_notes": ckpt["adapter_notes"],
            "parameters": sum(p.numel() for p in model.parameters()),
            "attn_backend": cfg.attn_backend}
    return model, info
