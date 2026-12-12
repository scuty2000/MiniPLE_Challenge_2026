#!/usr/bin/env python3
"""Average two 2-epoch control checkpoints and evaluate dev CE."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_pipeline.chat import ChatTemplate, load_tokenizer  # noqa: E402
from model import MiniPLE, MiniPLEConfig  # noqa: E402
import train_sft  # noqa: E402

DEV = ROOT / "data/nl2bash/processed/dev.jsonl"
TOKENIZER = ROOT / "baselines/validation/tokenizer.json"
CKPT_A = ROOT / "runs/sft_control_2ep_mb16_s1337/best_dev.pt"
CKPT_B = ROOT / "runs/sft_control_2ep_mb16_s1338/best_dev.pt"
SOUP = ROOT / "runs/soup_control_2ep_s1337_s1338.pt"
OUT = ROOT / "runs/soup_2ep_eval.json"


def load_checkpoint(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


def load_model(ckpt):
    cfg = MiniPLEConfig.from_checkpoint(ckpt["model_config"])
    cfg.attn_backend = "flash"
    cfg.loss_backend = "liger"
    cfg.gradient_checkpointing = False
    model = MiniPLE(cfg)
    state, _ = train_sft._strip_compile_prefix(ckpt["model"])
    model.load_state_dict(state, strict=True)
    return model


def build_dev():
    rows = [json.loads(line) for line in DEV.read_text(encoding="utf-8").splitlines() if line.strip()]
    tokenizer = load_tokenizer(str(TOKENIZER))
    template = ChatTemplate()
    result = train_sft.encode_rows(
        rows, template, tokenizer, max_seq_len=2048, too_long="error",
    )
    encoded = result[0] if isinstance(result, tuple) else result
    return encoded


def eval_dev(model, encoded, device, dtype):
    model.eval()
    return train_sft.evaluate_dataset(
        model, encoded, batch_size=8, device=device, dtype=dtype,
    )


def average_states(a, b):
    if set(a) != set(b):
        raise ValueError("checkpoint model keys differ")
    out = {}
    for key in a:
        x, y = a[key], b[key]
        if x.shape != y.shape:
            raise ValueError(f"shape mismatch for {key}")
        if x.is_floating_point():
            out[key] = ((x.float() + y.float()) / 2.0).to(x.dtype)
        else:
            if not torch.equal(x, y):
                raise ValueError(f"integer buffer mismatch for {key}")
            out[key] = x.clone()
    return out


def main():
    ckpt_a = load_checkpoint(CKPT_A)
    ckpt_b = load_checkpoint(CKPT_B)
    a, _ = train_sft._strip_compile_prefix(ckpt_a["model"])
    b, _ = train_sft._strip_compile_prefix(ckpt_b["model"])
    soup_state = average_states(a, b)

    soup = {
        "format": ckpt_a["format"],
        "model": soup_state,
        "model_config": copy.deepcopy(ckpt_a["model_config"]),
        "step": int(ckpt_a["step"]),
        "schedule": copy.deepcopy(ckpt_a["schedule"]),
        "args": copy.deepcopy(ckpt_a["args"]),
        "val_loss": None,
        "soup": {
            "members": [str(CKPT_A), str(CKPT_B)],
            "weights": [0.5, 0.5],
            "note": "equal-weight average of 2-epoch control checkpoints",
        },
    }
    soup["schedule"]["val_loss"] = None
    soup["schedule"]["val_loss_step"] = None
    torch.save(soup, SOUP)

    encoded = build_dev()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    results = {}
    for name, ckpt in (("seed1337", ckpt_a), ("seed1338", ckpt_b), ("soup", soup)):
        print(f"evaluating {name} ...", flush=True)
        model = load_model(ckpt).to(device)
        result = eval_dev(model, encoded, device, dtype)
        results[name] = result
        print(f"{name}: CE {result['ce']:.10f} | ppl {result['perplexity']:.4f}", flush=True)
        del model
    OUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
