#!/usr/bin/env python3
"""Cross-recipe soup: curated 1-epoch (best ALFA) x control 2-epoch (best NL2Bash).

Selects the interpolation weight on `dev` assistant CE only; no test data is read.
The two parent checkpoints and the selected soup are saved/evaluated separately by
the normal evaluation pipeline.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import soup_eval as se  # noqa: E402

A = ROOT / "runs/sft_curated_full/best_dev.pt"          # curated 1ep, s1337
B = ROOT / "runs/sft_control_2ep_mb16_s1338/best_dev.pt"  # control 2ep, s1338
OUT_CKPT = ROOT / "runs/soup_cross_curated1_control2ep_s1338.pt"
OUT_JSON = ROOT / "runs/soup_cross_search.json"
COARSE = [round(i / 10, 1) for i in range(11)]
FINE = [round(0.40 + i * 0.025, 3) for i in range(9)]


def weighted_state(a, b, alpha):
    """alpha on A (curated), 1-alpha on B (control 2ep)."""
    out = {}
    for key in a:
        x, y = a[key], b[key]
        if x.is_floating_point():
            out[key] = (alpha * x.float() + (1.0 - alpha) * y.float()).to(x.dtype)
        else:
            if not torch.equal(x, y):
                raise ValueError(f"integer buffer mismatch for {key}")
            out[key] = x.clone()
    return out


def main():
    ckpt_a = se.load_checkpoint(A)
    ckpt_b = se.load_checkpoint(B)
    state_a = se.train_sft._strip_compile_prefix(ckpt_a["model"])[0]
    state_b = se.train_sft._strip_compile_prefix(ckpt_b["model"])[0]
    if set(state_a) != set(state_b):
        raise SystemExit("checkpoint key sets differ")
    for key in state_a:
        if state_a[key].shape != state_b[key].shape:
            raise SystemExit(f"shape mismatch: {key}")

    encoded = se.build_dev()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    def evaluate(alpha):
        model = se.load_model({
            "model_config": ckpt_a["model_config"],
            "model": weighted_state(state_a, state_b, alpha),
        }).to(device)
        result = se.eval_dev(model, encoded, device, dtype)
        del model
        torch.cuda.empty_cache()
        return result

    results = []
    seen = set()

    def record(alpha):
        if alpha in seen:
            return
        seen.add(alpha)
        result = evaluate(alpha)
        row = {"alpha_curated": alpha, "ce": result["ce"], "ppl": result["perplexity"]}
        results.append(row)
        print(f"alpha={alpha:.3f}: CE {result['ce']:.10f}", flush=True)
        return row

    for alpha in COARSE:
        record(alpha)
    best = min(results, key=lambda r: r["ce"])
    for alpha in FINE:
        record(alpha)
    best = min(results, key=lambda r: r["ce"])

    alpha = best["alpha_curated"]
    soup = {
        "format": ckpt_a["format"],
        "model": weighted_state(state_a, state_b, alpha),
        "model_config": copy.deepcopy(ckpt_a["model_config"]),
        "step": int(ckpt_a["step"]),
        "schedule": copy.deepcopy(ckpt_a["schedule"]),
        "args": copy.deepcopy(ckpt_a["args"]),
        "val_loss": None,
        "soup": {
            "members": [str(A), str(B)],
            "weights": [alpha, 1.0 - alpha],
            "note": (
                "cross-recipe soup; alpha=curated 1ep s1337 weight, "
                "1-alpha=control 2ep s1338 weight; alpha selected on dev CE"
            ),
        },
    }
    soup["schedule"]["val_loss"] = None
    soup["schedule"]["val_loss_step"] = None
    torch.save(soup, OUT_CKPT)
    OUT_JSON.write_text(
        json.dumps({
            "members": {
                "curated_1ep": str(A.relative_to(ROOT)),
                "control_2ep_s1338": str(B.relative_to(ROOT)),
            },
            "results": results,
            "best": best,
            "parent_dev_ce": {
                "control_2ep_s1338_alpha0": next(r["ce"] for r in results if r["alpha_curated"] == 0.0),
                "curated_1ep_alpha1": next(r["ce"] for r in results if r["alpha_curated"] == 1.0),
            },
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"best alpha={alpha:.3f} CE {best['ce']:.10f}; wrote {OUT_CKPT} and {OUT_JSON}")


if __name__ == "__main__":
    main()
