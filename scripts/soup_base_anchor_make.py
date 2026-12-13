#!/usr/bin/env python3
"""Save a base-anchored three-way soup checkpoint from three parent states."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import soup_eval as se  # noqa: E402


def weighted_state(states, weights):
    keys = set(states[0])
    for state in states[1:]:
        if set(state) != keys:
            raise ValueError("checkpoint key sets differ")
    out = {}
    for key in states[0]:
        parts = [state[key] for state in states]
        if parts[0].is_floating_point():
            value = sum(w * part.float() for w, part in zip(weights, parts))
            out[key] = value.to(parts[0].dtype)
        else:
            first = parts[0]
            for part in parts[1:]:
                if not torch.equal(first, part):
                    raise ValueError(f"integer buffer mismatch for {key}")
            out[key] = first.clone()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "baselines/50b/final_l3_mix.pt")
    parser.add_argument("--curated", type=Path, default=ROOT / "runs/sft_curated_full/best_dev.pt")
    parser.add_argument("--control", type=Path, default=ROOT / "runs/sft_control_2ep_mb16_s1338/best_dev.pt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", nargs=3, type=float, required=True,
                        metavar=("BASE", "CURATED", "CONTROL"))
    args = parser.parse_args()
    if abs(sum(args.weights) - 1.0) > 1e-6:
        raise SystemExit("weights must sum to 1")
    ckpt_base = se.load_checkpoint(args.base)
    ckpt_cur = se.load_checkpoint(args.curated)
    ckpt_ctl = se.load_checkpoint(args.control)
    state_base = se.train_sft._strip_compile_prefix(ckpt_base["model"])[0]
    state_cur = se.train_sft._strip_compile_prefix(ckpt_cur["model"])[0]
    state_ctl = se.train_sft._strip_compile_prefix(ckpt_ctl["model"])[0]
    for key in state_base:
        if state_base[key].shape != state_cur[key].shape or state_cur[key].shape != state_ctl[key].shape:
            raise SystemExit(f"shape mismatch: {key}")
    state = weighted_state((state_base, state_cur, state_ctl), args.weights)
    soup = {
        "format": ckpt_cur["format"],
        "model": state,
        "model_config": copy.deepcopy(ckpt_cur["model_config"]),
        "step": int(ckpt_cur["step"]),
        "schedule": copy.deepcopy(ckpt_cur["schedule"]),
        "args": copy.deepcopy(ckpt_cur["args"]),
        "val_loss": None,
        "soup": {
            "members": [str(args.base), str(args.curated), str(args.control)],
            "weights": list(args.weights),
            "note": (
                "base-anchored three-way soup; weights are base/curated1ep/"
                "control2ep; selected from the dev/L2 grid, not from ALFA/NL2Bash"
            ),
        },
    }
    soup["schedule"]["val_loss"] = None
    soup["schedule"]["val_loss_step"] = None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(soup, args.out)
    meta = {
        "checkpoint": str(args.out),
        "weights": {
            "base": args.weights[0],
            "curated_1ep": args.weights[1],
            "control_2ep_s1338": args.weights[2],
        },
        "members": soup["soup"]["members"],
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
