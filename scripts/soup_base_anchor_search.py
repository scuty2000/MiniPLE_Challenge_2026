#!/usr/bin/env python3
"""Base-anchored three-way soup: base x curated 1ep x control 2ep.

The grid measures dev assistant CE and the frozen L2 CE for each weight triple.
Selection uses dev only; L2 is a retention diagnostic, not a task-selection
metric. No test data is read.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import soup_eval as se  # noqa: E402
from evaluate_loss import validation_files  # noqa: E402
from train import MemmapTokenLoader, evaluate as evaluate_l2  # noqa: E402

BASE = ROOT / "baselines/50b/final_l3_mix.pt"
A = ROOT / "runs/sft_curated_full/best_dev.pt"            # curated 1ep, s1337
B = ROOT / "runs/sft_control_2ep_mb16_s1338/best_dev.pt"  # control 2ep, s1338
OUT = ROOT / "runs/base_anchor_soup/search.json"


def weighted_state(states, weights):
    """Weighted average of model state dicts; integer buffers must match."""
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
    ckpt_base = se.load_checkpoint(BASE)
    ckpt_a = se.load_checkpoint(A)
    ckpt_b = se.load_checkpoint(B)
    state_base = se.train_sft._strip_compile_prefix(ckpt_base["model"])[0]
    state_a = se.train_sft._strip_compile_prefix(ckpt_a["model"])[0]
    state_b = se.train_sft._strip_compile_prefix(ckpt_b["model"])[0]
    for name, state in (("base", state_base), ("curated", state_a), ("control2ep", state_b)):
        print(f"{name}: {len(state)} tensors", flush=True)
    for key in state_base:
        if state_base[key].shape != state_a[key].shape or state_a[key].shape != state_b[key].shape:
            raise SystemExit(f"shape mismatch: {key}")

    encoded = se.build_dev()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    val_path, val_sha = validation_files(ROOT / "baselines/validation")
    l2_loader = MemmapTokenLoader(val_path, 4, 2048, device, seed=1387)

    points = []
    seen = set()

    def add(wb, ratio):
        wb = round(wb, 3)
        ratio = round(ratio, 3)
        wc = round((1.0 - wb) * ratio, 6)
        wk = round(1.0 - wb - wc, 6)
        key = (wb, wc, wk)
        if key in seen:
            return
        seen.add(key)
        points.append({"w_base": wb, "w_curated": wc, "w_control2ep": wk})

    # Main family: keep the cross-soup 20/80 SFT ratio and add a base anchor.
    for wb in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
        add(wb, 0.20)
    # Sensitivity to the curated/control split at two anchor strengths.
    for wb in (0.10, 0.20):
        for ratio in (0.10, 0.30, 0.40):
            add(wb, ratio)

    print(f"{len(points)} grid points", flush=True)
    results = []
    for i, point in enumerate(points, 1):
        weights = (point["w_base"], point["w_curated"], point["w_control2ep"])
        state = weighted_state((state_base, state_a, state_b), weights)
        model = se.load_model({
            "model_config": ckpt_a["model_config"],
            "model": state,
        }).to(device)
        dev = se.eval_dev(model, encoded, device, dtype)
        l2 = evaluate_l2(model, l2_loader, 128, device, dtype)
        row = {
            **point,
            "dev_ce": dev["ce"],
            "dev_ppl": dev["perplexity"],
            "l2_ce": l2,
        }
        results.append(row)
        print(
            f"[{i:2d}/{len(points)}] base={point['w_base']:.2f} "
            f"cur={point['w_curated']:.3f} ctl={point['w_control2ep']:.3f} "
            f"dev={dev['ce']:.6f} l2={l2:.6f}",
            flush=True,
        )
        del model, state
        torch.cuda.empty_cache()

    # Pareto frontier: lower dev CE and lower L2 CE are both better.
    frontier = []
    for row in results:
        dominated = any(
            other["dev_ce"] <= row["dev_ce"]
            and other["l2_ce"] <= row["l2_ce"]
            and (other["dev_ce"] < row["dev_ce"] or other["l2_ce"] < row["l2_ce"])
            for other in results
        )
        if not dominated:
            frontier.append(row)
    frontier.sort(key=lambda r: r["dev_ce"])
    best_dev = min(results, key=lambda r: r["dev_ce"])
    best_l2 = min(results, key=lambda r: r["l2_ce"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "members": {
            "base": str(BASE.relative_to(ROOT)),
            "curated_1ep": str(A.relative_to(ROOT)),
            "control_2ep_s1338": str(B.relative_to(ROOT)),
        },
        "validation_sha256": val_sha,
        "grid": results,
        "pareto_frontier": frontier,
        "best_dev": best_dev,
        "best_l2": best_l2,
        "note": (
            "dev CE selects the task model; L2 CE is measured as a retention "
            "diagnostic and is not used to select on ALFA/NL2Bash."
        ),
    }, indent=2) + "\n")
    print(f"wrote {OUT}", flush=True)
    print("pareto frontier:", flush=True)
    for row in frontier:
        print(
            f"  base={row['w_base']:.2f} cur={row['w_curated']:.3f} "
            f"ctl={row['w_control2ep']:.3f} dev={row['dev_ce']:.6f} l2={row['l2_ce']:.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
