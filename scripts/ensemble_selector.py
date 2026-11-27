#!/usr/bin/env python3
"""Cross-model candidate selection for the two SFT arms.

This is a post-hoc inference-time experiment, not a new training run. For each
ALFA task it scores the curated and control candidate commands under both SFT
models, then selects one candidate with a label-free selector:

    self        each candidate under its own model
    cross_mean  mean CE of each candidate under both models
    curated     both candidates under the curated model
    control     both candidates under the control model

The selected predictions are written as normal prediction JSONL files so the
existing classic/icalfa scorers can evaluate them. No gold test labels are used
for selection.

    python scripts/ensemble_selector.py
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval_nl2bash import common, masked_loss

CURATED = REPO / "runs/sft_curated_full/best_dev.pt"
CONTROL = REPO / "runs/sft_control_full/best_dev.pt"
CURATED_PRED = REPO / "runs/eval_nl2bash/curated/predictions.jsonl"
CONTROL_PRED = REPO / "runs/eval_nl2bash/control/predictions.jsonl"
OUT_ROOT = REPO / "runs/eval_nl2bash"
SUMMARY = REPO / "docs/sft/ensemble/selection.json"


def load(path: Path) -> dict[int, dict]:
    out = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            out[int(row["index"])] = row
    return out


def encode_candidates(tmpl, tok, rows: dict[int, dict], which: str) -> list[dict | None]:
    out = []
    for i in range(300):
        pred = rows[i]["prediction"].strip()
        if not pred:
            out.append(None)
            continue
        try:
            out.append(masked_loss.encode_rows(tmpl, tok, [{"nl": rows[i]["nl"], "bash": pred}])[0])
        except Exception:
            out.append(None)
    return out


def score_candidates(checkpoint: Path, encoded: list[dict | None]) -> list[float]:
    valid = [(i, e) for i, e in enumerate(encoded) if e is not None]
    model, info = common.load_model(checkpoint, "cuda")
    model.to("cuda").eval()
    result = masked_loss.evaluate(
        model, [e for _, e in valid], batch_size=16, device="cuda",
        dtype=torch.bfloat16, pad_id=common.BOS,
    )
    per = [math.inf] * len(encoded)
    for (i, _), (s, n) in zip(valid, result["per_example_ce_sum_and_count"]):
        per[i] = float(s) / int(n) if n else math.inf
    del model
    torch.cuda.empty_cache()
    print(f"scored {len(valid)}/300 candidates with {checkpoint.name}: mean CE "
          f"{sum(per[i] for i, _ in valid) / max(1, len(valid)):.4f}")
    return per


def main() -> int:
    tmpl, tok = common.load_template_and_tokenizer()
    curated_rows = load(CURATED_PRED)
    control_rows = load(CONTROL_PRED)
    curated_enc = encode_candidates(tmpl, tok, curated_rows, "curated")
    control_enc = encode_candidates(tmpl, tok, control_rows, "control")

    # Each list is indexed by task; entry 0 is the curated candidate, 1 control.
    scores = {
        "curated_model": (score_candidates(CURATED, curated_enc), score_candidates(CURATED, control_enc)),
        "control_model": (score_candidates(CONTROL, curated_enc), score_candidates(CONTROL, control_enc)),
    }

    def pick(mode: str, i: int) -> int:
        if mode == "shorter":
            return 0 if len(curated_rows[i]["prediction"].strip()) <= len(control_rows[i]["prediction"].strip()) else 1
        c_self = scores["curated_model"][0][i]
        k_self = scores["control_model"][1][i]
        c_cross = (scores["curated_model"][0][i] + scores["control_model"][0][i]) / 2
        k_cross = (scores["curated_model"][1][i] + scores["control_model"][1][i]) / 2
        values = {
            "self": (c_self, k_self),
            "cross_mean": (c_cross, k_cross),
            "curated": (scores["curated_model"][0][i], scores["curated_model"][1][i]),
            "control": (scores["control_model"][0][i], scores["control_model"][1][i]),
        }[mode]
        # Tie goes to curated; deterministic.
        return 0 if values[0] <= values[1] else 1

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"selectors": {}, "candidate_ce": {}}
    for mode in ("self", "cross_mean", "curated", "control", "shorter"):
        out_dir = OUT_ROOT / f"ensemble_{mode}"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "predictions.jsonl"
        selected = {"curated": 0, "control": 0}
        with path.open("w", encoding="utf-8") as handle:
            for i in range(300):
                choice = pick(mode, i)
                source = "curated" if choice == 0 else "control"
                selected[source] += 1
                row = dict((curated_rows if choice == 0 else control_rows)[i])
                row["prediction"] = (curated_rows if choice == 0 else control_rows)[i]["prediction"]
                row["selected_source"] = source
                row["selector"] = mode
                row["curated_candidate_ce"] = scores["curated_model"][0][i]
                row["control_candidate_ce"] = scores["curated_model"][1][i]
                row["curated_model_control_candidate_ce"] = scores["control_model"][0][i]
                row["control_model_control_candidate_ce"] = scores["control_model"][1][i]
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        classic_dir = out_dir / "classic"
        subprocess.run(
            [sys.executable, "-m", "eval_nl2bash.classic_metrics", "--predictions", str(path),
             "--nl2bash-root", str(REPO.parent / "nl2bash_ext"), "--out-dir", str(classic_dir)],
            check=True, cwd=REPO,
        )
        c = json.loads((classic_dir / "classic_summary.json").read_text())["overall"]
        summary["selectors"][mode] = {
            "selected_from": selected,
            "exact": c["exact_match"],
            "template": c["template_match"],
            "syntax": c["syntax_valid"],
            "predictions": str(path.relative_to(REPO)),
        }
        print(mode, selected, "exact", c["exact_match"]["correct"], "template", c["template_match"]["correct"])

    for name, (c, k) in scores.items():
        summary["candidate_ce"][name] = {
            "curated_candidate_mean": sum(x for x in c if math.isfinite(x)) / max(1, sum(math.isfinite(x) for x in c)),
            "control_candidate_mean": sum(x for x in k if math.isfinite(x)) / max(1, sum(math.isfinite(x) for x in k)),
        }
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {SUMMARY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
