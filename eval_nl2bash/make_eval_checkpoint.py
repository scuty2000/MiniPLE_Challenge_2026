"""Minimal adapter: repackage an SFT checkpoint for scripts/evaluate.py and evaluate_loss.py.

Those scripts read state["model"], state["model_config"], state["step"] and
(evaluate_loss) state["schedule"]["tokens_per_step"]. If the SFT checkpoint
already has them, use it directly and do not run this. Otherwise this writes a
copy with exactly those keys; the weights tensors are passed through untouched
(only a torch.compile `_orig_mod.` prefix is stripped, see common.read_checkpoint),
so scoring is unchanged. `training_tokens` printed by evaluate_loss.py is then
step * tokens_per_step of the SFT stage, or 0 when unknown -- not a pretraining
budget.

    python -m eval_nl2bash.make_eval_checkpoint --source sft.pt --out runs/<run>/sft_eval.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_nl2bash import common


def needs_adapter(path: Path) -> bool:
    import torch

    state = torch.load(path, map_location="cpu", weights_only=False)
    ok = (isinstance(state, dict) and {"model", "model_config", "step"} <= set(state)
          and isinstance(state.get("schedule"), dict) and "tokens_per_step" in state["schedule"]
          and not any(k.startswith("_orig_mod.") for k in state["model"]))
    return not ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import torch

    if not needs_adapter(args.source):
        print(f"{args.source} is already evaluator-compatible; use it directly")
        return 0
    ckpt = common.read_checkpoint(args.source)
    schedule = ckpt["schedule"] or {}
    payload = {"model": ckpt["model"], "model_config": ckpt["model_config"],
               "step": int(ckpt["step"]) if ckpt["step"] is not None else 0,
               "schedule": {"tokens_per_step": int(schedule.get("tokens_per_step", 0))},
               "eval_adapter": {"source": str(args.source),
                                "source_sha256": common.sha256_file(args.source),
                                "notes": ckpt["adapter_notes"]}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    info = {**payload["eval_adapter"], "out": str(args.out),
            "out_sha256": common.sha256_file(args.out)}
    args.out.with_suffix(".adapter.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
