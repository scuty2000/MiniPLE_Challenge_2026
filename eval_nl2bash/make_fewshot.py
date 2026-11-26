"""Freeze the base model's 5-shot prompt into prompts/base_fewshot.json (run once).

Examples come from the training set only: train ids minus splits/val_ids.json
minus splits/train_exclude_ids.json (so they are neither validation pairs nor
near duplicates of any test pair). Selection is deterministic: seed 1337
shuffle of the eligible ids (prompting.eligible_fewshot: single-line ASCII, a
command with arguments of 8-60 characters, request of 15-100 characters,
leading utility in prompting.COMMON_UTILITIES, no tldr placeholders, no
destructive utilities), keeping the first 5 with distinct leading utilities.
The rules were tightened twice before any model output existed (LEDGER.md).

    python -m eval_nl2bash.make_fewshot
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_nl2bash import nl2sh_data, prompting

SPLITS = Path(__file__).resolve().parent / "splits"


def main() -> int:
    train = nl2sh_data.load_train()
    val = set(json.loads((SPLITS / "val_ids.json").read_text())["ids"])
    excl = set(json.loads((SPLITS / "train_exclude_ids.json").read_text())["ids"])
    examples = prompting.select_fewshot(train, val | excl)
    doc = {"dataset": nl2sh_data.DATASET_ID, "revision": nl2sh_data.DATASET_REVISION,
           "selection": {"seed": prompting.FEWSHOT_SEED, "k": prompting.FEWSHOT_K,
                         "rule": "see make_fewshot.py docstring"},
           "header": prompting.BASE_HEADER, "example_format": prompting.BASE_EXAMPLE,
           "query_format": prompting.BASE_QUERY, "examples": examples,
           "stop": "first newline (or <|bos|>) in the generated text"}
    doc["prompt_text_sha256"] = hashlib.sha256(
        prompting.base_prompt_text_prefix(doc).encode()).hexdigest()
    prompting.FEWSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prompting.FEWSHOT_PATH.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(doc, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
