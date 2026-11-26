"""Freeze the base model's 5-shot prompt into prompts/base_fewshot.json (run once).

Examples come from feature/data's strict training pool `train_clean` only,
minus every row that audit_training_arms.py flags as near any held-out set
(ALFA test in both revisions, NL2Bash test, dev). Selection is deterministic: seed 1337
shuffle of the eligible ids (prompting.eligible_fewshot: single-line ASCII, a
command with arguments of 8-60 characters, request of 15-100 characters,
leading utility in prompting.COMMON_UTILITIES, no tldr placeholders, no
destructive utilities, no synthetic "random X" family), keeping the first 5
with distinct leading utilities. The rules were tightened four times before any
model output existed (LEDGER.md).

    python -m eval_nl2bash.make_fewshot
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_nl2bash import data_splits, prompting

AUDIT = Path(__file__).resolve().parent / "results" / "data_audit" / "audit_matches.jsonl"


def flagged_ids(path: Path = AUDIT) -> set[str]:
    with open(path, encoding="utf-8") as handle:
        return {json.loads(l)["train_id"] for l in handle if l.strip()}


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args()
    pool = data_splits.load_split("train_clean", args.data_dir)
    examples = prompting.select_fewshot(pool, flagged_ids())
    doc = {"pool": data_splits.split_info("train_clean"),
           "excluded": "rows flagged by results/data_audit/audit_matches.jsonl",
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
