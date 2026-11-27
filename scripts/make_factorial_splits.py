#!/usr/bin/env python3
"""Build the post-hoc 2x2 factorial SFT splits from the frozen clean pool.

The existing `train_curated` arm combines quality filters with a per-utility
cap. This script separates the two factors:

    control        no quality filters, no cap   (existing train_control_matched)
    cap_only       no quality filters, cap      (new)
    quality_only   quality filters, no cap      (new)
    curated        quality filters, cap         (existing train_curated)

It never modifies an existing split. The quality+cap reconstruction must
reproduce the frozen train_curated IDs and SHA256 before the new splits are
written. Run from the repository root:

    python scripts/make_factorial_splits.py \
      --data-dir data/nl2bash/processed \
      --manifest docs/sft/factorial/splits.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import bashlex

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_pipeline.chat import ChatTemplate, load_tokenizer
from data_pipeline.common import sha256_file, write_jsonl
from data_pipeline.text import has_placeholder

SEED = 1337
TARGET_ASSISTANT_TOKENS = 489_884
UTILITY_CAP = 2_000
MAX_COMMAND_CHARS = 121
MAX_PROMPT_CHARS = 211
MAX_SEQ_LEN = 2_048
CURATED_SHA256 = "bfe0b11e97e08ce32b28c122ae9541a0d2a1851f4619b3eadaf8e8caa1a47111"
CONTROL_SHA256 = "08cea97c2cf911bae102765fef53965541732a65c291b4dcf774243a83511104"


def stable_order(record: dict[str, Any], seed: int = SEED) -> str:
    return hashlib.sha256(f"{seed}:{record['id']}".encode("utf-8")).hexdigest()


def syntax_valid(command: str) -> bool:
    if not command.strip():
        return False
    try:
        bashlex.parse(command)
    except Exception:
        return False
    return True


def quality_ok(record: dict[str, Any], n_input: int, n_assistant: int, too_long: bool) -> bool:
    if too_long:
        return False
    if len(record["bash"]) > MAX_COMMAND_CHARS:
        return False
    if len(record["nl"]) > MAX_PROMPT_CHARS:
        return False
    if "\n" in record["bash"] or "\r" in record["bash"]:
        return False
    if has_placeholder(record["bash"]):
        return False
    return syntax_valid(record["bash"])


def cap_by_utility(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record.get("utility") or "__unknown__"].append(record)
    selected: list[dict[str, Any]] = []
    for utility in sorted(grouped):
        rows = sorted(grouped[utility], key=stable_order)
        selected.extend(rows[:UTILITY_CAP])
    selected.sort(key=lambda item: item["id"])
    return selected


def sample_to_budget(
    records: list[dict[str, Any]], token_counts: dict[str, int], target: int = TARGET_ASSISTANT_TOKENS
) -> tuple[list[dict[str, Any]], int]:
    ordered = sorted(records, key=stable_order)
    selected: list[dict[str, Any]] = []
    total = 0
    for record in ordered:
        assistant = token_counts[record["id"]]
        if total + assistant > target and total >= int(0.98 * target):
            break
        selected.append(record)
        total += assistant
        if total >= target:
            break
    selected.sort(key=lambda item: item["id"])
    return selected, total


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def stats(records: list[dict[str, Any]], token_counts: dict[str, tuple[int, int, bool]]) -> dict[str, Any]:
    encoded_inputs = [token_counts[r["id"]][0] for r in records]
    nonpadding_inputs = [n - 1 for n in encoded_inputs]
    assistants = [token_counts[r["id"]][1] for r in records]
    return {
        "examples": len(records),
        "encoded_sequence_tokens": sum(encoded_inputs),
        "nonpadding_input_tokens": sum(nonpadding_inputs),
        "assistant_tokens": sum(assistants),
        "max_input_tokens": max(nonpadding_inputs) if nonpadding_inputs else 0,
        "max_assistant_tokens": max(assistants) if assistants else 0,
        "multiline_commands": sum(("\n" in r["bash"] or "\r" in r["bash"]) for r in records),
        "placeholders": sum(has_placeholder(r["bash"]) for r in records),
        "syntax_invalid": sum(not syntax_valid(r["bash"]) for r in records),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/nl2bash/processed"))
    parser.add_argument("--manifest", type=Path, default=Path("docs/sft/factorial/splits.json"))
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    train_clean_path = data_dir / "train_clean.jsonl"
    curated_path = data_dir / "train_curated.jsonl"
    control_path = data_dir / "train_control_matched.jsonl"
    for path in (train_clean_path, curated_path, control_path):
        if not path.exists():
            raise SystemExit(f"missing required split: {path}")

    train_clean = load_jsonl(train_clean_path)
    curated_existing = load_jsonl(curated_path)
    control_existing = load_jsonl(control_path)
    tokenizer = load_tokenizer(REPO_ROOT / "baselines" / "validation" / "tokenizer.json")
    chat = ChatTemplate()

    token_counts: dict[str, tuple[int, int, bool]] = {}
    for record in train_clean:
        token_counts[record["id"]] = chat.count(
            tokenizer, record["nl"], record["bash"], max_seq_len=MAX_SEQ_LEN
        )
    assistant_counts = {rid: count[1] for rid, count in token_counts.items()}

    quality = [
        record
        for record in train_clean
        if quality_ok(record, *token_counts[record["id"]])
    ]
    curated_repro = cap_by_utility(quality)
    curated_ids = [r["id"] for r in curated_existing]
    repro_ids = [r["id"] for r in curated_repro]
    ids_match = curated_ids == repro_ids
    if not ids_match:
        mismatch = next(
            (i for i, (a, b) in enumerate(zip(curated_ids, repro_ids)) if a != b),
            min(len(curated_ids), len(repro_ids)),
        )
        raise SystemExit(
            f"curated reconstruction mismatch at {mismatch}: "
            f"{curated_ids[mismatch:mismatch + 3]} vs {repro_ids[mismatch:mismatch + 3]}"
        )

    quality_only, quality_only_tokens = sample_to_budget(quality, assistant_counts)
    cap_pool = cap_by_utility(train_clean)
    cap_only, cap_only_tokens = sample_to_budget(cap_pool, assistant_counts)

    # Write only new files; existing frozen splits are never opened for writing.
    quality_path = data_dir / "train_quality_only.jsonl"
    cap_path = data_dir / "train_cap_only.jsonl"
    write_jsonl(quality_path, (r for r in quality_only))
    write_jsonl(cap_path, (r for r in cap_only))

    manifest = {
        "schema_version": 1,
        "status": "post_hoc_factorial_split_build",
        "source": {
            "train_clean": str(train_clean_path.relative_to(REPO_ROOT)),
            "train_clean_sha256": sha256_file(train_clean_path),
            "seed": SEED,
        },
        "design": {
            "target_assistant_tokens": TARGET_ASSISTANT_TOKENS,
            "utility_cap": UTILITY_CAP,
            "max_command_chars": MAX_COMMAND_CHARS,
            "max_prompt_chars": MAX_PROMPT_CHARS,
            "max_seq_len": MAX_SEQ_LEN,
            "quality_filters": "no newline, no placeholder, command<=121, prompt<=211, bashlex-valid",
        },
        "curated_reproduction": {
            "ids_match": ids_match,
            "sha256": sha256_file(curated_path),
            "sha256_expected": CURATED_SHA256,
            "sha256_match": sha256_file(curated_path) == CURATED_SHA256,
        },
        "splits": {
            "train_curated": {
                "path": str(curated_path.relative_to(REPO_ROOT)),
                "sha256": sha256_file(curated_path),
                "target_assistant_tokens": TARGET_ASSISTANT_TOKENS,
                **stats(curated_existing, token_counts),
            },
            "train_control_matched": {
                "path": str(control_path.relative_to(REPO_ROOT)),
                "sha256": sha256_file(control_path),
                "sha256_expected": CONTROL_SHA256,
                **stats(control_existing, token_counts),
            },
            "train_quality_only": {
                "path": str(quality_path.relative_to(REPO_ROOT)),
                "sha256": sha256_file(quality_path),
                "assistant_tokens_selected": quality_only_tokens,
                **stats(quality_only, token_counts),
            },
            "train_cap_only": {
                "path": str(cap_path.relative_to(REPO_ROOT)),
                "sha256": sha256_file(cap_path),
                "assistant_tokens_selected": cap_only_tokens,
                **stats(cap_only, token_counts),
            },
        },
        "rejection_counts": {
            "train_clean": len(train_clean),
            "quality_eligible": len(quality),
            "quality_rejected": len(train_clean) - len(quality),
            "curated_after_cap": len(curated_repro),
            "cap_pool": len(cap_pool),
            "quality_only_selected": len(quality_only),
            "cap_only_selected": len(cap_only),
        },
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")

    print(json.dumps(manifest["rejection_counts"], indent=2))
    for name, info in manifest["splits"].items():
        print(
            f"{name:24s} rows={info['examples']:6d} "
            f"input={info['nonpadding_input_tokens']:9,d} "
            f"assistant={info['assistant_tokens']:7,d} "
            f"sha256={info['sha256'][:12]}"
        )
    print(f"wrote {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
