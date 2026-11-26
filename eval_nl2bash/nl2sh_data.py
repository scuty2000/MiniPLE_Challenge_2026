"""Pinned access to the NL2SH-ALFA dataset (MIT licence).

Train and test are selected by *config name*; both configs expose a single
split called "train". The revision is pinned so every phase reads the same
bytes; change it only deliberately and record the change in LEDGER.md.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

DATASET_ID = "westenfelder/NL2SH-ALFA"
# Hub commit "Updated README.md" (2025-04-06), the last revision whose test
# split is identical (nl, bash, bash2, difficulty on 300/300 rows) to the task
# data shipped in icalfa 0.3.6, which is what the benchmark scores against.
# The later commit 6cbd6af5 "Fixes from 0penEye" (2026-02-28) revised test rows
# KNOWN_REVISED_TEST_INDICES and left train unchanged (40,639 rows, 0 differ).
# Decision recorded in LEDGER.md (2026-11-26).
DATASET_REVISION: str | None = "aa717c642bea32c8eca775d9a29108f405c90716"
LATEST_REVISION_SEEN = "a99cb5784cf5c2a42b1cc26c1903d9c3b35206ba"  # 2026-11-26

# Test rows changed upstream after icalfa 0.3.6. Row 100 is a known benchmark
# flaw: its query says "less than 20 characters" but icalfa's gold uses 40.
# Reports add a sensitivity result on the other 295 rows.
KNOWN_REVISED_TEST_INDICES = (38, 100, 150, 190, 284)

# rows_sha256(load_test()) at DATASET_REVISION, measured 2026-11-26.
EXPECTED_TEST_ROWS_SHA256 = "fba60f519455c8c5bd7a54294618360f531ba5c0e537f0e0a19207d7fe0f8510"

TEST_SIZE = 300


def _load(config: str, revision: str | None):
    from datasets import load_dataset  # imported lazily: scorer-only hosts may lack it

    return load_dataset(DATASET_ID, config, split="train",
                        revision=revision if revision is not None else DATASET_REVISION)


def load_test(revision: str | None = None) -> list[dict[str, Any]]:
    """Return the 300 hand-verified test rows with an explicit integer `index`."""
    ds = _load("test", revision)
    rows = []
    for index, row in enumerate(ds):
        rows.append({"index": index, "nl": row["nl"], "bash": row["bash"],
                     "bash2": row["bash2"], "difficulty": int(row["difficulty"])})
    if len(rows) != TEST_SIZE:
        raise ValueError(f"Expected {TEST_SIZE} test rows, found {len(rows)}")
    if revision in (None, DATASET_REVISION) and rows_sha256(rows) != EXPECTED_TEST_ROWS_SHA256:
        raise ValueError("Test rows at the pinned revision do not match EXPECTED_TEST_ROWS_SHA256")
    return rows


def load_train(revision: str | None = None) -> list[dict[str, Any]]:
    """Return train rows with `id` equal to the row position in the pinned revision."""
    ds = _load("train", revision)
    return [{"id": index, "nl": row["nl"], "bash": row["bash"]} for index, row in enumerate(ds)]


def normalize_ws(text: str) -> str:
    """Collapse every whitespace run to one space and strip the ends."""
    return re.sub(r"\s+", " ", text).strip()


def rows_sha256(rows: list[dict[str, Any]]) -> str:
    """Content hash of loaded rows, independent of the HF cache layout."""
    payload = json.dumps(rows, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def hub_revision() -> str:
    from huggingface_hub import HfApi

    return HfApi().dataset_info(DATASET_ID).sha


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-revision", action="store_true",
                        help="Print the current Hub commit of the dataset repository")
    args = parser.parse_args()
    if args.print_revision:
        print(hub_revision())
