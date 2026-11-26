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
# Hub commit of the dataset repository (last modified 2026-02-28), read on
# 2026-11-26 with `python -m eval_nl2bash.nl2sh_data --print-revision`.
DATASET_REVISION: str | None = "a99cb5784cf5c2a42b1cc26c1903d9c3b35206ba"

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
