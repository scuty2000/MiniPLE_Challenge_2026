"""Read-only access to the frozen splits built by feature/data (prepare_nl2bash_data.py).

These are the team's authoritative splits (docs/data/nl2bash/provenance.md):
  dev            NL2Bash official dev, decontaminated vs both tests -> model selection
  test_alfa      NL2SH-ALFA test @ aa717c6 (300)                    -> icalfa-aligned test
  test_nl2bash   NL2Bash official test (606)                        -> secondary test
  train_*        training arms (never read by evaluation except for audits)

The JSONL files are not committed; rebuild them with
    python prepare_nl2bash_data.py download --raw-dir <raw>
    python prepare_nl2bash_data.py build --raw-dir <raw> --out-dir <processed>
and point --data-dir / $MINIPLE_NL2BASH_DATA at <processed>. Every file is
checked against the SHA256 published by feature/data; a mismatch is fatal.

Note on ALFA: `feature/sft` regenerated test_alfa at NL2SH-ALFA revision
aa717c6, so it is byte-for-byte the 300-task test scored by icalfa 0.3.6.
The old a99cb57 copy and the retired val/exclude split are not used.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from eval_nl2bash.common import REPO_ROOT, sha256_file

# From feature/data docs/data/nl2bash/provenance.md (pipeline code revision
# 25f1663f, seed 1337); reproduced byte-for-byte on 2026-11-26 (LEDGER.md).
EXPECTED_SHA256 = {
    "dev": "254d76d4d2676c4ef3ed94470d70fe5cb891edfe6a7a515dffcbb6342f9bd728",
    "test_alfa": "164f3fd20d35bb633585024f68c9eb73f4ba055ec59401e4590d5797bbf450f4",
    "test_nl2bash": "9b3d8f5f483911b27e483b9519b96dbed5b030270409a53ecc6d4ddaf40351fd",
    "train_alfa_only": "cb5192071b68b92da566583ab229f05ed192ddfbaac2c55dd18fa855aa930a11",
    "train_clean": "d029a20eb304ae15ab16f6112e9f471b8305c01c7f9c3e52d29f3bb525d01268",
    "train_clean_lenient": "5fc4b3990bfa0983b03de2b04d76f121e5c9eb57696ce75d5e7efb5ebae42c26",
    "train_control_matched": "08cea97c2cf911bae102765fef53965541732a65c291b4dcf774243a83511104",
    "train_curated": "bfe0b11e97e08ce32b28c122ae9541a0d2a1851f4619b3eadaf8e8caa1a47111",
    "train_nl2bash_only": "e76b424689e88c1536bebb8a44687318d5972263704ff95e757219e93e97e07c",
}
EXPECTED_ROWS = {"dev": 526, "test_alfa": 300, "test_nl2bash": 606, "train_clean": 35661,
                 "train_curated": 27899, "train_control_matched": 24777}
DEFAULT_DIR = REPO_ROOT / "data" / "nl2bash" / "processed"


def data_dir(path: str | Path | None = None) -> Path:
    return Path(path or os.environ.get("MINIPLE_NL2BASH_DATA") or DEFAULT_DIR)


def split_path(name: str, path: str | Path | None = None) -> Path:
    if name not in EXPECTED_SHA256:
        raise ValueError(f"unknown split {name!r}")
    return data_dir(path) / f"{name}.jsonl"


def load_split(name: str, path: str | Path | None = None) -> list[dict]:
    """Rows of a frozen split, in file order, with an added positional `index`."""
    p = split_path(name, path)
    if not p.exists():
        raise SystemExit(f"{p} missing: rebuild the feature/data splits (see data_splits.py)")
    digest = sha256_file(p)
    if digest != EXPECTED_SHA256[name]:
        raise SystemExit(f"{p}: sha256 {digest} != published {EXPECTED_SHA256[name]}")
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if name in EXPECTED_ROWS and len(rows) != EXPECTED_ROWS[name]:
        raise SystemExit(f"{p}: {len(rows)} rows, expected {EXPECTED_ROWS[name]}")
    for i, r in enumerate(rows):
        r["index"] = i
    return rows


def split_info(name: str, path: str | Path | None = None) -> dict:
    return {"split": name, "file": f"{name}.jsonl", "sha256": EXPECTED_SHA256[name],
            "source": "feature/data prepare_nl2bash_data.py"}


def alfa_train_row(record_id: str) -> int | None:
    """HF row position of an ALFA train record id like 'alfa:train:000123'."""
    parts = record_id.split(":")
    return int(parts[2]) if len(parts) == 3 and parts[:2] == ["alfa", "train"] else None
