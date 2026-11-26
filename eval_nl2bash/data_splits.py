"""Read-only access to the frozen splits built by feature/data (prepare_nl2bash_data.py).

These are the team's authoritative splits (docs/data/nl2bash/provenance.md):
  dev            NL2Bash official dev, decontaminated vs both tests -> model selection
  test_alfa      NL2SH-ALFA test @ a99cb57 (300)                    -> see note below
  test_nl2bash   NL2Bash official test (606)                        -> secondary test
  train_*        training arms (never read by evaluation except for audits)

The JSONL files are not committed; rebuild them with
    python prepare_nl2bash_data.py download --raw-dir <raw>
    python prepare_nl2bash_data.py build --raw-dir <raw> --out-dir <processed>
and point --data-dir / $MINIPLE_NL2BASH_DATA at <processed>. Every file is
checked against the SHA256 published by feature/data; a mismatch is fatal.

Note on ALFA: icalfa 0.3.6 scores against the task data of NL2SH-ALFA
revision aa717c6, which differs from test_alfa (a99cb57) on rows 38, 100,
150, 190, 284. Generation and icalfa scoring therefore use the icalfa-aligned
rows (nl2sh_data.load_test); test_alfa is used for cross-checks and audits.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from eval_nl2bash.common import REPO_ROOT, sha256_file

# From feature/data docs/data/nl2bash/provenance.md (pipeline code revision
# 25f1663f, seed 1337); reproduced byte-for-byte on 2026-11-26 (LEDGER.md).
EXPECTED_SHA256 = {
    "dev": "904b50a7dc3ec6767b82e8ad87c9589f8cc39f753210271de4ce14b1d922e574",
    "test_alfa": "52f3bd522af2c3d3e8735e4469b6498add625a8109e1d3e3dcf30a68b4a3597d",
    "test_nl2bash": "9b3d8f5f483911b27e483b9519b96dbed5b030270409a53ecc6d4ddaf40351fd",
    "train_alfa_only": "ad806afe56d34e5c9dbdfbb94b7c3daa1d0e5d11f82fbdef139dece0d209cbca",
    "train_clean": "251bd41853c64402fd6938254d9228e83042e7fb40d9a8b55370546b8b508d9c",
    "train_clean_lenient": "6572f19bdf0b08529b742dff81d410ac4cdad4361254f740664202d0822f90df",
    "train_control_matched": "7c51d55b6365ce026be0949ed70a100db1d08c80ff5f91c9c6d01e82108c8c28",
    "train_curated": "a146719ffc38f4658c4453822e96b15b260cca4d923e23637312316515d85add",
    "train_nl2bash_only": "9e31a50d2e55b0c601424ce2c9fedfb9145fdddd5831e80ae86cbcfddd540f25",
}
EXPECTED_ROWS = {"dev": 573, "test_alfa": 300, "test_nl2bash": 606, "train_clean": 41506,
                 "train_curated": 30271, "train_control_matched": 26595}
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
