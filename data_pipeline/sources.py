from __future__ import annotations

import csv
import hashlib
import json
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable

from .common import sha256_file, write_json
from .text import first_utility

NL2BASH_ZIP_URL = "https://www.dropbox.com/s/wy7uahzbir7lrq1/nl2bash.zip?dl=1"
NL2BASH_ZIP_SHA256 = "1f84e2b29d51811555d2a65dd42651e60588789db3854db5d4992f83dd409a40"
NL2BASH_RAW_COMMIT = "d6b9f5bdff45621d190134e31ab63b7bf7002190"
NL2BASH_RAW_ALL_NL_URL = (
    f"https://raw.githubusercontent.com/TellinaTool/nl2bash/{NL2BASH_RAW_COMMIT}/data/bash/all.nl"
)
NL2BASH_RAW_ALL_CM_URL = (
    f"https://raw.githubusercontent.com/TellinaTool/nl2bash/{NL2BASH_RAW_COMMIT}/data/bash/all.cm"
)
NL2BASH_RAW_ALL_NL_SHA256 = "1db0c529c350b463919624550b8f5882a97c42ad5051c7d49fbc496bc4e8b770"
NL2BASH_RAW_ALL_CM_SHA256 = "3a72eaced7fa14a0938354cefc42b2dcafb2d47297102f1279086e18c3abe57e"

# Hub commit whose test split is byte-for-byte the task data used by icalfa
# 0.3.6 (the benchmark scorer). It is also the revision used by
# eval_nl2bash.nl2sh_data. The later revisions a99cb578/6cbd6af5 change five
# test rows; train.csv is identical at all three revisions.
ALFA_REVISION = "aa717c642bea32c8eca775d9a29108f405c90716"
ALFA_TRAIN_URL = (
    f"https://huggingface.co/datasets/westenfelder/NL2SH-ALFA/resolve/{ALFA_REVISION}/train.csv"
)
ALFA_TEST_URL = (
    f"https://huggingface.co/datasets/westenfelder/NL2SH-ALFA/resolve/{ALFA_REVISION}/test.csv"
)
ALFA_TRAIN_SHA256 = "f45ada6ba1f0f78c26a5859e827b27c12f17dd1fb131c783dd43ebc580a3afc0"
ALFA_TEST_SHA256 = "69bb88d7d4b5f6c19dcbfe3cc56f7ce00f314d6759882e97ee4b637d1357df40"
# Content hash of the 300 loaded test rows exactly as eval_nl2bash.nl2sh_data
# builds them: {"index", "nl", "bash", "bash2", "difficulty"}.
ALFA_TEST_ROWS_SHA256 = "fba60f519455c8c5bd7a54294618360f531ba5c0e537f0e0a19207d7fe0f8510"

EXPECTED_COUNTS = {
    ("nl2bash", "train"): 8090,
    ("nl2bash", "dev"): 609,
    ("nl2bash", "test"): 606,
    ("alfa", "train"): 40639,
    ("alfa", "test"): 300,
}

DIFFICULTY_NAMES = {"0": "easy", "1": "medium", "2": "hard"}


@dataclass(frozen=True, slots=True)
class Record:
    id: str
    source: str
    source_split: str
    nl: str
    bash: str
    provenance: str
    utility: str
    bash2: str | None = None
    difficulty: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if payload["bash2"] is None:
            payload.pop("bash2")
        if payload["difficulty"] is None:
            payload.pop("difficulty")
        return payload


def _download(
    url: str,
    destination: Path,
    expected_sha256: str,
    *,
    timeout: int = 120,
) -> None:
    if destination.exists() and sha256_file(destination) == expected_sha256:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "miniple-nl2bash-data/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        with destination.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    actual = sha256_file(destination)
    if actual != expected_sha256:
        destination.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA256 mismatch for {url}\n  expected {expected_sha256}\n  actual   {actual}"
        )


def _extract_nl2bash(zip_path: Path, raw_dir: Path) -> Path:
    extracted = raw_dir / "nl2bash_extracted"
    expected = extracted / "nl2bash" / "train.json"
    if expected.exists():
        return extracted
    extracted.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(extracted)
    if not expected.exists():
        raise RuntimeError(f"NL2Bash archive did not contain {expected}")
    return extracted


def download_sources(
    raw_dir: str | Path,
    *,
    nl2bash_zip: str | Path | None = None,
) -> dict[str, Any]:
    """Download and verify all pinned sources, writing a provenance manifest."""

    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    zip_path = raw_dir / "nl2bash.zip"
    if nl2bash_zip is not None:
        local_zip = Path(nl2bash_zip)
        if not local_zip.exists():
            raise FileNotFoundError(local_zip)
        shutil.copy2(local_zip, zip_path)
        if sha256_file(zip_path) != NL2BASH_ZIP_SHA256:
            raise RuntimeError(f"Local NL2Bash archive has an unexpected hash: {local_zip}")
    _download(NL2BASH_ZIP_URL, zip_path, NL2BASH_ZIP_SHA256)
    _extract_nl2bash(zip_path, raw_dir)

    alfa_train = raw_dir / "alfa_train.csv"
    alfa_test = raw_dir / "alfa_test.csv"
    _download(ALFA_TRAIN_URL, alfa_train, ALFA_TRAIN_SHA256)
    _download(ALFA_TEST_URL, alfa_test, ALFA_TEST_SHA256)

    raw_all_nl = raw_dir / "nl2bash_raw_all.nl"
    raw_all_cm = raw_dir / "nl2bash_raw_all.cm"
    _download(NL2BASH_RAW_ALL_NL_URL, raw_all_nl, NL2BASH_RAW_ALL_NL_SHA256)
    _download(NL2BASH_RAW_ALL_CM_URL, raw_all_cm, NL2BASH_RAW_ALL_CM_SHA256)

    manifest = {
        "sources": [
            {
                "name": "nl2bash_official_splits",
                "url": NL2BASH_ZIP_URL,
                "sha256": NL2BASH_ZIP_SHA256,
                "bytes": zip_path.stat().st_size,
                "local_path": str(zip_path),
                "license": "MIT (data/bash/LICENSE in TellinaTool/nl2bash)",
                "notes": "Official 8090/609/606 JSON splits used by the HF loading script.",
            },
            {
                "name": "nl2bash_raw_corpus",
                "repository": "TellinaTool/nl2bash",
                "revision": NL2BASH_RAW_COMMIT,
                "files": {
                    "all.nl": {
                        "url": NL2BASH_RAW_ALL_NL_URL,
                        "sha256": NL2BASH_RAW_ALL_NL_SHA256,
                        "bytes": raw_all_nl.stat().st_size,
                    },
                    "all.cm": {
                        "url": NL2BASH_RAW_ALL_CM_URL,
                        "sha256": NL2BASH_RAW_ALL_CM_SHA256,
                        "bytes": raw_all_cm.stat().st_size,
                    },
                },
                "notes": "Line-aligned raw corpus, used for cross-checks only.",
            },
            {
                "name": "nl2sh_alfa",
                "repository": "westenfelder/NL2SH-ALFA",
                "revision": ALFA_REVISION,
                "files": {
                    "train.csv": {
                        "url": ALFA_TRAIN_URL,
                        "sha256": ALFA_TRAIN_SHA256,
                        "bytes": alfa_train.stat().st_size,
                    },
                    "test.csv": {
                        "url": ALFA_TEST_URL,
                        "sha256": ALFA_TEST_SHA256,
                        "bytes": alfa_test.stat().st_size,
                    },
                },
                "license": "MIT",
                "notes": (
                    "Revision aa717c64 is the test split used by icalfa 0.3.6; "
                    "InterCode-ALFA uses test.csv as its 300-prompt / 600-command benchmark. "
                    "Train has 40,639 rows and is byte-identical at aa717c64 and a99cb578."
                ),
            },
        ]
    }
    write_json(raw_dir / "source_manifest.json", manifest)
    return manifest


def _validate_count(source: str, split: str, records: list[Record]) -> None:
    expected = EXPECTED_COUNTS[(source, split)]
    if len(records) != expected:
        raise RuntimeError(
            f"Unexpected {source}/{split} count: expected {expected:,}, got {len(records):,}"
        )


def load_nl2bash_splits(raw_dir: str | Path) -> dict[str, list[Record]]:
    raw_dir = Path(raw_dir)
    base = raw_dir / "nl2bash_extracted" / "nl2bash"
    result: dict[str, list[Record]] = {}
    for split in ("train", "dev", "test"):
        path = base / f"{split}.json"
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open("r", encoding="utf-8") as handle:
            rows = json.load(handle)
        records: list[Record] = []
        for index, row in enumerate(rows):
            nl = str(row.get("nl", "")).strip()
            bash = str(row.get("bash", "")).strip()
            if not nl or not bash:
                raise ValueError(f"Empty NL2Bash field at {path}:{index}")
            records.append(
                Record(
                    id=f"nl2bash:{split}:{index:06d}",
                    source="nl2bash",
                    source_split=split,
                    nl=nl,
                    bash=bash,
                    provenance=f"nl2bash.zip:nl2bash/{split}.json",
                    utility=first_utility(bash),
                )
            )
        _validate_count("nl2bash", split, records)
        result[split] = records
    return result


def _alfa_rows_sha256(rows: list[dict[str, str]]) -> str:
    """Content hash matching eval_nl2bash.nl2sh_data.rows_sha256 for test rows."""
    payload = [
        {
            "index": index,
            "nl": str(row.get("nl", "")).strip(),
            "bash": str(row.get("bash", "")).strip(),
            "bash2": str(row.get("bash2", "")).strip(),
            "difficulty": int(str(row.get("difficulty", "")).strip()),
        }
        for index, row in enumerate(rows)
    ]
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _load_alfa_csv(path: Path, split: str) -> list[Record]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if split == "test":
        actual = _alfa_rows_sha256(rows)
        if actual != ALFA_TEST_ROWS_SHA256:
            raise RuntimeError(
                "ALFA test rows do not match the icalfa 0.3.6 test content\n"
                f"  expected {ALFA_TEST_ROWS_SHA256}\n  actual   {actual}"
            )
    records: list[Record] = []
    for index, row in enumerate(rows):
        nl = str(row.get("nl", "")).strip()
        bash = str(row.get("bash", "")).strip()
        if not nl or not bash:
            raise ValueError(f"Empty ALFA field at {path}:{index + 1}")
        bash2 = str(row.get("bash2", "")).strip() or None
        difficulty_raw = str(row.get("difficulty", "")).strip()
        difficulty = DIFFICULTY_NAMES.get(difficulty_raw, difficulty_raw or None)
        records.append(
            Record(
                id=f"alfa:{split}:{index:06d}",
                source="alfa",
                source_split=split,
                nl=nl,
                bash=bash,
                bash2=bash2,
                difficulty=difficulty,
                provenance=f"NL2SH-ALFA@{ALFA_REVISION}:{split}.csv",
                utility=first_utility(bash),
            )
        )
    _validate_count("alfa", split, records)
    return records


def load_alfa_splits(raw_dir: str | Path) -> dict[str, list[Record]]:
    raw_dir = Path(raw_dir)
    return {
        "train": _load_alfa_csv(raw_dir / "alfa_train.csv", "train"),
        "test": _load_alfa_csv(raw_dir / "alfa_test.csv", "test"),
    }


def load_all_sources(raw_dir: str | Path) -> dict[str, list[Record]]:
    nl2bash = load_nl2bash_splits(raw_dir)
    alfa = load_alfa_splits(raw_dir)
    return {
        "nl2bash_train": nl2bash["train"],
        "nl2bash_dev": nl2bash["dev"],
        "nl2bash_test": nl2bash["test"],
        "alfa_train": alfa["train"],
        "alfa_test": alfa["test"],
    }


def iter_all(records: Iterable[Record]) -> Iterable[dict[str, Any]]:
    for record in records:
        yield record.to_dict()
