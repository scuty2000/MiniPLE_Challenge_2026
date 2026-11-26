"""Exclude the frozen SFT evaluation split from every training pool.

`eval_nl2bash/splits/val_ids.json` and `train_exclude_ids.json` are 0-based row
positions in the ALFA train config at the pinned revision. The evaluation code
declared its contamination rules before any model output existed:

* exact match after its `norm_nl` / `norm_cmd` normalization;
* character 3-gram Jaccard >= 0.7 for NL and for commands.

This module reuses those exact functions (`eval_nl2bash.leakage`) instead of
reimplementing the measure. It removes two things from training:

1. the ALFA train rows whose ids are in `val_ids` or `train_exclude_ids`;
2. every other training row (ALFA or NL2Bash) that is an exact or near
   duplicate of any of those held-out rows.

Point 2 is essential: NL2Bash contains paraphrases of ALFA prompts and
near-identical commands, so removing ids alone would still leak validation
content into SFT.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from eval_nl2bash.leakage import (
    CMD_THRESHOLD,
    NGRAM,
    NL_THRESHOLD,
    jaccard,
    ngrams,
    norm_cmd,
    norm_nl,
)

from .common import sha256_file
from .sources import ALFA_REVISION, EXPECTED_COUNTS, Record

DEFAULT_EVAL_SPLITS_DIR = Path(__file__).resolve().parents[1] / "eval_nl2bash" / "splits"
VAL_SIZE = 1000
EXCLUDE_SIZE = 1849


@dataclass(frozen=True, slots=True)
class EvalSplitIds:
    val_ids: tuple[int, ...]
    exclude_ids: tuple[int, ...]
    val_sha256: str
    exclude_sha256: str
    val_bytes: int
    exclude_bytes: int
    revision: str
    val_seed: int | None
    n_candidates: int | None

    @property
    def union(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.val_ids) | set(self.exclude_ids)))


def load_eval_split_ids(splits_dir: str | Path = DEFAULT_EVAL_SPLITS_DIR) -> EvalSplitIds:
    """Load and validate the frozen eval id lists."""
    splits_dir = Path(splits_dir)
    val_path = splits_dir / "val_ids.json"
    exclude_path = splits_dir / "train_exclude_ids.json"
    val_doc = json.loads(val_path.read_text(encoding="utf-8"))
    exclude_doc = json.loads(exclude_path.read_text(encoding="utf-8"))

    for name, doc in (("val_ids.json", val_doc), ("train_exclude_ids.json", exclude_doc)):
        if doc.get("revision") != ALFA_REVISION:
            raise RuntimeError(
                f"{name} is pinned to {doc.get('revision')!r}, expected {ALFA_REVISION!r}"
            )
        if doc.get("n_train_rows") != EXPECTED_COUNTS[("alfa", "train")]:
            raise RuntimeError(f"{name} has an unexpected n_train_rows")

    val_ids = tuple(sorted(int(value) for value in val_doc["ids"]))
    exclude_ids = tuple(sorted(int(value) for value in exclude_doc["ids"]))
    if len(val_ids) != VAL_SIZE:
        raise RuntimeError(f"Expected {VAL_SIZE} eval validation ids, got {len(val_ids)}")
    if len(exclude_ids) != EXCLUDE_SIZE:
        raise RuntimeError(f"Expected {EXCLUDE_SIZE} eval exclusion ids, got {len(exclude_ids)}")
    if set(val_ids) & set(exclude_ids):
        raise RuntimeError("eval validation and exclusion id lists overlap")

    return EvalSplitIds(
        val_ids=val_ids,
        exclude_ids=exclude_ids,
        val_sha256=sha256_file(val_path),
        exclude_sha256=sha256_file(exclude_path),
        val_bytes=val_path.stat().st_size,
        exclude_bytes=exclude_path.stat().st_size,
        revision=val_doc["revision"],
        val_seed=val_doc.get("seed"),
        n_candidates=val_doc.get("n_candidates"),
    )


def eval_heldout_records(
    alfa_train: Sequence[Record],
    ids: EvalSplitIds,
) -> list[Record]:
    """Return the val+exclude ALFA train rows, sorted by id."""
    by_index = {int(record.id.rsplit(":", 1)[1]): record for record in alfa_train}
    missing = [index for index in ids.union if index not in by_index]
    if missing:
        raise RuntimeError(f"Eval split ids missing from ALFA train: {missing[:10]}")
    return [by_index[index] for index in ids.union]


@dataclass(frozen=True, slots=True)
class EvalMatch:
    heldout_id: str
    field: str
    score: float


class _CharNGramIndex:
    """Exact char n-gram Jaccard lookup with a completeness-preserving index.

    For Jaccard >= t, a query shares at least t*|Q| of its n-grams. Therefore
    any true match shares at least one n-gram in any subset of size
    floor((1-t)*|Q|)+1. We probe the rarest such n-grams, union their posting
    lists, then verify the full Jaccard score. This cannot miss a match.
    """

    def __init__(
        self,
        items: Sequence[tuple[str, str, str]],
        *,
        threshold: float,
        ngram: int = NGRAM,
    ) -> None:
        self.threshold = threshold
        self.ngram = ngram
        self.rows: list[tuple[str, str, frozenset[str]]] = []
        self.index: dict[str, list[int]] = defaultdict(list)
        for heldout_id, field, text in items:
            grams = ngrams(text, ngram)
            self.rows.append((heldout_id, field, grams))
            for gram in grams:
                self.index[gram].append(len(self.rows) - 1)

    def find_best(self, text: str) -> EvalMatch | None:
        grams = ngrams(text, self.ngram)
        if not grams:
            return None
        keep = min(len(grams), int((1.0 - self.threshold) * len(grams)) + 1)
        rarest = sorted(grams, key=lambda gram: len(self.index.get(gram, ())))[:keep]
        candidates: set[int] = set()
        for gram in rarest:
            candidates.update(self.index.get(gram, ()))
        best: EvalMatch | None = None
        for index in candidates:
            heldout_id, field, other = self.rows[index]
            if min(len(grams), len(other)) < self.threshold * max(len(grams), len(other)):
                continue
            score = jaccard(grams, other)
            if score < self.threshold:
                continue
            if best is None or (score, heldout_id, field) > (
                best.score,
                best.heldout_id,
                best.field,
            ):
                best = EvalMatch(heldout_id=heldout_id, field=field, score=score)
        return best


class EvalHeldout:
    """Exact/near-duplicate lookup for the eval val+exclude rows."""

    def __init__(
        self,
        heldout: Sequence[Record],
        *,
        prompt_threshold: float = NL_THRESHOLD,
        command_threshold: float = CMD_THRESHOLD,
        ngram: int = NGRAM,
    ) -> None:
        self.prompt_exact: dict[str, list[str]] = defaultdict(list)
        self.command_exact: dict[str, list[str]] = defaultdict(list)
        prompt_items: list[tuple[str, str, str]] = []
        command_items: list[tuple[str, str, str]] = []
        for record in heldout:
            prompt = norm_nl(record.nl)
            self.prompt_exact[prompt].append(record.id)
            prompt_items.append((record.id, "nl", prompt))
            for field, command in (("bash", record.bash), ("bash2", record.bash2)):
                if not command:
                    continue
                normalized = norm_cmd(command)
                self.command_exact[normalized].append(record.id)
                command_items.append((record.id, field, normalized))
        for mapping in (self.prompt_exact, self.command_exact):
            for key in mapping:
                mapping[key] = sorted(set(mapping[key]))
        self.prompt_near = _CharNGramIndex(
            prompt_items, threshold=prompt_threshold, ngram=ngram
        )
        self.command_near = _CharNGramIndex(
            command_items, threshold=command_threshold, ngram=ngram
        )

    def check(self, record: Record) -> tuple[str, dict[str, object]] | None:
        prompt = norm_nl(record.nl)
        command = norm_cmd(record.bash)
        prompt_ids = self.prompt_exact.get(prompt)
        if prompt_ids:
            return "eval_exact_nl", {
                "match_id": prompt_ids[0],
                "field": "nl",
                "score": 1.0,
            }
        command_ids = self.command_exact.get(command)
        if command_ids:
            return "eval_exact_cmd", {
                "match_id": command_ids[0],
                "field": "bash",
                "score": 1.0,
            }
        near_prompt = self.prompt_near.find_best(prompt)
        if near_prompt is not None:
            return "eval_near_nl", {
                "match_id": near_prompt.heldout_id,
                "field": near_prompt.field,
                "score": near_prompt.score,
            }
        near_command = self.command_near.find_best(command)
        if near_command is not None:
            return "eval_near_cmd", {
                "match_id": near_command.heldout_id,
                "field": near_command.field,
                "score": near_command.score,
            }
        return None


def _id_split_maps(ids: EvalSplitIds) -> dict[str, str]:
    return {
        **{f"alfa:train:{index:06d}": "val" for index in ids.val_ids},
        **{f"alfa:train:{index:06d}": "exclude" for index in ids.exclude_ids},
    }


def classify_eval_leakage(
    record: Record,
    heldout: EvalHeldout,
    id_splits: dict[str, str],
) -> tuple[str, dict[str, object]] | None:
    """Return a removal reason for one record, or None if it is clean."""
    split = id_splits.get(record.id)
    if split is not None:
        return f"eval_id_{split}", {"match_id": record.id, "field": "id", "score": 1.0}
    return heldout.check(record)


def exclude_eval_splits(
    records: Iterable[Record],
    heldout: EvalHeldout,
    ids: EvalSplitIds,
) -> tuple[list[Record], list[dict[str, object]]]:
    """Remove id-listed ALFA rows and all content duplicates of val+exclude."""
    id_splits = _id_split_maps(ids)
    kept: list[Record] = []
    removals: list[dict[str, object]] = []
    for record in records:
        result = classify_eval_leakage(record, heldout, id_splits)
        if result is None:
            kept.append(record)
            continue
        reason, metadata = result
        removals.append({"id": record.id, "reason": reason, **metadata})
    return kept, removals


def find_eval_leakage(
    records: Iterable[Record],
    heldout: EvalHeldout,
    ids: EvalSplitIds,
) -> list[dict[str, object]]:
    """Return every remaining eval id/content hit without modifying `records`."""
    id_splits = _id_split_maps(ids)
    leaks: list[dict[str, object]] = []
    for record in records:
        result = classify_eval_leakage(record, heldout, id_splits)
        if result is not None:
            reason, metadata = result
            leaks.append({"id": record.id, "reason": reason, **metadata})
    return leaks


def eval_split_provenance(
    ids: EvalSplitIds,
    *,
    splits_dir: str | Path = DEFAULT_EVAL_SPLITS_DIR,
) -> dict[str, object]:
    """Manifest block describing the frozen eval id lists."""
    root = Path(__file__).resolve().parents[1]
    path = Path(splits_dir)
    try:
        display_path = str(path.resolve().relative_to(root))
    except ValueError:
        display_path = str(path)
    return {
        "splits_dir": display_path,
        "revision": ids.revision,
        "thresholds": {
            "ngram": NGRAM,
            "nl_jaccard": NL_THRESHOLD,
            "cmd_jaccard": CMD_THRESHOLD,
        },
        "val": {
            "file": "val_ids.json",
            "sha256": ids.val_sha256,
            "bytes": ids.val_bytes,
            "ids": len(ids.val_ids),
            "seed": ids.val_seed,
            "n_candidates": ids.n_candidates,
        },
        "exclude": {
            "file": "train_exclude_ids.json",
            "sha256": ids.exclude_sha256,
            "bytes": ids.exclude_bytes,
            "ids": len(ids.exclude_ids),
        },
        "union_ids": len(ids.union),
    }
