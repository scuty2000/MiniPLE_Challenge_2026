"""Build the frozen validation split and the train exclusion list (phase 2).

Rules (see splits/README.md for the rationale):

1. Test leakage: every train pair that matches a test pair exactly or
   near-duplicately (leakage.py) goes to train_exclude_ids with reason
   `test_*`. The test split is never modified.
2. Validation candidates: train pairs that are not test-leaked and whose
   normalized nl AND normalized command each occur exactly once in train
   (so no other train pair shares either, and none is shared with test).
3. Validation: VAL_SIZE candidates drawn with random.Random(VAL_SEED).sample
   from the candidate ids sorted ascending.
4. Near duplicates of validation pairs among the remaining train pairs
   (same thresholds as for test) go to train_exclude_ids with reason `val_*`,
   so validation is held out from training exactly as strictly as test.

Training set = train ids - val_ids - train_exclude_ids.

Ids are row positions of the train config at nl2sh_data.DATASET_REVISION.

    python -m eval_nl2bash.make_splits --out-dir eval_nl2bash/splits
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_nl2bash import leakage, nl2sh_data
from eval_nl2bash.leakage import ngrams, norm_cmd, norm_nl, similar_pairs

VAL_SIZE = 1000
VAL_SEED = 1337


def validation_candidates(train: list[dict], excluded: set[int]) -> list[int]:
    nl_count = collections.Counter(norm_nl(r["nl"]) for r in train)
    cmd_count = collections.Counter(norm_cmd(r["bash"]) for r in train)
    return sorted(r["id"] for r in train
                  if r["id"] not in excluded
                  and nl_count[norm_nl(r["nl"])] == 1
                  and cmd_count[norm_cmd(r["bash"])] == 1)


def sample_validation(candidates: list[int], size: int = VAL_SIZE, seed: int = VAL_SEED) -> list[int]:
    if len(candidates) < size:
        raise ValueError(f"Only {len(candidates)} validation candidates for {size} requested")
    return sorted(random.Random(seed).sample(sorted(candidates), size))


def val_near_duplicates(train: list[dict], val_ids: list[int], *,
                        nl_threshold: float = leakage.NL_THRESHOLD,
                        cmd_threshold: float = leakage.CMD_THRESHOLD) -> dict[int, list[dict]]:
    """Remaining-train ids near-duplicating a validation pair, with evidence."""
    by_id = {r["id"]: r for r in train}
    val_set = set(val_ids)
    rest = [r for r in train if r["id"] not in val_set]
    hits: dict[int, list[dict]] = {}
    for field, norm, threshold, reason in (("nl", norm_nl, nl_threshold, "val_near_nl"),
                                           ("bash", norm_cmd, cmd_threshold, "val_near_cmd")):
        queries = [ngrams(norm(by_id[v][field])) for v in val_ids]
        pool = [ngrams(norm(r[field])) for r in rest]
        for i, j, s in similar_pairs(queries, pool, threshold):
            hits.setdefault(rest[j]["id"], []).append(
                {"reason": reason, "val_id": val_ids[i], "field": field, "similarity": round(s, 4)})
    return hits


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def build(train: list[dict], test: list[dict]) -> dict:
    test_hits = leakage.find_test_leakage(train, test)
    for matches in test_hits.values():
        for m in matches:
            m["reason"] = "test_" + m["reason"]
    candidates = validation_candidates(train, set(test_hits))
    val_ids = sample_validation(candidates)
    val_hits = val_near_duplicates(train, val_ids)
    # By rule 2 no remaining train pair shares a normalized nl/cmd with a
    # validation pair, so every val hit here is a non-exact near duplicate.
    exclude = {tid: list(ms) for tid, ms in test_hits.items()}  # copy: never alias test_hits
    for tid, matches in val_hits.items():
        exclude.setdefault(tid, []).extend(matches)
    return {"test_hits": test_hits, "candidates": candidates, "val_ids": val_ids,
            "val_hits": val_hits, "exclude": exclude}


def write_outputs(result: dict, train: list[dict], test: list[dict], out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_id = {r["id"]: r for r in train}
    val_rows = [by_id[i] for i in result["val_ids"]]
    exclude_ids = sorted(result["exclude"])
    assert not set(exclude_ids) & set(result["val_ids"])
    common = {"dataset": nl2sh_data.DATASET_ID, "revision": nl2sh_data.DATASET_REVISION,
              "id_definition": "row position in the 'train' config (split 'train') at revision",
              "n_train_rows": len(train)}
    reasons = collections.Counter(m["reason"] for ms in result["exclude"].values() for m in ms)
    ids_by_reason = {r: sorted({tid for tid, ms in result["exclude"].items()
                                for m in ms if m["reason"] == r}) for r in sorted(reasons)}
    val_doc = {**common, "seed": VAL_SEED, "size": VAL_SIZE,
               "n_candidates": len(result["candidates"]),
               "rows_sha256": sha256_json(val_rows), "ids": result["val_ids"]}
    excl_doc = {**common,
                "thresholds": {"ngram": leakage.NGRAM, "nl_jaccard": leakage.NL_THRESHOLD,
                               "cmd_jaccard": leakage.CMD_THRESHOLD},
                "n_ids": len(exclude_ids),
                "n_ids_test_leakage": len(result["test_hits"]),
                "n_ids_val_near_duplicate_only": len(set(result["val_hits"]) - set(result["test_hits"])),
                "ids_by_reason": ids_by_reason, "ids": exclude_ids}
    training = len(train) - len(result["val_ids"]) - len(exclude_ids)
    (out_dir / "val_ids.json").write_text(json.dumps(val_doc, indent=1) + "\n")
    (out_dir / "train_exclude_ids.json").write_text(json.dumps(excl_doc, indent=1) + "\n")

    test_by_index = {t["index"]: t for t in test}
    report = []
    for tid in exclude_ids:
        r = by_id[tid]
        entry = {"train_id": tid, "nl": r["nl"], "bash": r["bash"], "matches": []}
        for m in result["exclude"][tid]:
            m = dict(m)
            if "test_index" in m:
                t = test_by_index[m["test_index"]]
                m["test_text"] = t[m["field"]]
            else:
                m["val_text"] = by_id[m["val_id"]][m["field"]]
            entry["matches"].append(m)
        report.append(entry)
    stats = {"n_train": len(train), "n_test": len(test),
             "excluded_train_ids": len(exclude_ids), "val_ids": len(result["val_ids"]),
             "training_rows_remaining": training,
             "test_tasks_with_any_train_match": len({m["test_index"]
                                                     for ms in result["test_hits"].values()
                                                     for m in ms}),
             "matches_by_reason": dict(sorted(reasons.items())),
             "val_candidates": len(result["candidates"])}
    (out_dir / "leakage_report.json").write_text(
        json.dumps({"stats": stats, "flagged": report}, indent=1, ensure_ascii=False) + "\n")
    sums = {name: hashlib.sha256((out_dir / name).read_bytes()).hexdigest()
            for name in ("val_ids.json", "train_exclude_ids.json", "leakage_report.json")}
    (out_dir / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sums.items()))
    return {"stats": stats, "sha256": sums}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    train, test = nl2sh_data.load_train(), nl2sh_data.load_test()
    summary = write_outputs(build(train, test), train, test, args.out_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
