"""Independent leakage audit of feature/data's training pool against every held-out set.

feature/data decontaminates with word-token Jaccard (prompt >= 0.80, command
>= 0.90, length-ratio guard 0.70). This audit re-checks the SAME frozen files
with the evaluation branch's stricter lexical matcher (leakage.py: exact after
normalization, or character 3-gram Jaccard >= 0.7 on nl and on commands)
against:
  alfa_icalfa   ALFA test rows icalfa scores (NL2SH-ALFA @ aa717c6)
  test_alfa     ALFA test @ a99cb57 (feature/data's copy; 5 rows differ)
  test_nl2bash  NL2Bash official test
  dev           NL2Bash dev (model selection)
It reads the data and writes a report; it never modifies any split. Flagged
rows are evidence for the data owner, who decides what to remove.

    python -m eval_nl2bash.audit_training_arms --data-dir <processed> \
        --out-dir eval_nl2bash/results/data_audit
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_nl2bash import data_splits, leakage, nl2sh_data

ARMS = ("train_curated", "train_control_matched", "train_clean")


def touched_indices(audit_dir: Path, heldout: str, arms: tuple[str, ...] = ARMS[:2]) -> set[int]:
    """Held-out positions near-duplicated (by this audit) by a row of any of `arms`."""
    out = set()
    with open(Path(audit_dir) / "audit_matches.jsonl", encoding="utf-8") as handle:
        for line in handle:
            m = json.loads(line)
            if m["heldout"] == heldout and set(m["arms"]) & set(arms):
                out.add(m["heldout_index"])
    return out


def subset_ce(per_example: list[list[float]], exclude: set[int]) -> dict:
    """Token-weighted CE on held-out positions not in `exclude`."""
    kept = [p for i, p in enumerate(per_example) if i not in exclude]
    tokens = sum(c for _, c in kept)
    return {"ce": sum(s for s, _ in kept) / tokens if tokens else None,
            "examples": len(kept), "excluded": len(per_example) - len(kept), "supervised_tokens": tokens}


def heldout_sets(path) -> dict[str, list[dict]]:
    return {"alfa_icalfa": nl2sh_data.load_test(),
            "test_alfa": data_splits.load_split("test_alfa", path),
            "test_nl2bash": data_splits.load_split("test_nl2bash", path),
            "dev": data_splits.load_split("dev", path)}


def audit(pool: list[dict], heldout: dict[str, list[dict]]) -> dict[str, dict]:
    return {name: leakage.find_test_leakage(pool, rows) for name, rows in heldout.items()}


def summarize(hits: dict[str, dict], arm_ids: dict[str, set], heldout: dict[str, list[dict]]) -> dict:
    out = {}
    for arm, ids in arm_ids.items():
        out[arm] = {"rows": len(ids)}
        for name, h in hits.items():
            flagged = {tid: ms for tid, ms in h.items() if tid in ids}
            reasons = collections.Counter(m["reason"] for ms in flagged.values() for m in ms)
            out[arm][name] = {"flagged_rows": len(flagged),
                              "heldout_items_touched": len({m["test_index"] for ms in flagged.values() for m in ms}),
                              "of_heldout": len(heldout[name]),
                              "matches_by_reason": dict(sorted(reasons.items())),
                              "exact_rows": sum(any(m["reason"].startswith("exact") for m in ms)
                                                for ms in flagged.values())}
        union = set().union(*({t for t in h if t in ids} for h in hits.values()))
        out[arm]["any_heldout_flagged_rows"] = len(union)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    pool = data_splits.load_split("train_clean", args.data_dir)
    arm_ids = {arm: {r["id"] for r in data_splits.load_split(arm, args.data_dir)} for arm in ARMS}
    held = heldout_sets(args.data_dir)
    hits = audit(pool, held)
    summary = summarize(hits, arm_ids, held)
    by_id = {r["id"]: r for r in pool}
    details = []
    for name, h in hits.items():
        rows = {t["index"]: t for t in held[name]}
        for tid, ms in sorted(h.items()):
            for m in ms:
                details.append({"heldout": name, "train_id": tid,
                                "arms": [a for a in ARMS[:2] if tid in arm_ids[a]],
                                "reason": m["reason"], "similarity": m["similarity"], "field": m["field"],
                                "train_nl": by_id[tid]["nl"], "train_bash": by_id[tid]["bash"],
                                "heldout_index": m["test_index"],
                                "heldout_text": rows[m["test_index"]][m["field"]]})
    meta = {"matcher": {"ngram": leakage.NGRAM, "nl_jaccard": leakage.NL_THRESHOLD,
                        "cmd_jaccard": leakage.CMD_THRESHOLD},
            "files_sha256": {n: data_splits.EXPECTED_SHA256[n] for n in
                             ("train_clean", "train_curated", "train_control_matched", "test_alfa",
                              "test_nl2bash", "dev")},
            "alfa_icalfa_revision": nl2sh_data.DATASET_REVISION}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "audit_summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=2) + "\n")
    with open(args.out_dir / "audit_matches.jsonl", "w", encoding="utf-8") as handle:
        for d in details:
            handle.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
