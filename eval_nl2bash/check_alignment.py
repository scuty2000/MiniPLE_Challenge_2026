"""Check that HF NL2SH-ALFA test row i is icalfa task i.

icalfa addresses a task by a global index that `icalfa.main.index_to_img`
maps to (position, image); the task text comes from
`icalfa/assets/datasets/nl2bash_fs_{1..5}.json`. This script rebuilds the
global order with that same function and compares, row by row,
`nl` with `query`, `bash` with `gold`, `bash2` with `gold2`, and difficulty.
Only `query`/`nl` alignment is a hard requirement; the other fields are
reported because the scorer compares predictions with `gold` (not HF `bash`).

Exit code 0 only if every `nl` equals its `query` exactly.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_nl2bash import env_info, nl2sh_data
from eval_nl2bash.nl2sh_data import normalize_ws


def icalfa_tasks() -> list[dict]:
    from icalfa.main import index_to_img

    base = env_info.icalfa_package_dir() / "assets" / "datasets"
    files = [json.loads((base / f"nl2bash_fs_{i}.json").read_text(encoding="utf-8"))
             for i in range(1, 6)]
    total = sum(len(f) for f in files)
    tasks = []
    for index in range(total):
        pos, img = index_to_img(index)
        tasks.append({"index": index, "image": img, "position": pos, **files[img][pos]})
    return tasks


def compare(hf_rows: list[dict], tasks: list[dict]) -> dict:
    fields = [("nl", "query"), ("bash", "gold"), ("bash2", "gold2"), ("difficulty", "difficulty")]
    report = {"n_hf": len(hf_rows), "n_icalfa": len(tasks), "fields": {}}
    for hf_key, ic_key in fields:
        exact, ws_only, mismatches = 0, 0, []
        for hf, ic in zip(hf_rows, tasks):
            a, b = hf[hf_key], ic.get(ic_key)
            if a == b:
                exact += 1
            elif isinstance(a, str) and isinstance(b, str) and normalize_ws(a) == normalize_ws(b):
                ws_only += 1
                mismatches.append({"index": hf["index"], "kind": "whitespace", "hf": a, "icalfa": b})
            else:
                mismatches.append({"index": hf["index"], "kind": "different", "hf": a, "icalfa": b})
        report["fields"][f"{hf_key}~{ic_key}"] = {"exact": exact, "whitespace_only": ws_only,
                                                 "different": len(mismatches) - ws_only,
                                                 "mismatches": mismatches}
    nl = report["fields"]["nl~query"]
    report["aligned"] = len(hf_rows) == len(tasks) and nl["exact"] == len(hf_rows)
    # A shifted alignment would show up as near-zero matches; also report the
    # best global shift as a diagnostic in case the check fails.
    if not report["aligned"]:
        queries = [t["query"] for t in tasks]
        best = max(range(-10, 11), key=lambda s: sum(
            1 for i, r in enumerate(hf_rows) if 0 <= i + s < len(queries) and r["nl"] == queries[i + s]))
        report["best_shift_diagnostic"] = best
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", default=None, help="Override the pinned dataset revision")
    args = parser.parse_args()
    hf_rows = nl2sh_data.load_test(args.revision)
    tasks = icalfa_tasks()
    report = compare(hf_rows, tasks)
    report["dataset"] = {"id": nl2sh_data.DATASET_ID,
                         "revision": args.revision or nl2sh_data.DATASET_REVISION,
                         "test_rows_sha256": nl2sh_data.rows_sha256(hf_rows)}
    report["icalfa"] = env_info.icalfa_integrity()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for name, block in report["fields"].items():
        print(f"{name:22s} exact={block['exact']:3d} whitespace_only={block['whitespace_only']:3d} "
              f"different={block['different']:3d}")
    print("ALIGNED" if report["aligned"] else "NOT ALIGNED: see " + str(args.out))
    return 0 if report["aligned"] else 1


if __name__ == "__main__":
    sys.exit(main())
