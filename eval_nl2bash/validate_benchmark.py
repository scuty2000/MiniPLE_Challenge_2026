"""Validate the icalfa judge without human labels (phase 1).

Three synthetic prediction sets are built from the hand-verified test split:

  gold     prediction = bash                 sanity check, expected ~100%
  alt      prediction = bash2                acceptance of a different correct
                                             command (recall of the judge)
  rotated  prediction = bash[(i+10) % 300]   a correct command for another task:
                                             false-positive rate, as in the
                                             NL2SH-ALFA paper's rotated pairs

Each set is scored in every requested mode with the unmodified icalfa scorer
(`icalfa_scorer.py`), sequentially. Results go to
<out-dir>/<set>/<mode>/ plus <out-dir>/validation_summary.{json,md}.

Steps:
  python -m eval_nl2bash.validate_benchmark build --out-dir D   # predictions only (no Docker)
  python -m eval_nl2bash.validate_benchmark score --out-dir D --modes tfidf embed
  python -m eval_nl2bash.validate_benchmark summarize --out-dir D
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_nl2bash import nl2sh_data

SETS = ("gold", "alt", "rotated")
ROTATION = 10


def build_sets(rows: list[dict]) -> dict[str, list[dict]]:
    n = len(rows)
    out = {name: [] for name in SETS}
    for row in rows:
        i = row["index"]
        common = {k: row[k] for k in ("index", "nl", "bash", "bash2", "difficulty")}
        out["gold"].append({**common, "prediction": row["bash"], "model": "oracle_bash"})
        out["alt"].append({**common, "prediction": row["bash2"], "model": "oracle_bash2"})
        src = (i + ROTATION) % n
        out["rotated"].append({**common, "prediction": rows[src]["bash"], "source_index": src,
                               "model": f"rotated_bash_plus_{ROTATION}"})
    return out


def cmd_build(args) -> int:
    rows = nl2sh_data.load_test(args.revision)
    sets = build_sets(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, preds in sets.items():
        path = args.out_dir / name / "predictions.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            for p in preds:
                handle.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"wrote {path} ({len(preds)} rows)")
    same_rot = sum(p["prediction"] == p["bash"] for p in sets["rotated"])
    same_alt = sum(p["prediction"] == p["bash"] for p in sets["alt"])
    meta = {"dataset": nl2sh_data.DATASET_ID,
            "revision": args.revision or nl2sh_data.DATASET_REVISION,
            "test_rows_sha256": nl2sh_data.rows_sha256(rows), "rotation": ROTATION,
            "rotated_identical_to_gold": same_rot, "alt_identical_to_gold": same_alt}
    (args.out_dir / "build_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    return 0


def cmd_score(args) -> int:
    from eval_nl2bash import icalfa_scorer

    worst = 0
    for name in args.sets:
        for mode in args.modes:
            argv = ["--predictions", str(args.out_dir / name / "predictions.jsonl"),
                    "--mode", mode, "--out-dir", str(args.out_dir / name / mode),
                    "--task-timeout", str(args.task_timeout)]
            print(f"=== {name} / {mode} ===", flush=True)
            worst = max(worst, icalfa_scorer.main(argv))
    return worst


def distinct_alt_block(out_dir: Path, mode: str, summary: dict) -> dict:
    from eval_nl2bash.icalfa_scorer import ScoreConfig, summarize

    preds = {}
    with open(out_dir / "alt" / "predictions.jsonl", encoding="utf-8") as handle:
        for line in handle:
            p = json.loads(line)
            preds[p["index"]] = p
    with open(out_dir / "alt" / mode / f"scores_{mode}.jsonl", encoding="utf-8") as handle:
        rows = [json.loads(l) for l in handle if l.strip()]
    rows = [r for r in rows if preds[r["index"]]["bash2"] != preds[r["index"]]["bash"]]
    return summarize(rows, ScoreConfig(mode, summary["eval_param"]))["overall"]


def cmd_summarize(args) -> int:
    table, md = {}, ["| set | mode | difficulty | n | correct | accuracy | 95% CI | benchmark errors |",
                     "|---|---|---|---:|---:|---:|---|---:|"]
    for name in SETS:
        for mode in ("embed", "tfidf"):
            path = args.out_dir / name / mode / f"summary_{mode}.json"
            if not path.exists():
                continue
            s = json.loads(path.read_text())
            table[f"{name}/{mode}"] = s
            blocks = ([("all", s["overall"])] + sorted(s["by_difficulty"].items())
                      + [("all minus revised rows", s["excluding_revised_rows"])])
            if name == "alt":
                # bash2 == bash on some rows: those measure nothing about recall.
                distinct = distinct_alt_block(args.out_dir, mode, s)
                s["alt_distinct_from_gold"] = distinct
                blocks.append(("bash2 != bash only", distinct))
            for diff, b in blocks:
                e = b["excluding_errors"]
                ci = e["ci95"]
                md.append(f"| {name} | {mode} | {diff} | {e['n']} | {e['correct']} | "
                          f"{e['accuracy']:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] | "
                          f"{b['n_benchmark_errors']} |" if e["n"] else
                          f"| {name} | {mode} | {diff} | 0 | - | - | - | {b['n_benchmark_errors']} |")
    (args.out_dir / "validation_summary.json").write_text(json.dumps(table, indent=2) + "\n")
    text = ("Accuracy excludes benchmark errors (counted separately); CI = percentile "
            "bootstrap, 10,000 resamples, seed 1337.\n\n" + "\n".join(md) + "\n")
    (args.out_dir / "validation_summary.md").write_text(text)
    print(text)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--revision", default=None)
    s = sub.add_parser("score")
    s.add_argument("--out-dir", type=Path, required=True)
    s.add_argument("--modes", nargs="+", choices=["embed", "tfidf"], default=["tfidf", "embed"])
    s.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    s.add_argument("--task-timeout", type=float, default=300.0)
    m = sub.add_parser("summarize")
    m.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    return {"build": cmd_build, "score": cmd_score, "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
