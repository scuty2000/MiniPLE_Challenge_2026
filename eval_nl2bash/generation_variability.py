"""Accuracy spread across repeated greedy generations of one checkpoint.

    python -m eval_nl2bash.generation_variability \
        --run report=<dir> --run rerun=<dir> --run cold=<dir> --out <json>

Each <dir> holds `predictions.jsonl` and the scorer outputs `icalfa_embed/scores_embed.jsonl`
and `icalfa_tfidf/scores_tfidf.jsonl` (same judge host for every run). BF16 greedy decoding
with compiled kernels is not bit-reproducible across kernel-cache states, so the same
checkpoint gives slightly different predictions; this measures what that does to accuracy.
Pairwise tests reuse scripts/analyze_factorial.py (exact McNemar).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import analyze_factorial as af  # noqa: E402
from eval_nl2bash import stats  # noqa: E402


def jl(path: Path) -> dict[int, dict]:
    return {int(r["index"]): r for r in (json.loads(l) for l in path.read_text().splitlines() if l.strip())}


def ok(rows: dict[int, dict]) -> set[int]:
    return {i for i, r in rows.items() if r["status"] == "ok"}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, help="name=dir")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    runs = dict(r.split("=", 1) for r in a.run)
    preds = {n: jl(Path(d) / "predictions.jsonl") for n, d in runs.items()}
    names = list(runs)
    report: dict = {"runs": names, "identical_predictions": {}, "judges": {}}
    for x, y in itertools.combinations(names, 2):
        report["identical_predictions"][f"{x}|{y}"] = sum(
            preds[x][i]["prediction"] == preds[y][i]["prediction"] for i in range(300))
    for mode in ("embed", "tfidf"):
        scores = {n: jl(Path(d) / f"icalfa_{mode}" / f"scores_{mode}.jsonl") for n, d in runs.items()}
        common = set(range(300))
        for n in names:
            common &= ok(scores[n])
        per_run = {}
        for n in names:
            valid = ok(scores[n])
            per_run[n] = {"excluding_errors": stats.summarize_binary([int(scores[n][i]["score"]) for i in sorted(valid)]),
                          "benchmark_errors": sorted(set(range(300)) - valid),
                          "correct_on_common": sum(int(scores[n][i]["score"]) for i in common)}
        on_common = [per_run[n]["correct_on_common"] for n in names]
        pairs = {}
        for x, y in itertools.combinations(names, 2):
            changed = sorted(i for i in common if preds[x][i]["prediction"] != preds[y][i]["prediction"])
            pairs[f"{x}|{y}"] = {**af.mcnemar(scores[x], scores[y], common),
                                 "changed_predictions_on_common": len(changed),
                                 "score_flips_among_changed": sum(scores[x][i]["score"] != scores[y][i]["score"] for i in changed),
                                 "score_flips_among_identical": sum(scores[x][i]["score"] != scores[y][i]["score"]
                                                                    for i in common if i not in set(changed))}
        report["judges"][mode] = {"common_n": len(common), "per_run": per_run, "pairwise": pairs,
                                  "range_on_common": [min(on_common), max(on_common)],
                                  "range_pp_on_common": 100 * (max(on_common) - min(on_common)) / len(common)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({m: {k: v for k, v in j.items() if k != "per_run"} for m, j in report["judges"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
