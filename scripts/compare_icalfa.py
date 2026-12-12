#!/usr/bin/env python3
"""Paired ALFA comparisons between the cross-recipe soup and its parents."""
from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "soup": ROOT / "runs/eval_cross_soup/eval_alfa",
    "curated1": ROOT / "runs/eval_final_oldcurated/eval_alfa",
    "control2ep1338": ROOT / "runs/eval_final_seed1338/eval_alfa",
}


def load(path: Path) -> dict[int, dict]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[int(row["index"])] = row
    return out


def binom_p(a: int, b: int) -> float:
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def main() -> None:
    results = {}
    for mode in ("embed", "tfidf"):
        paths = {
            name: d / f"icalfa_{mode}" / f"scores_{mode}.jsonl"
            for name, d in RUNS.items()
        }
        if not all(p.exists() for p in paths.values()):
            print(f"{mode}: missing scores, skipped")
            continue
        scores = {name: load(p) for name, p in paths.items()}
        results[mode] = {}
        for a_name, a in scores.items():
            for b_name, b in scores.items():
                if a_name >= b_name:
                    continue
                shared = sorted(set(a) & set(b))
                ok = [i for i in shared if a[i].get("status") == "ok" and b[i].get("status") == "ok"]
                correct_a = sum(1 for i in ok if a[i].get("score") == 1)
                correct_b = sum(1 for i in ok if b[i].get("score") == 1)
                only_a = sum(1 for i in ok if a[i].get("score") == 1 and b[i].get("score") != 1)
                only_b = sum(1 for i in ok if b[i].get("score") == 1 and a[i].get("score") != 1)
                row = {
                    "shared_ok": len(ok),
                    "correct_a": correct_a,
                    "correct_b": correct_b,
                    "only_a": only_a,
                    "only_b": only_b,
                    "p": binom_p(only_a, only_b),
                }
                results[mode][f"{a_name} vs {b_name}"] = row
                print(f"{mode:6s} {a_name} vs {b_name}: {correct_a} vs {correct_b} "
                      f"on {len(ok)}; discordant {only_a}/{only_b}; p={row['p']:.4f}")
    out = ROOT / "runs/eval_cross_soup/paired_icalfa.json"
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
