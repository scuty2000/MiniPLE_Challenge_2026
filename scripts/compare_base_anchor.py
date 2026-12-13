#!/usr/bin/env python3
"""Paired comparisons for the base-anchored soup against the cross-soup."""
from __future__ import annotations

import json
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "soup": ROOT / "runs/eval_cross_soup",
    "base005": ROOT / "runs/eval_base005",
    "base010": ROOT / "runs/eval_base010",
    "curated1": ROOT / "runs/eval_final_oldcurated",
    "control2ep": ROOT / "runs/eval_final_seed1338",
}
NL2 = {
    "soup": ROOT / "runs/eval_cross_soup/nl2bash",
    "base005": ROOT / "runs/eval_base005/nl2bash",
    "base010": ROOT / "runs/eval_base010/nl2bash",
    "curated1": ROOT / "runs/eval_nl2bash_final/old_curated",
    "control2ep": ROOT / "runs/eval_nl2bash_final/seed1338",
}


def load(path: Path) -> dict[int, dict]:
    return {
        int(row["index"]): row
        for row in (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    }


def binom_p(a: int, b: int) -> float:
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def paired(a: dict[int, dict], b: dict[int, dict], metric: str | None = None) -> dict:
    common = sorted(set(a) & set(b))
    if metric is None:
        common = [i for i in common if a[i].get("status") == "ok" and b[i].get("status") == "ok"]
        va = [a[i].get("score") == 1 for i in common]
        vb = [b[i].get("score") == 1 for i in common]
    else:
        va = [bool(a[i].get(metric)) for i in common]
        vb = [bool(b[i].get(metric)) for i in common]
    ca, cb = sum(va), sum(vb)
    only_a = sum(1 for x, y in zip(va, vb) if x and not y)
    only_b = sum(1 for x, y in zip(va, vb) if y and not x)
    return {
        "n": len(common),
        "a": ca,
        "b": cb,
        "only_a": only_a,
        "only_b": only_b,
        "p": binom_p(only_a, only_b),
    }


def main():
    out = {}
    for mode in ("tfidf", "embed"):
        name = f"alfa_{mode}"
        out[name] = {}
        for other in ("base005", "base010", "curated1", "control2ep"):
            pa = RUNS["soup"] / f"eval_alfa/icalfa_{mode}/scores_{mode}.jsonl"
            pb = RUNS[other] / f"eval_alfa/icalfa_{mode}/scores_{mode}.jsonl"
            if not (pa.exists() and pb.exists()):
                continue
            out[name][f"soup vs {other}"] = paired(load(pa), load(pb))
    out["nl2bash"] = {}
    for other in ("base005", "base010", "curated1", "control2ep"):
        pa = NL2["soup"] / "classic/classic_scores.jsonl"
        pb = NL2[other] / "classic/classic_scores.jsonl"
        if not (pa.exists() and pb.exists()):
            continue
        a, b = load(pa), load(pb)
        out["nl2bash"][f"soup vs {other}"] = {
            metric: paired(a, b, metric)
            for metric in ("exact_match", "template_match", "syntax_valid", "string_match")
        }
    out["alfa_classic"] = {}
    for other in ("base005", "base010", "curated1", "control2ep"):
        pa = RUNS["soup"] / "eval_alfa/classic/classic_scores.jsonl"
        pb = RUNS[other] / "eval_alfa/classic/classic_scores.jsonl"
        if not (pa.exists() and pb.exists()):
            continue
        a, b = load(pa), load(pb)
        out["alfa_classic"][f"soup vs {other}"] = {
            metric: paired(a, b, metric)
            for metric in ("exact_match", "template_match", "syntax_valid", "string_match")
        }
    path = ROOT / "runs/base_anchor_soup/paired.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    for mode, rows in out.items():
        if mode == "nl2bash":
            continue
        for contrast, row in rows.items():
            print(f"{mode:12s} {contrast:28s} {row['a']:3d} vs {row['b']:3d}  p={row['p']:.4f}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
