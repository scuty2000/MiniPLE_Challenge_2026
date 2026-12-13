#!/usr/bin/env python3
"""Task quality versus frozen L2 retention for the base-anchor candidates."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def classic(path):
    return json.loads((RUNS / path).read_text())


def pct(correct, n):
    return 100.0 * correct / n


def main():
    rows = {
        "cross-soup": {
            "l2": 3.8869,
            "embed": pct(94, 294),
            "tfidf": pct(69, 300),
            "template": pct(98, 606),
            "color": "#1f4e79",
            "marker": "o",
        },
        "base005": {
            "l2": 3.7774,
            "embed": pct(91, 292),
            "tfidf": pct(64, 300),
            "template": pct(88, 606),
            "color": "#c55a11",
            "marker": "s",
        },
        "base010": {
            "l2": 3.6780,
            "embed": pct(84, 295),
            "tfidf": pct(59, 300),
            "template": pct(79, 606),
            "color": "#2e7d32",
            "marker": "D",
        },
        "curated 1ep": {
            "l2": 3.7344,
            "embed": pct(87, 296),
            "tfidf": pct(57, 300),
            "template": pct(70, 606),
            "color": "#777777",
            "marker": "o",
        },
        "control 2ep": {
            "l2": 4.0838,
            "embed": pct(76, 293),
            "tfidf": pct(55, 300),
            "template": pct(92, 606),
            "color": "#999999",
            "marker": "o",
        },
    }
    panels = [
        ("embed", "ALFA embed accuracy (%)"),
        ("tfidf", "ALFA TF-IDF accuracy (%)"),
        ("template", "NL2Bash template match (%)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.9), sharex=True)
    for ax, (key, ylabel) in zip(axes, panels):
        for name, row in rows.items():
            ax.scatter(
                row["l2"], row[key], s=70 if name in {"cross-soup", "base005", "base010"} else 42,
                color=row["color"], marker=row["marker"], zorder=3,
                edgecolors="white", linewidths=0.6,
            )
            ax.annotate(
                name, (row["l2"], row[key]), textcoords="offset points",
                xytext=(6, 5), fontsize=7.5, color=row["color"],
            )
        ax.set_xlabel("frozen L2 CE (lower is better)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.invert_xaxis()
    fig.suptitle("Task quality versus retention: the base anchor trades task quality for L2", fontsize=10)
    fig.text(0.5, 0.005, "worse retention  <--  frozen L2 CE  -->  better retention", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = ROOT / "docs/sft/base-anchor-soup/fig_task_retention.png"
    fig.savefig(out, dpi=180)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
