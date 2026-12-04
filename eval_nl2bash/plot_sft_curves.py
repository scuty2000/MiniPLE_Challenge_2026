"""Training and dev curves of the two main SFT arms (curated vs control), with their data.

    python -m eval_nl2bash.plot_sft_curves \
        --metrics curated=runs/sft_curated_full/metrics.jsonl \
        --metrics control=runs/sft_control_full/metrics.jsonl \
        --out-dir docs/sft/figures

The x-axis is cumulative unmasked assistant tokens: the arms are matched on that budget,
not on updates (curated 872 updates, control 775). Panel (a) is the training-time dev
masked CE (every 100 updates and at the end); panel (b) is the training loss as logged
every 10 updates. Curated was restarted once: its updates 601-620 ran twice; the log
keeps both segments and this script plots the resumed one, shading the replayed span.

Writes main_arms_curves.png and main_arms_curves.csv (every plotted point).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

# Reference categorical slots 1-2 (validated: CVD dE 26.6, normal dE 35.2 on white;
# orange is below 3:1 contrast, so lines are direct-labelled and the data ships as CSV).
COLORS = {"curated": "#257de0", "control": "#f47230"}
MARKERS = {"curated": "o", "control": "s"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def load(path: Path) -> dict:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    train: dict[int, dict] = {}
    for r in rows:
        if r.get("event") == "train":
            train[r["step"]] = r  # later (resumed) segment wins for replayed steps
    seen, replayed = set(), set()
    for r in rows:
        if r.get("event") == "train":
            if r["step"] in seen:
                replayed.add(r["step"])
            seen.add(r["step"])
    complete = next(r for r in rows if r.get("event") == "complete")
    tokens = {s: r["cumulative_assistant_tokens"] for s, r in train.items()}
    tokens[complete["step"]] = complete["sft_assistant_tokens"]
    evals = []
    for r in rows:
        if r.get("event") == "eval":
            if r["step"] not in tokens:
                raise ValueError(f"{path}: no token count for eval step {r['step']}")
            evals.append((r["step"], tokens[r["step"]], r["ce"]))
    trains = [(s, train[s]["cumulative_assistant_tokens"], train[s]["loss"]) for s in sorted(train)]
    return {"eval": evals, "train": trains, "replayed": sorted(replayed),
            "final_step": complete["step"], "final_tokens": complete["sft_assistant_tokens"]}


def style(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=8)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.set_xlabel("assistant tokens seen (thousands)", color=INK2, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8.5, length=3)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics", action="append", required=True, help="arm=path/to/metrics.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = {}
    for spec in args.metrics:
        arm, _, path = spec.partition("=")
        data[arm] = load(Path(path))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.out_dir / "main_arms_curves.csv", "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["arm", "series", "update", "assistant_tokens", "value"])
        for arm, d in data.items():
            for s, t, v in d["eval"]:
                w.writerow([arm, "dev_masked_ce", s, t, f"{v:.6f}"])
            for s, t, v in d["train"]:
                w.writerow([arm, "train_loss", s, t, f"{v:.6f}"])

    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), constrained_layout=True)
    ax = axes[0]
    for arm, d in data.items():
        xs = [t / 1000 for _, t, _ in d["eval"]]
        ys = [v for _, _, v in d["eval"]]
        ax.plot(xs, ys, color=COLORS.get(arm), linewidth=2, marker=MARKERS.get(arm), markersize=5,
                markeredgecolor="white", markeredgewidth=1.2, label=arm, zorder=3)
        ax.annotate(f"{arm}  {ys[-1]:.4f}\n(update {d['final_step']})", (xs[-1], ys[-1]),
                    xytext=(8, -4 if arm == "control" else 6), textcoords="offset points",
                    fontsize=8.5, color=INK, va="center")
    style(ax, "(a) dev masked CE, training-time evaluator", "nats per assistant token")
    ax.set_xlim(0, max(d["final_tokens"] for d in data.values()) / 1000 * 1.28)

    ax = axes[1]
    for arm, d in data.items():
        xs = [t / 1000 for _, t, _ in d["train"]]
        ys = [v for _, _, v in d["train"]]
        ax.plot(xs, ys, color=COLORS.get(arm), linewidth=1.6, label=arm, zorder=3)
        if d["replayed"]:
            tok = dict((s, t) for s, t, _ in d["train"])
            lo, hi = min(d["replayed"]) - 10, max(d["replayed"])
            if lo in tok and hi in tok:
                ax.axvspan(tok[lo] / 1000, tok[hi] / 1000, color=COLORS.get(arm), alpha=0.12, lw=0)
                ax.annotate(f"{arm}: updates {lo + 1}-{hi}\nreplayed after restart", (tok[hi] / 1000, max(ys) * 0.62),
                            xytext=(6, 0), textcoords="offset points", fontsize=8, color=INK2)
    style(ax, "(b) training loss, logged every 10 updates", "masked CE (nats per assistant token)")
    axes[1].legend(loc="upper right", frameon=False, fontsize=9, labelcolor=INK)
    fig.savefig(args.out_dir / "main_arms_curves.png", dpi=180)
    print(f"wrote {args.out_dir / 'main_arms_curves.png'} and main_arms_curves.csv")
    for arm, d in data.items():
        print(arm, "final dev CE", d["eval"][-1], "replayed", d["replayed"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
