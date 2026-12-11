"""Two slide figures (16:9) from committed results; Italian labels for the talk.

    python -m eval_nl2bash.plot_presentation_figures --out-dir docs/sft/figures

seeds_alfa_embed.png : ALFA `embed` accuracy per seed and arm, arm means, and the
                       pre-registered Welch interval of curated − control (report VII-H).
ifeval_vs_floor.png  : IFEval prompt-level strict accuracy of base and both arms
                       (five-seed mean ± SD) against the echo floor (report VII-I).

Inputs: docs/sft/eval/seed_summary.json, eval_nl2bash/results/ifeval/{base,baseline_echo}.json.
Colours are those of plot_sft_curves.py (curated #257de0, control #f47230; CVD-validated).
The orange is below 3:1 contrast on white, so every series is also labelled directly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"curated": "#257de0", "control": "#f47230", "base": "#8c8c8c"}
NAMES = {"curated": "Curato", "control": "Controllo", "base": "Base"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEEDS = ("1337", "1338", "1339", "1340", "1341")


def _style(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=12, length=3)


def pct(x: float, nd: int = 1) -> str:
    return f"{x * 100:.{nd}f}".replace(".", ",")


def seeds_figure(summary: dict, out: Path) -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 6.2), gridspec_kw={"width_ratios": [1.6, 1]},
                                 constrained_layout=True)
    for i, arm in enumerate(("curated", "control")):
        vals = [summary["per_run"][arm][s]["embed"] for s in SEEDS]
        offsets = [-0.12, -0.06, 0.0, 0.06, 0.12]
        for s, v, dx in zip(SEEDS, vals, offsets):
            first = s == "1337"
            ax.scatter(i + dx, v * 100, s=110, zorder=3, linewidths=2,
                       facecolor="white" if first else COLORS[arm], edgecolor=COLORS[arm])
        mean = summary["arms"]["embed"][arm]["mean"]
        ax.hlines(mean * 100, i - 0.25, i + 0.25, color=INK, linewidth=2.4, zorder=4)
        ax.annotate(f"media {pct(mean, 2)}%", (i + 0.27, mean * 100), va="center", fontsize=12.5, color=INK)
    ax.set_xticks([0, 1], [NAMES["curated"], NAMES["control"]], fontsize=14, color=INK)
    ax.set_xlim(-0.5, 1.75)
    ax.set_ylim(18, 29)
    ax.set_ylabel("ALFA, accuratezza funzionale (giudice embed, %)", fontsize=12, color=INK2)
    ax.set_title("Un punto per seed (cerchio vuoto = seed 1337, run iniziale)", loc="left",
                 fontsize=13, color=INK, pad=10)
    _style(ax)

    w = summary["welch"]["embed"]
    d, (lo, hi) = w["diff"] * 100, [x * 100 for x in w["ci95"]]
    bx.axhline(0, color=INK2, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    bx.annotate("nessuna differenza", (0.42, 0), xytext=(0, 6), textcoords="offset points",
                fontsize=11.5, color=INK2, ha="left")
    bx.vlines(0, lo, hi, color=INK, linewidth=3, zorder=2)
    bx.scatter([0], [d], s=150, color=INK, zorder=3)
    for y, txt in ((hi, f"+{hi:.1f}".replace(".", ",")), (lo, f"{lo:.1f}".replace(".", ",").replace("-", "−")),
                   (d, f"+{d:.2f} pp".replace(".", ","))):
        bx.annotate(txt, (0.06, y), va="center", fontsize=13 if y == d else 12,
                    fontweight="bold" if y == d else "normal", color=INK)
    bx.set_xlim(-0.5, 1.2)
    bx.set_ylim(-4, 6)
    bx.set_xticks([])
    bx.set_ylabel("curato − controllo (punti percentuali)", fontsize=12, color=INK2)
    bx.set_title("Differenza media, IC 95% (Welch, 5 seed)", loc="left", fontsize=13, color=INK, pad=10)
    _style(bx)
    bx.spines["bottom"].set_visible(False)
    fig.suptitle("Curato contro controllo: l'intervallo include lo zero", x=0.01, ha="left",
                 fontsize=17, fontweight="bold", color=INK)
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def ifeval_figure(summary: dict, base: dict, echo: dict, out: Path) -> None:
    rows = [("base", base["prompt_level_strict"]["accuracy"], None, "1 checkpoint"),
            ("curated", summary["arms"]["ifeval_prompt_level_strict"]["curated"]["mean"],
             summary["arms"]["ifeval_prompt_level_strict"]["curated"]["sd"], "media di 5 seed, barra = ±1 DS"),
            ("control", summary["arms"]["ifeval_prompt_level_strict"]["control"]["mean"],
             summary["arms"]["ifeval_prompt_level_strict"]["control"]["sd"], "media di 5 seed, barra = ±1 DS")]
    floor = echo["prompt_level_strict"]["accuracy"]
    fig, ax = plt.subplots(figsize=(12, 6.2), constrained_layout=True)
    ys = [2, 1, 0]
    for y, (arm, v, sd, note) in zip(ys, rows):
        ax.barh(y, v * 100, height=0.55, color=COLORS[arm], zorder=2)
        if sd:
            ax.errorbar(v * 100, y, xerr=sd * 100, color=INK, capsize=5, linewidth=1.4, zorder=3)
        ax.annotate(f"{pct(v)}%", (v * 100 + (sd or 0) * 100 + 0.5, y), va="center",
                    fontsize=14, fontweight="bold", color=INK)
        ax.annotate(note, (0.4, y - 0.4), va="center", fontsize=10.5, color=INK2)
    ax.axvline(floor * 100, color=INK, linewidth=2, linestyle=(0, (5, 3)), zorder=4)
    ax.annotate(f"ripetere il prompt\n(nessun modello): {pct(floor)}%", (floor * 100 + 0.4, 2.45),
                va="top", fontsize=13, color=INK)
    ax.set_yticks(ys, [NAMES[r[0]] for r in rows], fontsize=14, color=INK)
    ax.set_xlim(0, 32)
    ax.set_ylim(-0.7, 2.7)
    ax.set_xlabel("IFEval, accuratezza strict a livello di prompt (%), 541 prompt", fontsize=12, color=INK2)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.suptitle("IFEval: tutti i modelli sotto una risposta che ripete il prompt", x=0.01, ha="left",
                 fontsize=17, fontweight="bold", color=INK)
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=ROOT / "docs/sft/figures")
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    summary = json.loads((ROOT / "docs/sft/eval/seed_summary.json").read_text())
    res = ROOT / "eval_nl2bash/results/ifeval"
    seeds_figure(summary, args.out_dir / "seeds_alfa_embed.png")
    ifeval_figure(summary, json.loads((res / "base.json").read_text()),
                  json.loads((res / "baseline_echo.json").read_text()), args.out_dir / "ifeval_vs_floor.png")
    print("wrote", args.out_dir / "seeds_alfa_embed.png", args.out_dir / "ifeval_vs_floor.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
