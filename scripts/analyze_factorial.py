#!/usr/bin/env python3
"""Analyze the post-hoc 2x2 factorial SFT ablation.

Arms (quality filters x utility cap):
    control       (0,0)
    cap_only      (0,1)
    quality_only  (1,0)
    curated       (1,1)

Reads only the frozen evaluation outputs under runs/eval_nl2bash/ and the
training manifests under runs/sft_*_full/. Writes a compact JSON, a Markdown
summary, and an interaction plot. No model or data is modified.

    python scripts/analyze_factorial.py
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "sft" / "factorial"
SEED = 1337
BOOT = 10_000

ARMS = {
    "control": {"run": "runs/sft_control_full", "eval": "runs/eval_nl2bash/control"},
    "cap_only": {"run": "runs/sft_cap_only_full", "eval": "runs/eval_nl2bash/cap_only"},
    "quality_only": {"run": "runs/sft_quality_only_full", "eval": "runs/eval_nl2bash/quality_only"},
    "curated": {"run": "runs/sft_curated_full", "eval": "runs/eval_nl2bash/curated"},
}
FACTORS = {
    "control": (0, 0),
    "cap_only": (0, 1),
    "quality_only": (1, 0),
    "curated": (1, 1),
}


def jload(path: Path) -> Any:
    return json.loads(path.read_text())


def jlines(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def scores(path: Path) -> dict[int, dict]:
    return {int(row["index"]): row for row in jlines(path)}


def ce_pairs(path: Path) -> list[tuple[float, int]]:
    return [(float(s), int(n)) for s, n in jload(path)["per_example_ce_sum_and_count"]]


def ce(pairs: list[tuple[float, int]], indices: set[int] | None = None) -> float:
    rows = pairs if indices is None else [p for i, p in enumerate(pairs) if i in indices]
    tokens = sum(n for _, n in rows)
    return sum(s for s, _ in rows) / tokens if tokens else float("nan")


def acc(rows: dict[int, dict], indices: set[int], key: str = "score") -> float:
    return sum(int(rows[i][key]) for i in indices) / len(indices) if indices else float("nan")


def mcnemar(a: dict[int, dict], b: dict[int, dict], indices: set[int], key: str = "score") -> dict:
    b_only = sum(int(a[i][key]) == 1 for i in indices if int(a[i][key]) != int(b[i][key]))
    c_only = sum(int(a[i][key]) == 0 for i in indices if int(a[i][key]) != int(b[i][key]))
    n = b_only + c_only
    if n == 0:
        p = 1.0
    else:
        k = min(b_only, c_only)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return {"discordant_a_only": b_only, "discordant_b_only": c_only, "p": p}


def boot_ce_diff(a: list[tuple[float, int]], b: list[tuple[float, int]], indices: set[int]) -> dict:
    idx = list(indices)
    rng = random.Random(SEED)
    diffs = []
    for _ in range(BOOT):
        sample = [idx[rng.randrange(len(idx))] for _ in idx]
        ca = sum(a[i][0] for i in sample) / sum(a[i][1] for i in sample)
        cb = sum(b[i][0] for i in sample) / sum(b[i][1] for i in sample)
        diffs.append(ca - cb)
    diffs.sort()
    return {
        "estimate": ce(a, indices) - ce(b, indices),
        "ci95": [diffs[int(0.025 * BOOT)], diffs[int(0.975 * BOOT) - 1]],
        "p_boot": min(1.0, 2 * min(sum(d <= 0 for d in diffs), sum(d >= 0 for d in diffs)) / BOOT),
    }


def boot_acc_diff(a: dict[int, dict], b: dict[int, dict], indices: set[int]) -> dict:
    idx = list(indices)
    rng = random.Random(SEED)
    diffs = []
    for _ in range(BOOT):
        sample = [idx[rng.randrange(len(idx))] for _ in idx]
        diffs.append(sum(a[i]["score"] for i in sample) / len(sample) - sum(b[i]["score"] for i in sample) / len(sample))
    diffs.sort()
    return {
        "estimate": acc(a, indices) - acc(b, indices),
        "ci95": [diffs[int(0.025 * BOOT)], diffs[int(0.975 * BOOT) - 1]],
        "p_boot": min(1.0, 2 * min(sum(d <= 0 for d in diffs), sum(d >= 0 for d in diffs)) / BOOT),
    }


def boot_interaction_ce(
    curated: list[tuple[float, int]],
    cap_only: list[tuple[float, int]],
    quality_only: list[tuple[float, int]],
    control: list[tuple[float, int]],
    indices: set[int],
) -> dict:
    idx = list(indices)
    rng = random.Random(SEED)
    values = []
    for _ in range(BOOT):
        sample = [idx[rng.randrange(len(idx))] for _ in idx]
        def c(pairs):
            return sum(pairs[i][0] for i in sample) / sum(pairs[i][1] for i in sample)
        values.append((c(curated) - c(cap_only)) - (c(quality_only) - c(control)))
    values.sort()
    point = (ce(curated, indices) - ce(cap_only, indices)) - (ce(quality_only, indices) - ce(control, indices))
    return {"estimate": point, "ci95": [values[int(0.025 * BOOT)], values[int(0.975 * BOOT) - 1]]}


def boot_interaction_acc(a: dict[int, dict], b: dict[int, dict], c: dict[int, dict], d: dict[int, dict], indices: set[int], key: str = "score") -> dict:
    idx = list(indices)
    rng = random.Random(SEED)
    values = []
    for _ in range(BOOT):
        sample = [idx[rng.randrange(len(idx))] for _ in idx]
        den = len(sample)
        values.append((
            (sum(a[i][key] for i in sample) - sum(b[i][key] for i in sample))
            - (sum(c[i][key] for i in sample) - sum(d[i][key] for i in sample))
        ) / den)
    values.sort()
    point = (acc(a, indices, key) - acc(b, indices, key)) - (acc(c, indices, key) - acc(d, indices, key))
    return {"estimate": point, "ci95": [values[int(0.025 * BOOT)], values[int(0.975 * BOOT) - 1]]}


def utility_metrics(d: dict, indices: set[int]) -> dict:
    find_pred = find_gold = find_correct = nonfind_gold = nonfind_correct = 0
    jaccards = []
    for i in indices:
        row = d["classic"][i]
        pred = set(row.get("pred_utilities") or [])
        golds = [set(g) for g in (row.get("gold_utilities") or [])]
        correct = int(d["embed"][i]["score"])
        has_find = any("find" in g for g in golds)
        find_pred += int("find" in pred)
        if has_find:
            find_gold += 1
            find_correct += correct
        else:
            nonfind_gold += 1
            nonfind_correct += correct
        if pred and golds:
            jaccards.append(max(len(pred & g) / len(pred | g) if (pred | g) else 0.0 for g in golds))
    return {
        "find_prediction_rate": find_pred / len(indices) if indices else None,
        "find_gold_n": find_gold,
        "find_gold_embed_acc": find_correct / find_gold if find_gold else None,
        "nonfind_gold_n": nonfind_gold,
        "nonfind_gold_embed_acc": nonfind_correct / nonfind_gold if nonfind_gold else None,
        "mean_utility_jaccard": sum(jaccards) / len(jaccards) if jaccards else None,
    }


def main() -> int:
    data = {}
    for name, paths in ARMS.items():
        run = REPO / paths["run"]
        ev = REPO / paths["eval"]
        cfg = jload(run / "run_config.json")
        manifest = jload(run / "dataset_manifest.json")
        embed = scores(ev / "icalfa" / "scores_embed.jsonl")
        tfidf = scores(ev / "icalfa" / "scores_tfidf.jsonl")
        classic = scores(ev / "classic" / "classic_scores.jsonl")
        nl2 = scores(ev / "nl2bash" / "classic" / "classic_scores.jsonl")
        data[name] = {
            "run_config": cfg,
            "manifest": manifest,
            "embed": embed,
            "tfidf": tfidf,
            "classic": classic,
            "nl2": nl2,
            "ce_alfa": ce_pairs(ev / "masked_loss_test.json"),
            "ce_dev": ce_pairs(ev / "masked_loss_dev.json"),
            "ce_nl2": ce_pairs(ev / "nl2bash" / "masked_loss.json"),
            "retention": jload(ev / "retention" / "benchmarks.json"),
            "l2": jload(ev / "retention" / "l2_ce.json"),
            "embed_summary": jload(ev / "icalfa" / "summary_embed.json"),
            "tfidf_summary": jload(ev / "icalfa" / "summary_tfidf.json"),
        }

    common = set(range(300))
    for name in ARMS:
        common &= {i for i, row in data[name]["embed"].items() if row.get("status") == "ok"}
        common &= {i for i, row in data[name]["tfidf"].items() if row.get("status") == "ok"}
        common &= {i for i, row in data[name]["classic"].items()}
        common &= {i for i, row in data[name]["nl2"].items()}

    metrics = {}
    for name, d in data.items():
        ret = d["retention"]["results"]
        metrics[name] = {
            "examples": d["manifest"]["manifest"]["train"]["examples"],
            "nonpadding_input_tokens": d["manifest"]["manifest"]["train"]["nonpadding_input_tokens"],
            "assistant_tokens": d["manifest"]["manifest"]["train"]["assistant_tokens"],
            "dev_ce": ce(d["ce_dev"]),
            "alfa_ce": ce(d["ce_alfa"]),
            "nl2_ce": ce(d["ce_nl2"]),
            "alfa_embed_excl": d["embed_summary"]["overall"]["excluding_errors"],
            "alfa_tfidf_excl": d["tfidf_summary"]["overall"]["excluding_errors"],
            "alfa_exact": sum(r["exact_match"] for r in d["classic"].values()),
            "alfa_template": sum(r["template_match"] for r in d["classic"].values()),
            "alfa_syntax": sum(r["syntax_valid"] for r in d["classic"].values()),
            "nl2_exact": sum(r["exact_match"] for r in d["nl2"].values()),
            "nl2_template": sum(r["template_match"] for r in d["nl2"].values()),
            "nl2_syntax": sum(r["syntax_valid"] for r in d["nl2"].values()),
            "hellaswag_acc_norm": ret["hellaswag"]["acc_norm,none"],
            "piqa_acc": ret["piqa"]["acc,none"],
            "arc_easy_acc": ret["arc_easy"]["acc,none"],
            "arc_challenge_acc_norm": ret["arc_challenge"]["acc_norm,none"],
            "l2_ce": d["l2"]["loss"],
            "common_embed_acc": acc(d["embed"], common),
            "common_alfa_ce": ce(d["ce_alfa"], common),
            "utility": utility_metrics(d, common),
        }

    contrasts = {}
    for a, b in [
        ("quality_only", "control"),  # quality at cap=0
        ("curated", "cap_only"),      # quality at cap=1
        ("cap_only", "control"),      # cap at quality=0
        ("curated", "quality_only"),  # cap at quality=1
    ]:
        contrasts[f"{a}_vs_{b}"] = {
            "embed": {**mcnemar(data[a]["embed"], data[b]["embed"], common), **boot_acc_diff(data[a]["embed"], data[b]["embed"], common)},
            "tfidf": {**mcnemar(data[a]["tfidf"], data[b]["tfidf"], common), **boot_acc_diff(data[a]["tfidf"], data[b]["tfidf"], common)},
            "alfa_ce": boot_ce_diff(data[a]["ce_alfa"], data[b]["ce_alfa"], common),
            "exact": {**mcnemar(data[a]["classic"], data[b]["classic"], common, "exact_match")},
            "template": {**mcnemar(data[a]["classic"], data[b]["classic"], common, "template_match")},
        }

    interaction = {
        "alfa_embed_acc": boot_interaction_acc(
            data["curated"]["embed"], data["cap_only"]["embed"], data["quality_only"]["embed"], data["control"]["embed"], common
        ),
        "alfa_tfidf_acc": boot_interaction_acc(
            data["curated"]["tfidf"], data["cap_only"]["tfidf"], data["quality_only"]["tfidf"], data["control"]["tfidf"], common
        ),
        "alfa_exact": boot_interaction_acc(
            data["curated"]["classic"], data["cap_only"]["classic"], data["quality_only"]["classic"], data["control"]["classic"], common, "exact_match"
        ),
        "alfa_template": boot_interaction_acc(
            data["curated"]["classic"], data["cap_only"]["classic"], data["quality_only"]["classic"], data["control"]["classic"], common, "template_match"
        ),
        "alfa_ce": boot_interaction_ce(
            data["curated"]["ce_alfa"], data["cap_only"]["ce_alfa"], data["quality_only"]["ce_alfa"], data["control"]["ce_alfa"], common
        ),
        "definition": "(curated - cap_only) - (quality_only - control); positive accuracy = cap helps more when quality filters are on; positive CE = cap hurts more when quality filters are on",
    }

    excluded = set(jload(REPO / "docs" / "sft" / "eval" / "audit-clean.json")["audit_clean_alfa"]["excluded_indices"])
    clean = common - excluded
    audit = {
        "n": len(clean),
        "metrics": {name: {"embed_acc": acc(d["embed"], clean), "alfa_ce": ce(d["ce_alfa"], clean)} for name, d in data.items()},
    }

    proxy_path = REPO / "docs" / "sft" / "eval" / "proxy_rescore.json"
    proxy = jload(proxy_path) if proxy_path.exists() else None

    result = {
        "design": "2x2 factorial: quality filters x utility cap",
        "post_hoc": True,
        "common_valid_tasks": len(common),
        "common_indices_sha256_note": "indices are 0..299 tasks valid for all four embed/tfidf/classic runs",
        "arms": {name: {"quality": FACTORS[name][0], "cap": FACTORS[name][1], **metrics[name]} for name in ARMS},
        "contrasts": contrasts,
        "interaction": interaction,
        "audit_clean": audit,
        "audit_clean_excluded": sorted(excluded),
    }
    if proxy is not None:
        pf = proxy["factorial"]
        result["primary_embed_source"] = "docs/sft/eval/proxy_rescore.json"
        result["legacy_embed_note"] = (
            "The existing embed fields (arms.*.alfa_embed_excl, arms.*.common_embed_acc, the embed "
            "contrasts and interaction_pp) are the historical legacy-endpoint analysis on 289 common "
            "tasks; the primary proxy re-score is in proxy_rescore."
        )
        result["proxy_common_valid_tasks"] = pf["common_n"]
        result["proxy_rescore"] = {
            "source": "docs/sft/eval/proxy_rescore.json",
            "arms": {
                arm: {
                    **proxy["models"][arm]["excluding_errors"],
                    "benchmark_errors": proxy["models"][arm]["benchmark_errors"],
                }
                for arm in ("control", "cap_only", "quality_only", "curated")
            },
            "contrasts": pf["contrasts"],
            "interaction_pp": pf["interaction_pp"],
            "tfidf_interaction_pp_same_set": pf["tfidf_interaction_pp_same_set"],
        }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")

    def pct(x):
        return f"{100 * x:.2f}%" if x is not None else "n/a"

    def num(x, digits=4):
        return f"{x:.{digits}f}" if x is not None else "n/a"

    def table(headers):
        return [
            "| " + " | ".join(headers) + " |",
            "|" + "|".join(["---"] * len(headers)) + "|",
        ]

    names = ("control", "cap_only", "quality_only", "curated")
    lines = ["# Post-hoc 2x2 factorial results", ""]
    if proxy is not None:
        pf = proxy["factorial"]
        lines.append(
            f"Common valid ALFA tasks across all four arms: **{pf['common_n']}** with the proxy re-score "
            f"(all arms except control task 185) and **{len(common)}** with the legacy endpoint (0..299)."
        )
        lines += ["", "## Primary results (proxy embed; report Table XX)", ""]
    else:
        lines.append(f"Common valid ALFA tasks across all four arms: **{len(common)}** legacy-endpoint tasks (0..299).")
        lines += ["", "## Legacy-endpoint results (report Table XX)", ""]
    headers = ["Arm", "Quality", "Cap", "Rows", "Assistant tokens"]
    if proxy is not None:
        headers += ["ALFA embed (proxy)", "ALFA embed (legacy)"]
    else:
        headers += ["ALFA embed"]
    headers += ["ALFA TF-IDF", "Exact", "Template", "Syntax", "ALFA CE", "NL2Bash CE", "L2 CE"]
    lines += table(headers)
    for name in names:
        m = metrics[name]
        row = [name, str(FACTORS[name][0]), str(FACTORS[name][1]), f"{m['examples']:,}", f"{m['assistant_tokens']:,}"]
        if proxy is not None:
            pm = proxy["models"][name]["excluding_errors"]
            row.append(f"{pct(pm['accuracy'])} ({pm['correct']}/{pm['n']})")
        row += [
            pct(m["alfa_embed_excl"]["accuracy"]),
            pct(m["alfa_tfidf_excl"]["accuracy"]),
            pct(m["alfa_exact"] / 300),
            pct(m["alfa_template"] / 300),
            pct(m["alfa_syntax"] / 300),
            num(m["alfa_ce"]),
            num(m["nl2_ce"]),
            num(m["l2_ce"]),
        ]
        lines.append("| " + " | ".join(row) + " |")
    if proxy is not None:
        lines += [
            "",
            "The proxy embed has no benchmark errors except control task 185 (`icalfa` bug); the legacy column is historical.",
            "",
            "## Factorial contrasts (primary proxy embed)",
            "",
        ]
        lines += table(["Contrast", "Embed Δ (pp)", "Embed p", "CE Δ (nats) [95% CI]"])
        for label, c in contrasts.items():
            pc = pf["contrasts"][label]
            lines.append(
                f"| {label} | {pc['delta_pp']:+.2f} | {pc['p']:.4g} | "
                f"{c['alfa_ce']['estimate']:+.4f} [{c['alfa_ce']['ci95'][0]:+.4f}, {c['alfa_ce']['ci95'][1]:+.4f}] |"
            )
        legacy_contrasts = ", ".join(
            f"{label} {100*c['embed']['estimate']:+.2f} (p={c['embed']['p']:.3f})" for label, c in contrasts.items()
        )
        lines += [
            "",
            f"Proxy embed interaction on {pf['common_n']} common tasks: "
            f"**{pf['interaction_pp']['estimate']:+.2f} pp [{pf['interaction_pp']['ci95'][0]:+.2f}, {pf['interaction_pp']['ci95'][1]:+.2f}]**.",
            f"Legacy-endpoint embed contrasts on {len(common)} common tasks: {legacy_contrasts}; legacy interaction "
            f"**{100*interaction['alfa_embed_acc']['estimate']:+.2f} pp "
            f"[{100*interaction['alfa_embed_acc']['ci95'][0]:+.2f}, {100*interaction['alfa_embed_acc']['ci95'][1]:+.2f}]**.",
            f"TF-IDF interaction: **{100*interaction['alfa_tfidf_acc']['estimate']:+.2f} pp "
            f"[{100*interaction['alfa_tfidf_acc']['ci95'][0]:+.2f}, {100*interaction['alfa_tfidf_acc']['ci95'][1]:+.2f}]** "
            f"on the {len(common)} common tasks; on the {pf['common_n']}-task set used for the proxy embed analysis it is "
            f"{pf['tfidf_interaction_pp_same_set']['estimate']:+.2f} pp "
            f"[{pf['tfidf_interaction_pp_same_set']['ci95'][0]:+.2f}, {pf['tfidf_interaction_pp_same_set']['ci95'][1]:+.2f}].",
            f"Exact interaction: {100*interaction['alfa_exact']['estimate']:+.2f} pp "
            f"[{100*interaction['alfa_exact']['ci95'][0]:+.2f}, {100*interaction['alfa_exact']['ci95'][1]:+.2f}].",
            f"Template interaction: {100*interaction['alfa_template']['estimate']:+.2f} pp "
            f"[{100*interaction['alfa_template']['ci95'][0]:+.2f}, {100*interaction['alfa_template']['ci95'][1]:+.2f}].",
            f"CE interaction: {interaction['alfa_ce']['estimate']:+.4f} nats "
            f"[{interaction['alfa_ce']['ci95'][0]:+.4f}, {interaction['alfa_ce']['ci95'][1]:+.4f}].",
        ]
    else:
        lines += ["", "## Factorial contrasts (legacy endpoint)", ""]
        lines += table(["Contrast", "Embed Δ (pp)", "Embed p", "CE Δ (nats) [95% CI]"])
        for label, c in contrasts.items():
            lines.append(
                f"| {label} | {100*c['embed']['estimate']:+.2f} | {c['embed']['p']:.4g} | "
                f"{c['alfa_ce']['estimate']:+.4f} [{c['alfa_ce']['ci95'][0]:+.4f}, {c['alfa_ce']['ci95'][1]:+.4f}] |"
            )
        lines += [
            "",
            f"Embed interaction (curated - cap_only) - (quality_only - control): "
            f"{100*interaction['alfa_embed_acc']['estimate']:+.2f} pp "
            f"[{100*interaction['alfa_embed_acc']['ci95'][0]:+.2f}, {100*interaction['alfa_embed_acc']['ci95'][1]:+.2f}].",
            f"TF-IDF interaction: {100*interaction['alfa_tfidf_acc']['estimate']:+.2f} pp "
            f"[{100*interaction['alfa_tfidf_acc']['ci95'][0]:+.2f}, {100*interaction['alfa_tfidf_acc']['ci95'][1]:+.2f}].",
            f"Exact interaction: {100*interaction['alfa_exact']['estimate']:+.2f} pp "
            f"[{100*interaction['alfa_exact']['ci95'][0]:+.2f}, {100*interaction['alfa_exact']['ci95'][1]:+.2f}].",
            f"Template interaction: {100*interaction['alfa_template']['estimate']:+.2f} pp "
            f"[{100*interaction['alfa_template']['ci95'][0]:+.2f}, {100*interaction['alfa_template']['ci95'][1]:+.2f}].",
            f"CE interaction: {interaction['alfa_ce']['estimate']:+.4f} nats "
            f"[{interaction['alfa_ce']['ci95'][0]:+.4f}, {interaction['alfa_ce']['ci95'][1]:+.4f}].",
        ]
    lines += [
        "",
        f"## Utility mechanism (legacy-endpoint embed, n = {len(common)})",
        "",
    ]
    lines += table(["Arm", "find prediction rate", "find-gold accuracy", "non-find-gold accuracy", "mean utility Jaccard"])
    for name in names:
        u = metrics[name]["utility"]
        lines.append(
            f"| {name} | {pct(u['find_prediction_rate'])} | {pct(u['find_gold_embed_acc'])} | "
            f"{pct(u['nonfind_gold_embed_acc'])} | {num(u['mean_utility_jaccard'])} |"
        )
    lines += ["", "## Audit-clean ALFA", ""]
    if proxy is not None:
        pm_parts = ", ".join(
            f"{name} {pct(proxy['models'][name]['audit_clean']['accuracy'])} "
            f"({proxy['models'][name]['audit_clean']['correct']}/{proxy['models'][name]['audit_clean']['n']})"
            for name in names
        )
        lines.append(
            "Primary proxy embed on the audit-clean subset (12 tasks near-duplicated by either main arm removed; "
            f"control has 287 valid tasks because task 185 is an error): {pm_parts}."
        )
        lines.append("")
    lines.append(f"Legacy-endpoint embed on the {len(clean)}-task audit-clean subset (report Table XXV):")
    lines.append("")
    lines += table(["Arm", "Legacy embed accuracy", "ALFA CE"])
    for name in names:
        a = audit["metrics"][name]
        lines.append(f"| {name} | {pct(a['embed_acc'])} | {num(a['alfa_ce'])} |")
    lines += [
        "",
        "![interaction](interaction.png)",
        "",
        "![dev curves](dev_curves.png)",
        "",
        "This is a post-hoc analysis. It isolates the utility cap from the rest of the curation bundle but still "
        "confounds filters with example count, command length, and utility mix.",
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines))

    # Interaction plot: accuracy and CE, cap on x, quality as lines.
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.6), dpi=180)
    for ax, key, ylabel, title in [
        (axes[0], "common_embed_acc", "ALFA icalfa embed accuracy", "Functional accuracy"),
        (axes[1], "common_alfa_ce", "ALFA masked CE (nats/token)", "Assistant likelihood"),
    ]:
        for q, label, color in [(0, "no quality filters", "#d95f02"), (1, "quality filters", "#1b9e77")]:
            xs, ys = [], []
            for cap in (0, 1):
                name = next(n for n, (qq, cc) in FACTORS.items() if (qq, cc) == (q, cap))
                xs.append(cap)
                ys.append(metrics[name][key])
            ax.plot(xs, ys, marker="o", label=label, color=color)
            for x, y, name in zip(xs, ys, [next(n for n, (qq, cc) in FACTORS.items() if (qq, cc) == (q, c)) for c in (0, 1)]):
                ax.annotate(name.replace("_", " "), (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=6)
        ax.set_xticks([0, 1], ["no cap", "cap"])
        ax.set_xlabel("utility cap")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=7, frameon=False)
    order = ["control", "cap_only", "quality_only", "curated"]
    axes[2].bar(range(len(order)), [metrics[n]["utility"]["find_prediction_rate"] for n in order],
                color=["#7570b3", "#d95f02", "#1b9e77", "#e7298a"])
    axes[2].set_xticks(range(len(order)), [n.replace("_", "\n") for n in order], fontsize=6)
    axes[2].set_ylabel("fraction of predictions using find")
    axes[2].set_title("Utility-cap mechanism")
    axes[2].grid(True, axis="y", alpha=0.25)
    fig.suptitle(f"Post-hoc 2x2 factorial (common n={len(common)} ALFA tasks)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "interaction.png", bbox_inches="tight")
    plt.close(fig)

    fig2, ax = plt.subplots(figsize=(6.4, 3.8), dpi=180)
    colors = {"control": "#7570b3", "cap_only": "#d95f02", "quality_only": "#1b9e77", "curated": "#e7298a"}
    for name, paths in ARMS.items():
        rows = jlines(REPO / paths["run"] / "metrics.jsonl")
        evals = [(r["step"], r["ce"]) for r in rows if r.get("event") == "eval"]
        ax.plot([s for s, _ in evals], [c for _, c in evals], marker=".", label=name.replace("_", " "), color=colors[name])
    ax.set_xlabel("SFT update")
    ax.set_ylabel("dev assistant CE (nats/token)")
    ax.set_title("Development CE: quality filters track control; cap tracks curated")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, frameon=False)
    fig2.tight_layout()
    fig2.savefig(OUT / "dev_curves.png", bbox_inches="tight")
    plt.close(fig2)

    print(json.dumps({"common": len(common), "audit_clean": len(clean), "metrics": metrics, "interaction": interaction}, indent=2))
    print(f"wrote {OUT / 'results.json'} and {OUT / 'interaction.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
