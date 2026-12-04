"""Statistics of the proxy `embed` re-score (Linux, 2026-12-02/03) for docs/sft/report.md.

    python -m eval_nl2bash.proxy_rescore_stats --root <dir with runs/eval_nl2bash/...> \
        --audit-dir eval_nl2bash/results/data_audit --out docs/sft/eval/proxy_rescore.json

Inputs are the per-model folders produced by run_all.sh plus the proxy re-score:
`<model>/icalfa/scores_{embed,tfidf}.jsonl` (legacy embed, tfidf) and
`<model>/icalfa_proxy/scores_embed.jsonl` (embed through ollama_truncate_proxy).

The factorial statistics reuse scripts/analyze_factorial.py's own functions
(exact McNemar, bootstrap with seed 1337 and 10,000 resamples, interaction
(curated - cap_only) - (quality_only - control)). As a check, the script first
recomputes the published legacy embed interaction from the legacy scores and
stops if it does not reproduce +6.92 pp [-1.04, +14.88] on 289 tasks.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import analyze_factorial as af  # noqa: E402  (the factorial's own statistics)
from eval_nl2bash import nl2sh_data, stats  # noqa: E402
from eval_nl2bash.audit_training_arms import touched_indices  # noqa: E402

MODELS = ("base", "curated", "control", "quality_only", "cap_only")
FACTORIAL = ("curated", "cap_only", "quality_only", "control")


def jl(path: Path) -> dict[int, dict]:
    return {int(r["index"]): r for r in (json.loads(l) for l in path.read_text().splitlines() if l.strip())}


def ok(rows: dict[int, dict]) -> set[int]:
    return {i for i, r in rows.items() if r["status"] == "ok"}


def block(rows: dict[int, dict], indices: set[int]) -> dict:
    return stats.summarize_binary([int(rows[i]["score"]) for i in sorted(indices)])


def per_model(rows: dict[int, dict], difficulty: dict[int, int], audit_ex: set[int]) -> dict:
    valid = ok(rows)
    revised = set(nl2sh_data.KNOWN_REVISED_TEST_INDICES)
    return {"excluding_errors": block(rows, valid),
            "errors_as_wrong": stats.summarize_binary([int(rows[i]["score"]) if i in valid else 0 for i in range(300)]),
            "benchmark_errors": sorted(set(range(300)) - valid),
            "by_difficulty_correct": [sum(int(rows[i]["score"]) for i in valid if difficulty[i] == d) for d in (0, 1, 2)],
            "excluding_revised_rows": block(rows, valid - revised),
            "audit_clean": block(rows, valid - audit_ex)}


def paired(a: dict[int, dict], b: dict[int, dict]) -> dict:
    shared = ok(a) & ok(b)
    m = af.mcnemar(a, b, shared)
    return {"shared": len(shared), "a_correct": sum(int(a[i]["score"]) for i in shared),
            "b_correct": sum(int(b[i]["score"]) for i in shared), **m}


def factorial(embed: dict[str, dict], tfidf: dict[str, dict]) -> dict:
    common = set(range(300))
    for arm in FACTORIAL:
        common &= ok(embed[arm]) & ok(tfidf[arm])
    contrasts = {}
    for a, b in (("quality_only", "control"), ("curated", "cap_only"), ("cap_only", "control"), ("curated", "quality_only")):
        contrasts[f"{a}_vs_{b}"] = {"delta_pp": 100 * (af.acc(embed[a], common) - af.acc(embed[b], common)),
                                     **af.mcnemar(embed[a], embed[b], common)}
    inter = af.boot_interaction_acc(*(embed[a] for a in FACTORIAL), common)
    inter_tfidf = af.boot_interaction_acc(*(tfidf[a] for a in FACTORIAL), common)
    return {"common_n": len(common), "common_missing": sorted(set(range(300)) - common),
            "accuracy_pct": {a: 100 * af.acc(embed[a], common) for a in FACTORIAL},
            "contrasts": contrasts,
            "interaction_pp": {"estimate": 100 * inter["estimate"], "ci95": [100 * x for x in inter["ci95"]]},
            "tfidf_interaction_pp_same_set": {"estimate": 100 * inter_tfidf["estimate"],
                                             "ci95": [100 * x for x in inter_tfidf["ci95"]]}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="folder that contains runs/eval_nl2bash")
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ev = args.root / "runs" / "eval_nl2bash"
    preds ={m: jl(ev / m / "predictions.jsonl") for m in MODELS}
    difficulty = {i: int(r["difficulty"]) for i, r in preds["curated"].items()}
    legacy = {m: jl(ev / m / "icalfa" / "scores_embed.jsonl") for m in MODELS}
    proxy = {m: jl(ev / m / "icalfa_proxy" / "scores_embed.jsonl") for m in MODELS}
    tfidf = {m: jl(ev / m / "icalfa" / "scores_tfidf.jsonl") for m in MODELS}

    check = factorial(legacy, tfidf)
    got = check["interaction_pp"]
    if check["common_n"] != 289 or round(got["estimate"], 2) != 6.92 or \
            [round(x, 2) for x in got["ci95"]] != [-1.04, 14.88]:
        raise SystemExit(f"legacy interaction not reproduced: n={check['common_n']} {got}")

    audit_ex = touched_indices(args.audit_dir, "alfa_icalfa")
    flips = {}
    for m in MODELS:
        both = ok(legacy[m]) & ok(proxy[m])
        flips[m] = sorted(i for i in both if legacy[m][i]["score"] != proxy[m][i]["score"])
    report = {
        "source": "Linux proxy re-score, archive eval_for_simone.tgz sha256 7bb229421cf7831482d7866d74fe6bd3662dd2d9399804f75edef135cff93cee",
        "judge_backend": "ollama-truncate-proxy/1",
        "legacy_check": {"factorial_interaction_reproduced": check["interaction_pp"], "common_n": check["common_n"]},
        "audit_clean_excluded_alfa_tasks": sorted(audit_ex),
        "models": {m: per_model(proxy[m], difficulty, audit_ex) for m in MODELS},
        "paired": {"curated_vs_control": paired(proxy["curated"], proxy["control"]),
                   "curated_vs_base": paired(proxy["curated"], proxy["base"]),
                   "control_vs_base": paired(proxy["control"], proxy["base"])},
        "factorial": factorial(proxy, tfidf),
        "legacy_vs_proxy_flips_among_ok": {**flips, "n_pairs_ok_in_both": sum(len(ok(legacy[m]) & ok(proxy[m])) for m in MODELS)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"legacy_check": report["legacy_check"], "paired": report["paired"],
                      "factorial": {k: report["factorial"][k] for k in ("common_n", "accuracy_pct", "interaction_pp", "tfidf_interaction_pp_same_set")}},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
