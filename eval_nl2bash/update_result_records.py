"""Bring docs/sft/eval/result_{curated,control}.json up to date with the later evaluation artefacts.

    python -m eval_nl2bash.update_result_records          # rewrite both records in place
    python -m eval_nl2bash.update_result_records --check  # exit 1 if a record is out of date

The two records were written for the seed-1337 checkpoints with the legacy `icalfa` embed
endpoint. Later artefacts added the truncating-proxy re-score, the five-seed replication, IFEval
and the human calibration of the judges. This script copies those numbers into each record from
the committed artefacts, so nothing is typed by hand:

* `docs/sft/eval/proxy_rescore.json`        -> metrics.icalfa.embed_proxy (primary embed)
* `docs/sft/eval/seed_summary.json`         -> metrics.seed_replication
* `eval_nl2bash/results/ifeval/*.json`      -> metrics.ifeval
* `eval_nl2bash/results/calibration/calibration.json` -> metrics.human_calibration

The legacy embed block is kept, marked as superseded. Limitations that the later artefacts made
out of date are rewritten. Every other field is left unchanged. Running the script twice gives
the same files.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EVAL_DOCS = REPO / "docs" / "sft" / "eval"
PROXY = EVAL_DOCS / "proxy_rescore.json"
SEEDS = EVAL_DOCS / "seed_summary.json"
IFEVAL_DIR = REPO / "eval_nl2bash" / "results" / "ifeval"
CALIBRATION = REPO / "eval_nl2bash" / "results" / "calibration" / "calibration.json"
ARMS = ("curated", "control")
IFEVAL_METRICS = ("prompt_level_strict", "inst_level_strict", "prompt_level_loose", "inst_level_loose")
SFT_PROMPT = "<|bos|><|user_start|>Write a bash command for: {prompt}<|user_end|><|assistant_start|>"


def rel(path: Path) -> str:
    return path.relative_to(REPO).as_posix()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(x: float, digits: int = 2) -> str:
    return f"{100 * x:.{digits}f}%"


def ifeval_block(arm: str, seed: int, seeds: dict) -> dict:
    own = load(IFEVAL_DIR / f"{arm}_s{seed}.json")
    base = load(IFEVAL_DIR / "base.json")
    echo = load(IFEVAL_DIR / "baseline_echo.json")
    pick = lambda d: {m: {k: d[m][k] for k in ("n", "correct", "accuracy")} for m in IFEVAL_METRICS}
    return {
        "protocol": "LEDGER entry 87 (frozen before any model was run); deterministic scoring, LEDGER entry 98",
        "dataset_revision": own["dataset_revision"],
        "n_prompts": own["n_prompts"],
        "n_instructions": own["n_instructions"],
        "decoding": "greedy, max 1,280 new tokens",
        "prompt": SFT_PROMPT,
        "prompt_note": ("SFT checkpoints get the training chat template, including the fixed prefix "
                        "'Write a bash command for: '. The scores measure instruction following under the "
                        "NL->Bash prompt; they do not separate the effect of fine-tuning from that of the prefix."),
        "this_checkpoint": pick(own),
        "base_raw_prompt": pick(base),
        "floor_echo_of_prompt": pick(echo),
        "five_seed_means": {
            m: {a: {k: seeds["arms"][f"ifeval_{m}"][a][k] for k in ("n", "mean", "sd")} for a in ARMS}
            for m in IFEVAL_METRICS
        },
        "sources": [rel(IFEVAL_DIR / f"{arm}_s{seed}.json"), rel(IFEVAL_DIR / "base.json"),
                    rel(IFEVAL_DIR / "baseline_echo.json"), rel(SEEDS)],
    }


def seed_block(seeds: dict) -> dict:
    keys = ("embed", "tfidf", "dev_ce", "alfa_ce", "l2_ce", "hellaswag_acc_norm")
    return {
        "design": "pre-registered, LEDGER entries 85-86; seeds " + ", ".join(str(s) for s in seeds["seeds"]["curated"]),
        "unit": "seed; Welch 95% t-interval on mean(curated) - mean(control)",
        "arms": {k: {a: {s: seeds["arms"][k][a][s] for s in ("n", "mean", "sd", "min", "max")} for a in ARMS}
                 for k in keys},
        "curated_minus_control": {k: seeds["welch"][k] for k in keys},
        "two_level_bootstrap_embed": seeds["two_level_bootstrap"]["embed"],
        "source": rel(SEEDS),
    }


def calibration_block(arm: str, cal: dict) -> dict:
    judges = {j: {k: cal["judges"][j]["point"][k] for k in ("kappa", "precision", "sensitivity", "specificity",
                                                             "agreement")}
              for j in ("embed", "tfidf")}
    for j in judges:
        judges[j]["kappa_ci95"] = cal["judges"][j]["ci95"]["kappa"]
        judges[j]["precision_ci95"] = cal["judges"][j]["ci95"]["precision"]
    model = cal["models"]["embed"][arm]
    return {
        "design": "blind two-annotator labelling of 100 stratified curated/control ALFA predictions; "
                  "rubric eval_nl2bash/calibration/RUBRIC.md, frozen before sampling",
        "units": cal["n_key"],
        "inter_annotator": {k: cal["inter_annotator"][k] for k in ("raw_agreement", "cohen_kappa")},
        "judge_vs_human": judges,
        "this_arm": {
            "embed_judge_accuracy": model["judge_accuracy"],
            "human_accuracy_estimate": model["human_accuracy_estimate"],
            "human_accuracy_ci95": cal["model_human_ci95"][f"human.{arm}"],
            "labelled_units": model["labelled_units"],
        },
        "source": rel(CALIBRATION),
    }


def proxy_block(arm: str, proxy: dict) -> dict:
    m = proxy["models"][arm]
    return {
        "role": "primary embed result (legacy block 'embed' is superseded)",
        "backend": proxy["judge_backend"] + ", icalfa 0.3.6, mxbai-embed-large",
        "excluding_errors": m["excluding_errors"],
        "errors_as_wrong": m["errors_as_wrong"],
        "benchmark_errors": m["benchmark_errors"],
        "by_difficulty_correct": m["by_difficulty_correct"],
        "excluding_revised_rows": m["excluding_revised_rows"],
        "audit_clean": m["audit_clean"],
        "source": rel(PROXY),
    }


def limitations(old: list[str], arm: str, proxy: dict, seeds: dict, cal: dict) -> list[str]:
    emb = seeds["arms"]["embed"]
    w = seeds["welch"]["embed"]
    j = cal["judges"]
    errors = proxy["models"][arm]["benchmark_errors"]
    rules = [
        (("Single seed (1337)", "This record describes the seed-1337"),
         "This record describes the seed-1337 checkpoint. The arm comparison was replicated with five seeds per "
         f"arm (metrics.seed_replication): embed {pct(emb['curated']['mean'])} curated vs "
         f"{pct(emb['control']['mean'])} control, difference {100 * w['diff']:+.2f} pp, Welch 95% CI "
         f"[{100 * w['ci95'][0]:+.2f}, {100 * w['ci95'][1]:+.2f}]. Single-checkpoint numbers here are one draw "
         "of that distribution."),
        (("icalfa embed used the legacy", "The legacy icalfa embed block"),
         "The legacy icalfa embed block (512-token Ollama endpoint; benchmark errors curated 3, control 7, base 3) "
         "is kept for history. The primary embed numbers are the truncating-proxy re-score "
         "(metrics.icalfa.embed_proxy), with "
         + (f"{len(errors)} benchmark error{'s' if len(errors) > 1 else ''} for this arm "
            f"(task {', '.join(str(e) for e in errors)}, an icalfa bug, not a length error)." if errors
            else "no benchmark errors for this arm.")),
        (("No human evaluation", "Functional scores are automatic judge outputs; a blind"),
         "Functional scores are automatic judge outputs; a blind two-annotator calibration on "
         f"{cal['n_key']} units finds moderate agreement with humans (kappa embed {j['embed']['point']['kappa']:.2f}, "
         f"TF-IDF {j['tfidf']['point']['kappa']:.2f}; embed precision {j['embed']['point']['precision']:.2f}), so "
         "they are estimates, not measured functional accuracy (metrics.human_calibration)."),
        (("Decontamination is lexical",),
         "Decontamination is lexical (exact and character n-gram); semantic duplicates may survive. Near-duplicate "
         "removal uses the pipeline's word-token thresholds (prompt 0.80, command 0.90) against the held-out data; "
         "inside the training pool only exact normalized duplicate pairs are removed. A stricter character-3gram "
         "audit still flags residual neighbours; they were kept and measured (metrics.audit_clean and "
         "metrics.icalfa.embed_proxy.audit_clean), and the conclusions do not change."),
        (("BF16 generation is not bitwise stable",),
         "BF16 generation is not bitwise stable: across three greedy generations of the same curated checkpoint and "
         "prompts, the three pairs share 232/221/260 of 300 predictions (68/79/40 changed); ALFA accuracy spans "
         "82-86/300 (embed, proxy) and 54-56/300 (tfidf), with all 900 task scores per judge ok "
         "(docs/sft/eval/generation_variability.json)."),
    ]
    out = []
    for item in old:
        for prefixes, new in rules:
            if item.startswith(prefixes):
                item = new
                break
        out.append(item)
    ifeval_note = ("IFEval prompts for this checkpoint use the training chat template, whose prefix is "
                   "'Write a bash command for: ' (pre-registered, LEDGER entry 87). IFEval therefore measures "
                   "instruction following under the NL->Bash prompt and cannot separate fine-tuning from the prefix.")
    if not any(i.startswith("IFEval prompts for this checkpoint") for i in out):
        out.append(ifeval_note)
    return out


def updated(arm: str) -> tuple[Path, dict]:
    path = EVAL_DOCS / f"result_{arm}.json"
    rec = load(path)
    proxy, seeds, cal = load(PROXY), load(SEEDS), load(CALIBRATION)
    ev = rec["evaluation"]
    metrics = ev["metrics"]
    metrics["icalfa"]["embed"]["superseded_by"] = "embed_proxy"
    metrics["icalfa"]["embed_proxy"] = proxy_block(arm, proxy)
    metrics["seed_replication"] = seed_block(seeds)
    metrics["ifeval"] = ifeval_block(arm, rec["seed"], seeds)
    metrics["human_calibration"] = calibration_block(arm, cal)
    outputs = ev["task_specific_outputs"]
    for p in (rel(PROXY), rel(SEEDS), rel(IFEVAL_DIR / f"{arm}_s{rec['seed']}.json"), rel(CALIBRATION)):
        if p not in outputs:
            outputs.append(p)
    rec["limitations"] = limitations(rec["limitations"], arm, proxy, seeds, cal)
    rec["record_updates"] = [
        "Evaluation fields extended by eval_nl2bash/update_result_records.py from the committed proxy re-score, "
        "seed replication, IFEval and human-calibration artefacts; the original seed-1337 fields are unchanged."
    ]
    return path, rec


def dump(rec: dict) -> str:
    return json.dumps(rec, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="report out-of-date records without writing")
    args = ap.parse_args(argv)
    stale = []
    for arm in ARMS:
        path, rec = updated(arm)
        text = dump(rec)
        if path.read_text(encoding="utf-8") != text:
            stale.append(rel(path))
            if not args.check:
                path.write_text(text, encoding="utf-8")
    if args.check:
        print("out of date: " + ", ".join(stale) if stale else "up to date")
        return 1 if stale else 0
    print("updated: " + ", ".join(stale) if stale else "already up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
