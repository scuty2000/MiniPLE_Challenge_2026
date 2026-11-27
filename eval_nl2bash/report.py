"""Base-vs-SFT report from the files written by run_all.sh (phase 6).

    python -m eval_nl2bash.report --base-dir runs/eval/base --sft-dir runs/eval/sft \
        --judge-validation runs/eval_nl2bash/phase1/judge_validation_trunc --out-dir runs/eval/report \
        [--audit-dir eval_nl2bash/results/data_audit --arm train_curated]

Primary test: the 300 InterCode-ALFA tasks (icalfa-aligned). Secondary test:
feature/data's NL2Bash official test (606; offline metrics and masked CE).
The two tests overlap slightly (feature/data report), so they are reported
separately, never pooled. With --audit-dir/--arm, every test metric is also
reported on the tasks that the SFT model's training arm does not
near-duplicate (audit_training_arms.py), and dev CE on the dev items no arm
near-duplicates.

Reads only measured outputs; anything missing is printed as "not run" and
never estimated. Writes report.md, report.json, plots/*.png and
result_eval.json (the evaluation fields of templates/result.json).

Statistics: 95% percentile bootstrap (10,000 resamples, seed 1337) over test
tasks; token-weighted ratio bootstrap for the masked loss; exact two-sided
McNemar on tasks scored without benchmark error for both models.

Error categories (automatic, mutually exclusive, applied in this order to
tasks the primary judge marks wrong):
  syntax           empty prediction or `bash -n` rejects it
  irrelevant       no stop token, or no utility in common with either gold
  wrong_utility    some utility shared, but the utility set differs from both golds
  wrong_flag       same utility set as a gold, but bashlint template differs
  wrong_argument   bashlint template matches a gold (utilities + flags), yet the
                   judge says wrong: argument values, or a judge false negative
Utilities are extracted lexically (first word of each pipeline/list segment,
skipping VAR=value and sudo), because bashlint knows only 124 utilities.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_nl2bash import common, data_splits, nl2sh_data, stats

PER_EXAMPLE = [("icalfa_embed", "icalfa embed (mxbai-embed-large, >0.75) [primary]"),
               ("icalfa_tfidf", "icalfa TF-IDF [secondary]"),
               ("exact_match", "exact match (bash or bash2, whitespace-normalized)"),
               ("syntax_valid", "syntactically valid (bash -n)"),
               ("template_match", "template accuracy (bashlint, args ignored)")]
BENCHMARKS = [("hellaswag", "acc_norm"), ("piqa", "acc"), ("arc_easy", "acc"),
              ("arc_challenge", "acc_norm")]
CATEGORIES = ["syntax", "irrelevant", "wrong_utility", "wrong_flag", "wrong_argument"]
NOT_RUN = "not run"


# ----------------------------------------------------------------- loading

def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def load_model_dir(d: Path) -> dict[str, Any]:
    m: dict[str, Any] = {"dir": str(d)}
    m["predictions"] = {r["index"]: r for r in _jsonl(d / "predictions.jsonl")}
    m["meta"] = _json(d / "predictions.meta.json")
    for mode in ("embed", "tfidf"):
        m[f"icalfa_{mode}_rows"] = {r["index"]: r for r in _jsonl(d / "icalfa" / f"scores_{mode}.jsonl")}
        m[f"icalfa_{mode}_summary"] = _json(d / "icalfa" / f"summary_{mode}.json")
    m["classic"] = {r["index"]: r for r in _jsonl(d / "classic" / "classic_scores.jsonl")}
    m["loss"] = _json(d / "masked_loss_test.json")
    m["loss_dev"] = _json(d / "masked_loss_dev.json")
    m["nl2bash"] = {"predictions": {r["index"]: r for r in _jsonl(d / "nl2bash" / "predictions.jsonl")},
                    "classic": {r["index"]: r for r in _jsonl(d / "nl2bash" / "classic" / "classic_scores.jsonl")},
                    "loss": _json(d / "nl2bash" / "masked_loss.json")}
    m["benchmarks"] = _json(d / "retention" / "benchmarks.json")
    m["l2"] = _json(d / "retention" / "l2_ce.json")
    return m


def per_example(m: dict, metric: str) -> dict[int, int]:
    """index -> 0/1, only where the metric was measured (icalfa: status ok)."""
    if metric.startswith("icalfa_"):
        return {i: r["score"] for i, r in m[f"{metric}_rows"].items() if r["status"] == "ok"}
    return {i: r[metric] for i, r in m["classic"].items() if metric in r}


# ------------------------------------------------------------- utilities

_SEGMENT = re.compile(r"\|\||&&|[|;&`]|\$\(|\)")


def lex_utilities(cmd: str) -> set[str]:
    out = set()
    for seg in _SEGMENT.split(cmd):
        words = [w for w in seg.strip().split() if w]
        while words and (re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", words[0]) or words[0] in ("sudo", "time", "nohup", "env")):
            words.pop(0)
        if words and not words[0].startswith(("-", ">", "<", "'", '"', "$")):
            out.add(words[0].rsplit("/", 1)[-1])
    return out


def categorize(pred: dict, classic: dict | None) -> str:
    p = pred["prediction"]
    if not p.strip() or (classic is not None and not classic["syntax_valid"]):
        return "syntax"
    pu = lex_utilities(p)
    golds = [lex_utilities(pred["bash"]), lex_utilities(pred["bash2"])]
    if pred.get("no_stop") or not any(pu & g for g in golds):
        return "irrelevant"
    if not any(pu == g for g in golds):
        return "wrong_utility"
    if classic is None or not classic.get("template_match"):
        return "wrong_flag"
    return "wrong_argument"


# ------------------------------------------------------------ statistics

def accuracy_table(models: dict[str, dict], difficulty: dict[int, int]) -> dict:
    out: dict[str, Any] = {}
    for metric, _ in PER_EXAMPLE:
        out[metric] = {}
        for name, m in models.items():
            vals = per_example(m, metric)
            if not vals:
                out[metric][name] = None
                continue
            block = {"all": stats.summarize_binary(list(vals.values()))}
            for d in (0, 1, 2):
                block[str(d)] = stats.summarize_binary([v for i, v in vals.items() if difficulty[i] == d])
            block["excluding_revised_rows"] = stats.summarize_binary(
                [v for i, v in vals.items() if i not in nl2sh_data.KNOWN_REVISED_TEST_INDICES])
            out[metric][name] = block
    return out


def loss_table(models: dict[str, dict], difficulty: dict[int, int]) -> dict:
    out = {}
    for name, m in models.items():
        loss = m["loss"]
        if not loss:
            out[name] = None
            continue
        pairs = loss["per_example_ce_sum_and_count"]  # test order == index order
        block = {"all": {"ce": loss["ce"], "ci95": list(stats.bootstrap_ratio_ci(pairs)),
                         "supervised_tokens": loss["supervised_tokens"],
                         "nonpad_input_tokens": loss["nonpad_input_tokens"]}}
        for d in (0, 1, 2):
            sub = [p for i, p in enumerate(pairs) if difficulty[i] == d]
            block[str(d)] = {"ce": sum(a for a, _ in sub) / sum(b for _, b in sub),
                             "ci95": list(stats.bootstrap_ratio_ci(sub))}
        out[name] = block
    return out


def mcnemar(models: dict[str, dict], metric: str) -> dict | None:
    if not all(per_example(m, metric) for m in models.values()):
        return None
    a, b = (per_example(models["base"], metric), per_example(models["sft"], metric))
    common_idx = sorted(set(a) & set(b))
    only_base = sum(1 for i in common_idx if a[i] == 1 and b[i] == 0)
    only_sft = sum(1 for i in common_idx if a[i] == 0 and b[i] == 1)
    return {"n_paired": len(common_idx), "base_only_correct": only_base,
            "sft_only_correct": only_sft, "both_correct": sum(1 for i in common_idx if a[i] and b[i]),
            "p_value_exact_two_sided": stats.mcnemar_exact(only_base, only_sft)}


def error_analysis(m: dict, judge: str = "icalfa_embed", per_cat: int = 3) -> dict | None:
    vals = per_example(m, judge)
    if not vals:
        return None
    wrong = [i for i, v in sorted(vals.items()) if v == 0]
    cats: dict[str, list[int]] = {c: [] for c in CATEGORIES}
    for i in wrong:
        cats[categorize(m["predictions"][i], m["classic"].get(i))].append(i)
    examples = {c: [{"index": i, "difficulty": m["predictions"][i]["difficulty"],
                     "nl": m["predictions"][i]["nl"], "prediction": m["predictions"][i]["prediction"],
                     "bash": m["predictions"][i]["bash"]} for i in ids[:per_cat]]
                for c, ids in cats.items()}
    return {"n_wrong": len(wrong), "counts": {c: len(v) for c, v in cats.items()},
            "indices": cats, "examples": examples}


CLASSIC = ("exact_match", "syntax_valid", "template_match")


def nl2bash_table(models: dict[str, dict], exclude: set[int] | None = None) -> dict:
    out = {}
    for name, m in models.items():
        c = m["nl2bash"]["classic"]
        loss = m["nl2bash"]["loss"]
        if not c and not loss:
            out[name] = None
            continue
        row = {}
        for metric in CLASSIC:
            vals = [r[metric] for i, r in sorted(c.items()) if metric in r]
            row[metric] = stats.summarize_binary(vals) if vals else None
            if exclude is not None and vals:
                row[metric + "_untouched"] = stats.summarize_binary(
                    [r[metric] for i, r in sorted(c.items()) if metric in r and i not in exclude])
        if loss:
            pairs = loss["per_example_ce_sum_and_count"]
            row["masked_ce"] = {"ce": loss["ce"], "ci95": list(stats.bootstrap_ratio_ci(pairs))}
        out[name] = row
    return out


def dev_table(models: dict[str, dict], exclude: set[int] | None) -> dict:
    from eval_nl2bash.audit_training_arms import subset_ce

    out = {}
    for name, m in models.items():
        loss = m["loss_dev"]
        if not loss:
            out[name] = None
            continue
        row = {"ce": loss["ce"], "examples": loss["examples"]}
        if exclude is not None:
            row["untouched_by_any_arm"] = subset_ce(loss["per_example_ce_sum_and_count"], exclude)
        out[name] = row
    return out


def untouched_alfa(models: dict[str, dict], exclude: set[int]) -> dict:
    out = {}
    for metric in ("icalfa_embed", "icalfa_tfidf", "template_match"):
        out[metric] = {}
        for name, m in models.items():
            vals = per_example(m, metric)
            out[metric][name] = (stats.summarize_binary([v for i, v in vals.items() if i not in exclude])
                                 if vals else None)
    return out


def benchmark_table(models: dict[str, dict]) -> dict:
    out = {}
    for name, m in models.items():
        res = (m["benchmarks"] or {}).get("results")
        row = {}
        for task, primary in BENCHMARKS:
            r = (res or {}).get(task)
            row[task] = None if r is None else {"primary_metric": primary,
                                                "acc": r.get("acc,none"), "acc_norm": r.get("acc_norm,none"),
                                                "limit": (m["benchmarks"] or {}).get("limit")}
        row["l2_ce"] = None if not m["l2"] else {"loss": m["l2"]["loss"], "batch_size": m["l2"]["batch_size"],
                                                  "dtype": m["l2"]["dtype"]}
        out[name] = row
    return out


def judge_validation(path: Path | None) -> dict | None:
    if path is None or not (path / "validation_summary.json").exists():
        return None
    data = json.loads((path / "validation_summary.json").read_text())
    out = {}
    for key, s in data.items():
        def acc(block):
            e = block["excluding_errors"]
            return {"accuracy": e["accuracy"], "ci95": e["ci95"], "n": e["n"],
                    "benchmark_errors": block["n_benchmark_errors"]}
        out[key] = {"all": acc(s["overall"]), **{d: acc(b) for d, b in s["by_difficulty"].items()}}
        if "alt_distinct_from_gold" in s:
            out[key]["bash2_differs_from_bash"] = acc(s["alt_distinct_from_gold"])
    return out


# --------------------------------------------------------------- output

def fmt(block: dict | None) -> str:
    if not block or block.get("n", 0) == 0 or block.get("accuracy") is None:
        return NOT_RUN
    lo, hi = block["ci95"]
    return f"{block['accuracy']:.3f} [{lo:.3f}, {hi:.3f}] (n={block['n']})"


def fmt_loss(block: dict | None) -> str:
    if not block:
        return NOT_RUN
    lo, hi = block["ci95"]
    return f"{block['ce']:.4f} [{lo:.4f}, {hi:.4f}]"


def render_markdown(r: dict) -> str:
    L = ["# NL→Bash evaluation: base vs SFT", "",
         f"Test: NL2SH-ALFA test (300 hand-verified tasks), dataset revision `{r['dataset_revision']}`.",
         "Primary judge: icalfa 0.3.6 `embed` mode, mxbai-embed-large via Ollama, cosine > 0.75. "
         "Secondary: `tfidf` (original InterCode). Accuracy excludes benchmark errors "
         "(counted separately). 95% bootstrap CIs.", ""]
    jv = r["judge_validation"]
    L += ["## Judge validation (phase 1, no model involved)", ""]
    if jv:
        L += ["| set / mode | all | diff 0 | diff 1 | diff 2 | note |", "|---|---|---|---|---|---|"]
        for key, b in jv.items():
            note = ("bash2≠bash only: " + fmt(b["bash2_differs_from_bash"])) if "bash2_differs_from_bash" in b else ""
            L.append(f"| {key} | {fmt(b['all'])} | {fmt(b.get('0'))} | {fmt(b.get('1'))} | {fmt(b.get('2'))} | {note} |")
        L += ["", "gold = sanity (expect ~1), alt = acceptance of bash2 (recall), "
              "rotated = bash of task (i+10) mod 300 (false-positive rate).", ""]
    else:
        L += [NOT_RUN, ""]
    L += ["## Main results", "", "| metric | base | SFT |", "|---|---|---|"]
    for metric, label in PER_EXAMPLE:
        row = r["accuracy"][metric]
        L.append(f"| {label} | {fmt((row.get('base') or {}).get('all'))} | {fmt((row.get('sft') or {}).get('all'))} |")
    L.append(f"| masked assistant-token CE on test (nats) | {fmt_loss((r['loss'].get('base') or {}).get('all'))} | "
             f"{fmt_loss((r['loss'].get('sft') or {}).get('all'))} |")
    for task, primary in BENCHMARKS:
        cells = []
        for name in ("base", "sft"):
            b = r["benchmarks"][name][task]
            if b is None or b[primary] is None:
                cells.append(NOT_RUN)
            else:
                raw = "/".join("-" if b[k] is None else f"{b[k]:.4f}" for k in ("acc", "acc_norm"))
                cells.append(f"{b[primary]:.4f} (acc/acc_norm {raw}"
                             + (f", limit {b['limit']}!" if b["limit"] else "") + ")")
        L.append(f"| {task} {primary} | {cells[0]} | {cells[1]} |")
    cells = [NOT_RUN if r["benchmarks"][n]["l2_ce"] is None else f"{r['benchmarks'][n]['l2_ce']['loss']:.6f}"
             for n in ("base", "sft")]
    L.append(f"| frozen L2 validation CE (128×2048, nats) | {cells[0]} | {cells[1]} |")
    L += ["", "Benchmarks and L2 CE are not split by difficulty (they are not NL2SH tasks).", "",
          "## By difficulty", "", "| metric | model | 0 (easy) | 1 (medium) | 2 (hard) | without revised rows |",
          "|---|---|---|---|---|---|"]
    for metric, label in PER_EXAMPLE:
        for name in ("base", "sft"):
            b = r["accuracy"][metric].get(name)
            if b is None:
                L.append(f"| {label} | {name} | {NOT_RUN} | | | |")
            else:
                L.append(f"| {label} | {name} | {fmt(b['0'])} | {fmt(b['1'])} | {fmt(b['2'])} | "
                         f"{fmt(b['excluding_revised_rows'])} |")
    for name in ("base", "sft"):
        b = r["loss"].get(name)
        L.append(f"| masked CE | {name} | " + (" | ".join(fmt_loss(b[d]) for d in "012") + " | |"
                                                  if b else f"{NOT_RUN} | | | |"))
    rob = r.get("robustness")
    if rob:
        L += ["", f"## ALFA tasks not near-duplicated by the SFT training arm (`{rob['arm']}`)", "",
              f"{rob['n_excluded_alfa']} of 300 tasks excluded (audit_training_arms.py, char 3-gram ≥ 0.7).", "",
              "| metric | base | SFT |", "|---|---|---|"]
        for metric, row in rob["alfa"].items():
            L.append(f"| {metric} | {fmt(row.get('base'))} | {fmt(row.get('sft'))} |")
    L += ["", "## Secondary test: NL2Bash official test (feature/data `test_nl2bash`, 606)", "",
          "Offline metrics only (icalfa covers ALFA). One gold per task. Not independent of ALFA.", "",
          "| metric | base | SFT |", "|---|---|---|"]
    nb = r["nl2bash"]
    for metric in CLASSIC + tuple(f"{c}_untouched" for c in CLASSIC):
        cells = [fmt((nb.get(n) or {}).get(metric)) for n in ("base", "sft")]
        if metric.endswith("_untouched") and cells == [NOT_RUN, NOT_RUN]:
            continue
        L.append(f"| {metric} | {cells[0]} | {cells[1]} |")
    L.append(f"| masked CE (nats) | {fmt_loss((nb.get('base') or {}).get('masked_ce'))} | "
             f"{fmt_loss((nb.get('sft') or {}).get('masked_ce'))} |")
    L += ["", f"## Dev (model-selection split, feature/data `dev`, {data_splits.EXPECTED_ROWS['dev']})", "",
          "| model | masked CE | CE on dev items no arm near-duplicates |", "|---|---|---|"]
    for name in ("base", "sft"):
        d = r["dev"].get(name)
        if not d:
            L.append(f"| {name} | {NOT_RUN} | |")
        else:
            u = d.get("untouched_by_any_arm")
            L.append(f"| {name} | {d['ce']:.4f} | " + (f"{u['ce']:.4f} (n={u['examples']})" if u else "-") + " |")
    L += ["", "## Paired comparison (McNemar, exact, two-sided)", "",
          "| judge | paired n | base only correct | SFT only correct | both | p |", "|---|---:|---:|---:|---:|---:|"]
    for metric in ("icalfa_embed", "icalfa_tfidf"):
        mc = r["mcnemar"][metric]
        L.append(f"| {metric} | " + (f"{mc['n_paired']} | {mc['base_only_correct']} | {mc['sft_only_correct']} | "
                                     f"{mc['both_correct']} | {mc['p_value_exact_two_sided']:.4g} |"
                                     if mc else f"{NOT_RUN} | | | | |"))
    L += ["", "## Generation diagnostics", "", "| model | no_stop | multiline | empty | benchmark errors (embed / tfidf) |",
          "|---|---:|---:|---:|---|"]
    for name in ("base", "sft"):
        d = r["diagnostics"][name]
        L.append(f"| {name} | {d['no_stop']} | {d['multiline']} | {d['empty']} | {d['errors_embed']} / {d['errors_tfidf']} |"
                 if d else f"| {name} | {NOT_RUN} | | | |")
    L += ["", "## Error analysis (primary judge, automatic categories)", ""]
    for name in ("base", "sft"):
        ea = r["errors"].get(name)
        L.append(f"### {name}")
        if not ea:
            L += [NOT_RUN, ""]
            continue
        L.append("Counts: " + ", ".join(f"{c} {ea['counts'][c]}" for c in CATEGORIES) + f" (wrong: {ea['n_wrong']})")
        L.append("")
        for c in CATEGORIES:
            for e in ea["examples"][c]:
                L.append(f"- **{c}** #{e['index']} (d{e['difficulty']}): {e['nl']!r} → `{e['prediction']}` (gold `{e['bash']}`)")
        L.append("")
    L += ["## Provenance", "", "```json", json.dumps(r["provenance"], indent=2), "```", ""]
    return "\n".join(L)


def plot(r: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row = r["accuracy"]["icalfa_embed"]
    if not row.get("base") or not row.get("sft"):
        return
    fig, ax = plt.subplots(figsize=(6, 3.5))
    labels = ["all", "0", "1", "2"]
    for k, name in enumerate(("base", "sft")):
        accs = [row[name][d]["accuracy"] for d in labels]
        lo = [a - row[name][d]["ci95"][0] for a, d in zip(accs, labels)]
        hi = [row[name][d]["ci95"][1] - a for a, d in zip(accs, labels)]
        ax.bar([i + 0.38 * k for i in range(4)], accs, 0.38, yerr=[lo, hi], capsize=3, label=name)
    ax.set_xticks([i + 0.19 for i in range(4)], ["all", "easy", "medium", "hard"])
    ax.set_ylabel("icalfa embed accuracy")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def result_json(r: dict, models: dict[str, dict]) -> dict:
    tmpl = json.loads((common.REPO_ROOT / "templates" / "result.json").read_text())
    sft_meta = models["sft"]["meta"] or {}
    tmpl["status"] = "evaluation_fields_filled_by_eval_nl2bash; training fields owned by feature/data"
    tmpl["track"] = "E"
    tmpl["starting_condition"] = "SFT from baselines/50b/final_l3_mix.pt (pretrained weights)"
    tmpl["base_checkpoint_sha256"] = common.BASE_CHECKPOINT_SHA256
    tmpl["inherited_training_tokens"] = 49_999_872_000
    tmpl["parameters"]["deployed"] = sft_meta.get("parameters")
    tmpl["data"]["tokenizer_sha256"] = "78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272"
    tmpl["data"]["validation_sha256"] = "cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8"
    tmpl["data"]["sources_and_revisions"] = r["provenance"]["sources"]
    tmpl["evaluation"]["checkpoint_sha256"] = sft_meta.get("checkpoint_sha256")
    tmpl["evaluation"]["benchmark_outputs"] = [str(Path(models[n]["dir"]) / "retention" / "benchmarks.json")
                                               for n in models]
    tmpl["evaluation"]["task_specific_outputs"] = ["report.json", "report.md"]
    tmpl["evaluation"]["test_set_status"] = ("InterCode-ALFA test (300, icalfa-aligned) and NL2Bash test (606) "
                                             "used only for this final report; model selection on feature/data dev")
    tmpl["evaluation"]["final_ce"] = (r["benchmarks"]["sft"]["l2_ce"] or {}).get("loss")
    tmpl["correctness_checks"] = r["provenance"]["correctness_checks"]
    tmpl["limitations"] = r["provenance"]["limitations"]
    return tmpl


def build(base_dir: Path, sft_dir: Path, judge_dir: Path | None, audit_dir: Path | None = None,
          arm: str | None = None) -> tuple[dict, dict]:
    models = {"base": load_model_dir(base_dir), "sft": load_model_dir(sft_dir)}
    test = nl2sh_data.load_test()
    difficulty = {r["index"]: r["difficulty"] for r in test}
    diag = {}
    for name, m in models.items():
        if not m["predictions"]:
            diag[name] = None
            continue
        p = m["predictions"].values()
        diag[name] = {"no_stop": sum(r["no_stop"] for r in p), "multiline": sum(r["multiline"] for r in p),
                      "empty": sum(r["prediction"] == "" for r in p),
                      "errors_embed": (m["icalfa_embed_summary"] or {}).get("overall", {}).get("n_benchmark_errors", NOT_RUN),
                      "errors_tfidf": (m["icalfa_tfidf_summary"] or {}).get("overall", {}).get("n_benchmark_errors", NOT_RUN)}
    ex_alfa = ex_nl2bash = ex_dev = None
    if audit_dir is not None:
        from eval_nl2bash.audit_training_arms import touched_indices

        ex_dev = touched_indices(audit_dir, "dev")
        if arm:
            ex_alfa = touched_indices(audit_dir, "alfa_icalfa", (arm,))
            ex_nl2bash = touched_indices(audit_dir, "test_nl2bash", (arm,))
    from eval_nl2bash import data_splits

    r = {"dataset_revision": nl2sh_data.DATASET_REVISION,
         "nl2bash": nl2bash_table(models, ex_nl2bash), "dev": dev_table(models, ex_dev),
         "robustness": ({"arm": arm, "n_excluded_alfa": len(ex_alfa), "alfa": untouched_alfa(models, ex_alfa),
                         "n_excluded_nl2bash": len(ex_nl2bash)} if ex_alfa is not None else None),
         "judge_validation": judge_validation(judge_dir),
         "accuracy": accuracy_table(models, difficulty), "loss": loss_table(models, difficulty),
         "mcnemar": {m: mcnemar(models, m) for m in ("icalfa_embed", "icalfa_tfidf")},
         "benchmarks": benchmark_table(models), "diagnostics": diag,
         "errors": {n: error_analysis(m) for n, m in models.items()},
         "provenance": {
             "sources": [{"name": nl2sh_data.DATASET_ID, "revision": nl2sh_data.DATASET_REVISION, "licence": "MIT"},
                         {"name": "icalfa", "version": "0.3.6", "licence": "MIT"},
                         {"name": "TellinaTool/nl2bash (bashlint, external)", "revision": "d6b9f5bdff45621d190134e31ab63b7bf7002190",
                          "licence": "GPL-3.0"}],
             "feature_data_split_sha256": {n: data_splits.EXPECTED_SHA256[n] for n in
                                           ("dev", "test_alfa", "test_nl2bash", "train_curated",
                                            "train_control_matched")},
             "audit_dir": str(audit_dir) if audit_dir else None, "sft_training_arm": arm,
             "fewshot_file_sha256": common.sha256_file(Path(__file__).resolve().parent / "prompts" / "base_fewshot.json"),
             "generation_meta": {n: m["meta"] for n, m in models.items()},
             "icalfa_runs": {n: {mode: (m[f"icalfa_{mode}_summary"] or {}).get("run") for mode in ("embed", "tfidf")}
                             for n, m in models.items()},
             "correctness_checks": ["eval_nl2bash/tests (mask/shift, loss vs manual CE, scorer protocol, splits)",
                                    "judge validation: gold / bash2 / rotated (see report)"],
             "limitations": ["icalfa gold for task 100 contradicts its query; 5 rows revised upstream (sensitivity column)",
                             "training arms keep lexical near-duplicates of test/dev under a stricter matcher (untouched-subset columns)",
                             "ALFA and NL2Bash tests overlap slightly; reported separately",
                             "base model uses a plain-text 5-shot prompt (no chat tokens), SFT the chat template",
                             "bashlint covers 124 utilities; error categories are automatic heuristics",
                             "icalfa Docker images built with unpinned apt packages (image ids recorded)"]}}
    return r, models


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--sft-dir", type=Path, required=True)
    parser.add_argument("--judge-validation", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, default=None)
    parser.add_argument("--arm", choices=["train_curated", "train_control_matched"], default=None,
                        help="training arm of the SFT checkpoint (for untouched-subset columns)")
    args = parser.parse_args()
    r, models = build(args.base_dir, args.sft_dir, args.judge_validation, args.audit_dir, args.arm)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "report.json").write_text(json.dumps(r, indent=2, ensure_ascii=False) + "\n")
    (args.out_dir / "report.md").write_text(render_markdown(r))
    (args.out_dir / "result_eval.json").write_text(json.dumps(result_json(r, models), indent=2) + "\n")
    plot(r, args.out_dir / "plots" / "icalfa_embed_by_difficulty.png")
    print(f"wrote {args.out_dir}/report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
