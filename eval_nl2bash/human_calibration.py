"""Calibrate the icalfa judges against blind human labels (Track E requirement).

The rubric is in calibration/RUBRIC.md, frozen before labelling.

    python -m eval_nl2bash.human_calibration sample --run curated=runs/eval_nl2bash/curated \
        --run control=runs/eval_nl2bash/control --n 100 --out-dir runs/eval_nl2bash/calibration
    python -m eval_nl2bash.human_calibration label --dir runs/eval_nl2bash/calibration --annotator simone
    python -m eval_nl2bash.human_calibration analyze --dir runs/eval_nl2bash/calibration

**Sampling unit.** One distinct (task, normalized prediction) pair taken from the given runs,
restricted to rows that both judges scored without a benchmark error. An identical
prediction for the same task from several models is labelled once.

**Strata.** Units are grouped by the two judge decisions (embed × tfidf: 1/1, 1/0, 0/1, 0/0),
so that judge disagreements and positives are well represented. Each stratum gets a
proportional share of n, with at least --min-per-stratum units (capped at the stratum size).
Units are drawn with random.Random(--seed). The analysis weights each unit by
N_h / n_h (inverse inclusion probability), so estimates refer to the whole population of
scored units, not to the over-sampled strata. Units labelled "?" are dropped and the weights
are recomputed within their stratum; the dropped count is reported.

**Blindness.** `to_label.csv` contains only an item id, the request, the two references and
the prediction, in a seeded random order. Model names and judge scores are only in
`key.jsonl`, which annotators must not open before they finish.

**Outputs of analyze.** For each judge versus the human labels: weighted agreement,
sensitivity, specificity, precision and Cohen's kappa, with stratified-bootstrap 95% CIs;
inter-annotator kappa on the independent labels; and, per model, the human-estimated
functional accuracy (post-stratified by judge outcome) next to the judge's accuracy on the
same rows.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_nl2bash.stats import BOOTSTRAP_SEED

JUDGES = ("embed", "tfidf")
LABEL_FILE = re.compile(r"^labels_(?P<annotator>[A-Za-z0-9_-]+)\.csv$")
VALID = {"1": 1, "0": 0, "?": None}


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm_ws(text: str) -> str:
    return " ".join(text.split())


# ------------------------------------------------------------------ sampling

def load_runs(runs: dict[str, Path], subdirs: dict[str, str] | None = None) -> tuple[list[dict], dict]:
    """Rows (model, index, ...) scored ok by both judges, plus exclusion counts and file hashes.

    subdirs maps each judge to the run sub-folder holding its scores (default "icalfa").
    """
    subdirs = {j: (subdirs or {}).get(j, "icalfa") for j in JUDGES}
    rows, info = [], {"excluded_benchmark_errors": {}, "files": {}, "score_subdirs": subdirs}
    for model, d in runs.items():
        preds = {r["index"]: r for r in _jsonl(d / "predictions.jsonl")}
        paths = {j: d / subdirs[j] / f"scores_{j}.jsonl" for j in JUDGES}
        scores = {j: {r["index"]: r for r in _jsonl(paths[j])} for j in JUDGES}
        info["files"][model] = {"predictions.jsonl": _sha256(d / "predictions.jsonl"),
                                **{f"{subdirs[j]}/scores_{j}.jsonl": _sha256(paths[j]) for j in JUDGES}}
        excluded = 0
        for i, p in sorted(preds.items()):
            s = {j: scores[j].get(i) for j in JUDGES}
            if any(x is None or x["status"] != "ok" for x in s.values()):
                excluded += 1
                continue
            rows.append({"model": model, "index": i, "nl": p["nl"], "bash": p["bash"],
                         "bash2": p.get("bash2"), "difficulty": p.get("difficulty"),
                         "prediction": p["prediction"],
                         **{j: int(s[j]["score"]) for j in JUDGES}})
        info["excluded_benchmark_errors"][model] = excluded
    return rows, info


def build_units(rows: list[dict]) -> list[dict]:
    """Group rows into distinct (task, normalized prediction) units."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["index"], norm_ws(r["prediction"]))].append(r)
    units = []
    for (index, _), members in sorted(groups.items()):
        first = members[0]
        units.append({"index": index, "nl": first["nl"], "bash": first["bash"], "bash2": first["bash2"],
                      "difficulty": first["difficulty"], "prediction": first["prediction"],
                      "models": sorted(m["model"] for m in members),
                      # deterministic scorer: members should agree; record it if not
                      "judge_consistent": all(m[j] == first[j] for m in members for j in JUDGES),
                      **{j: first[j] for j in JUDGES}})
    return units


def stratum(unit: dict) -> str:
    return f"embed{unit['embed']}_tfidf{unit['tfidf']}"


def allocate(sizes: dict[str, int], n: int, min_per_stratum: int) -> dict[str, int]:
    """Proportional allocation with a floor, capped by stratum size, summing to min(n, N)."""
    total = sum(sizes.values())
    n = min(n, total)
    alloc = {h: min(N, max(min_per_stratum, round(n * N / total))) for h, N in sizes.items()}
    while sum(alloc.values()) > n:  # trim the largest allocations above the floor
        h = max((h for h in alloc if alloc[h] > min(min_per_stratum, sizes[h])),
                key=lambda h: alloc[h], default=None)
        if h is None:
            break
        alloc[h] -= 1
    while sum(alloc.values()) < n:  # top up strata with spare units, largest first
        h = max((h for h in alloc if alloc[h] < sizes[h]), key=lambda h: sizes[h] - alloc[h])
        alloc[h] += 1
    return alloc


def draw(units: list[dict], n: int, seed: int, min_per_stratum: int) -> tuple[list[dict], dict]:
    by_h: dict[str, list[dict]] = defaultdict(list)
    for u in units:
        by_h[stratum(u)].append(u)
    sizes = {h: len(v) for h, v in sorted(by_h.items())}
    alloc = allocate(sizes, n, min_per_stratum)
    rng = random.Random(seed)
    chosen = []
    for h in sorted(by_h):
        for u in rng.sample(by_h[h], alloc[h]):
            chosen.append({**u, "stratum": h, "stratum_size": sizes[h], "stratum_n": alloc[h]})
    order = list(range(len(chosen)))
    random.Random(seed + 1).shuffle(order)  # blind presentation order
    for pos, k in enumerate(order):
        chosen[k]["item_id"] = f"item{pos + 1:03d}"
    chosen.sort(key=lambda u: u["item_id"])
    return chosen, {"strata_sizes": sizes, "allocation": alloc}


def cmd_sample(args) -> int:
    runs = {}
    for spec in args.run:
        name, _, path = spec.partition("=")
        runs[name] = Path(path)
    out = Path(args.out_dir)
    if (out / "key.jsonl").exists() and not args.force:
        raise SystemExit(f"{out}/key.jsonl exists: the sample is frozen (use --force only before labelling)")
    rows, info = load_runs(runs, {"embed": args.embed_subdir, "tfidf": args.tfidf_subdir})
    units = build_units(rows)
    chosen, design = draw(units, args.n, args.seed, args.min_per_stratum)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "key.jsonl", "w", encoding="utf-8") as h:
        for u in chosen:
            h.write(json.dumps(u, ensure_ascii=False) + "\n")
    with open(out / "to_label.csv", "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h)
        w.writerow(["item_id", "request", "reference_bash", "reference_bash2", "prediction"])
        for u in chosen:
            w.writerow([u["item_id"], u["nl"], u["bash"], u["bash2"] or "", u["prediction"]])
    per_model_rows = defaultdict(int)
    for r in rows:
        per_model_rows[r["model"]] += 1
    meta = {"created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "seed": args.seed, "n_requested": args.n, "n_drawn": len(chosen),
            "min_per_stratum": args.min_per_stratum, "runs": {k: str(v) for k, v in runs.items()},
            "population_units": len(units), "population_rows_per_model": dict(per_model_rows),
            "units_with_inconsistent_judges": sum(not u["judge_consistent"] for u in units),
            "rubric_sha256": _sha256(Path(__file__).resolve().parent / "calibration" / "RUBRIC.md"),
            **design, **info}
    (out / "design.json").write_text(json.dumps(meta, indent=2) + "\n")
    # population units are needed to evaluate per-model estimates; keep them with the key
    with open(out / "population.jsonl", "w", encoding="utf-8") as h:
        for u in units:
            h.write(json.dumps({k: u[k] for k in ("index", "prediction", "models", *JUDGES)},
                               ensure_ascii=False) + "\n")
    print(json.dumps({k: meta[k] for k in ("n_drawn", "population_units", "strata_sizes", "allocation",
                                           "excluded_benchmark_errors")}, indent=2))
    print(f"Blind file for annotators: {out / 'to_label.csv'} (do not open key.jsonl)")
    return 0


# ------------------------------------------------------------------ labelling

def read_labels(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as h:
        return {r["item_id"]: r for r in csv.DictReader(h)}  # last label per item wins


def cmd_label(args, inp=input, out=print) -> int:
    d = Path(args.dir)
    if not LABEL_FILE.match(f"labels_{args.annotator}.csv"):
        raise SystemExit("annotator name: letters, digits, _ or - only")
    with open(d / "to_label.csv", encoding="utf-8", newline="") as h:
        items = list(csv.DictReader(h))
    path = d / f"labels_{args.annotator}.csv"
    done = read_labels(path)
    new = not path.exists()
    with open(path, "a", encoding="utf-8", newline="") as h:
        w = csv.writer(h)
        if new:
            w.writerow(["item_id", "label", "note", "timestamp"])
        todo = [it for it in items if it["item_id"] not in done]
        out(f"{len(items) - len(todo)}/{len(items)} already labelled. Keys: 1 correct, 0 incorrect, "
            f"? unsure, q quit. Rubric: eval_nl2bash/calibration/RUBRIC.md")
        for k, it in enumerate(todo, 1):
            out(f"\n[{len(items) - len(todo) + k}/{len(items)}] {it['item_id']}\n"
                f"  request : {it['request']}\n  ref bash: {it['reference_bash']}\n"
                + (f"  ref bash2: {it['reference_bash2']}\n" if it["reference_bash2"] else "")
                + f"  PREDICTED: {it['prediction']}")
            while True:
                ans = inp("label [1/0/?/q]: ").strip()
                if ans in ("q", "Q"):
                    out("saved; resume later with the same command")
                    return 0
                if ans in VALID:
                    break
            note = inp("note (optional): ").strip()
            w.writerow([it["item_id"], ans, note, dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")])
            h.flush()
    out("all items labelled")
    return 0


# ------------------------------------------------------------------ analysis

def cohen_kappa(pairs: list[tuple[int, int]], weights: list[float] | None = None) -> float | None:
    if not pairs:
        return None
    w = weights or [1.0] * len(pairs)
    tot = sum(w)
    po = sum(wi for (a, b), wi in zip(pairs, w) if a == b) / tot
    pa = sum(wi for (a, _), wi in zip(pairs, w) if a == 1) / tot
    pb = sum(wi for (_, b), wi in zip(pairs, w) if b == 1) / tot
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def judge_metrics(items: list[dict], judge: str) -> dict:
    """Weighted confusion-based metrics; items carry 'human', judge outcome and 'weight'."""
    c = defaultdict(float)
    for it in items:
        c[(it["human"], it[judge])] += it["weight"]
    tp, fn, fp, tn = c[(1, 1)], c[(1, 0)], c[(0, 1)], c[(0, 0)]
    tot = tp + fn + fp + tn

    def ratio(a, b):
        return a / b if b else None

    return {"agreement": ratio(tp + tn, tot), "sensitivity": ratio(tp, tp + fn),
            "specificity": ratio(tn, tn + fp), "precision": ratio(tp, tp + fp),
            "kappa": cohen_kappa([(it["human"], it[judge]) for it in items], [it["weight"] for it in items]),
            "weighted_confusion": {"human1_judge1": tp, "human1_judge0": fn, "human0_judge1": fp, "human0_judge0": tn}}


def reweight(items: list[dict]) -> list[dict]:
    """Weight = N_h / (labelled units in stratum h)."""
    n_lab = defaultdict(int)
    for it in items:
        n_lab[it["stratum"]] += 1
    return [{**it, "weight": it["stratum_size"] / n_lab[it["stratum"]]} for it in items]


def bootstrap(items: list[dict], fn, samples: int, seed: int = BOOTSTRAP_SEED) -> dict:
    """Stratified bootstrap of every numeric field returned by fn(items)."""
    by_h = defaultdict(list)
    for it in items:
        by_h[it["stratum"]].append(it)
    rng = random.Random(seed)
    draws = defaultdict(list)
    for _ in range(samples):
        res = []
        for h, group in by_h.items():
            res.extend(group[rng.randrange(len(group))] for _ in group)
        for k, v in flatten(fn(reweight(res))).items():
            if v is not None:
                draws[k].append(v)
    out = {}
    for k, vals in draws.items():
        vals.sort()
        out[k] = [vals[int(0.025 * len(vals))], vals[min(len(vals) - 1, int(0.975 * len(vals)))]]
    return out


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (int, float)) or v is None:
            out[key] = v
    return out


def final_labels(d: Path) -> tuple[dict[str, int | None], dict]:
    annot = {m["annotator"]: read_labels(d / p.name)
             for p in sorted(d.iterdir()) if (m := LABEL_FILE.match(p.name))}
    if not annot:
        raise SystemExit("no labels_<annotator>.csv files yet")
    adjud = read_labels(d / "adjudication.csv")
    names = sorted(annot)
    ids = sorted(set().union(*annot.values()))
    final, disagreements, pairs = {}, [], []
    for i in ids:
        labs = {a: VALID[annot[a][i]["label"]] for a in names if i in annot[a]}
        if i in adjud:
            final[i] = VALID[adjud[i]["label"]]
        elif len(set(labs.values())) == 1:
            final[i] = next(iter(labs.values()))
        else:
            disagreements.append({"item_id": i, **{a: annot[a][i]["label"] for a in labs}})
        if len(names) >= 2 and all(a in labs and labs[a] is not None for a in names[:2]):
            pairs.append((labs[names[0]], labs[names[1]]))
    inter = {"annotators": names, "n_pairs_both_decided": len(pairs),
             "raw_agreement": (sum(a == b for a, b in pairs) / len(pairs)) if pairs else None,
             "cohen_kappa": cohen_kappa(pairs) if len(names) >= 2 else None,
             "pending_adjudication": [x for x in disagreements]}
    return final, inter


def model_estimates(population: list[dict], labelled: list[dict], judge: str) -> dict:
    """Post-stratified human accuracy per model vs the judge's accuracy on the same rows.

    For model m: sum over strata h of N_hm * (mean human label of the sampled units of m in
    h), divided by m's rows. If m has no sampled unit in h, the stratum mean over all models
    is used (fallback reported). Exact whenever the human labels equal a judge's decisions,
    since every stratum is homogeneous in both judges' outcomes.
    """
    models = sorted({m for u in population for m in u["models"]})
    by_h_all = defaultdict(list)
    for it in labelled:
        by_h_all[it["stratum"]].append(it["human"])
    out = {}
    for m in models:
        rows = [u for u in population if m in u["models"]]
        n_hm = defaultdict(int)
        for u in rows:
            n_hm[stratum(u)] += 1
        est, fallback, missing = 0.0, [], []
        for h, count in n_hm.items():
            mine = [it["human"] for it in labelled if it["stratum"] == h and m in it["models"]]
            pool = mine or by_h_all.get(h, [])
            if not mine:
                (fallback if pool else missing).append(h)
            if pool:
                est += count * sum(pool) / len(pool)
        out[m] = {"rows": len(rows), "judge_accuracy": sum(u[judge] for u in rows) / len(rows),
                  "human_accuracy_estimate": None if missing else est / len(rows),
                  "labelled_units": sum(m in it["models"] for it in labelled),
                  "strata_using_all_model_fallback": fallback, "strata_without_labels": missing}
    return out


def human_contrasts(population: list[dict], labelled: list[dict]) -> dict:
    """Human-estimated accuracy per model and every pairwise difference (first − second, sorted).

    The human estimate does not depend on the judge (strata are embed × tfidf), so it is
    bootstrapped once. Added after labelling (LEDGER entry 91), as a secondary descriptive CI.
    """
    est = {m: v["human_accuracy_estimate"] for m, v in model_estimates(population, labelled, JUDGES[0]).items()}
    out = {f"human.{m}": v for m, v in est.items()}
    names = sorted(est)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if est[a] is not None and est[b] is not None:
                out[f"diff.{a}-{b}"] = est[a] - est[b]
    return out


def cmd_analyze(args) -> int:
    d = Path(args.dir)
    key = {u["item_id"]: u for u in _jsonl(d / "key.jsonl")}
    population = _jsonl(d / "population.jsonl")
    final, inter = final_labels(d)
    unsure = [i for i, v in final.items() if v is None]
    labelled = reweight([{**key[i], "human": v} for i, v in sorted(final.items()) if v is not None])
    report = {"n_key": len(key), "n_labelled_decided": len(labelled), "n_unsure": len(unsure),
              "n_unlabelled": len(set(key) - set(final) - {x["item_id"] for x in inter["pending_adjudication"]}),
              "inter_annotator": inter, "judges": {}, "models": {}}
    for j in JUDGES:
        point = judge_metrics(labelled, j) if labelled else None
        ci = bootstrap(labelled, lambda its, j=j: judge_metrics(its, j), args.bootstrap) if labelled else {}
        report["judges"][j] = {"point": point, "ci95": ci}
        report["models"][j] = model_estimates(population, labelled, j) if labelled else None
    report["model_human_ci95"] = bootstrap(
        labelled, lambda its: human_contrasts(population, its), args.bootstrap) if labelled else {}
    missing_strata = sorted({u["stratum"] for u in key.values()} - {it["stratum"] for it in labelled})
    report["complete"] = (report["n_unlabelled"] == 0 and not inter["pending_adjudication"]
                          and not missing_strata)
    report["strata_without_decided_labels"] = missing_strata
    (d / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# Judge calibration against blind human labels", ""]
    if not report["complete"]:
        lines += [f"> **INCOMPLETE, numbers not valid yet:** {report['n_unlabelled']} unlabelled, "
                  f"{len(inter['pending_adjudication'])} awaiting adjudication, strata without decided "
                  f"labels: {missing_strata or 'none'}. Strata without labels drop out of every estimate.", ""]
    lines += [
             f"Decided labels: {report['n_labelled_decided']} of {report['n_key']} sampled units "
             f"({report['n_unsure']} unsure, {len(inter['pending_adjudication'])} awaiting adjudication). "
             "Metrics are weighted to the population of scored units; 95% stratified-bootstrap CIs.", "",
             "| judge | agreement | sensitivity | specificity | precision | kappa |", "|---|---|---|---|---|---|"]
    for j in JUDGES:
        p, ci = report["judges"][j]["point"], report["judges"][j]["ci95"]
        if not p:
            lines.append(f"| {j} | not available | | | | |")
            continue
        cell = lambda k: ("-" if p[k] is None else f"{p[k]:.3f}" + (f" [{ci[k][0]:.3f}, {ci[k][1]:.3f}]" if k in ci else ""))  # noqa: E731
        lines.append(f"| {j} | {cell('agreement')} | {cell('sensitivity')} | {cell('specificity')} | "
                     f"{cell('precision')} | {cell('kappa')} |")
    k = inter["cohen_kappa"]
    lines += ["", f"Inter-annotator: {', '.join(inter['annotators'])}; "
              + (f"Cohen's kappa {k:.3f} on {inter['n_pairs_both_decided']} items." if k is not None
                 else "single annotator, no agreement measured.")]
    for j in JUDGES:
        if report["models"][j]:
            lines += ["", f"Per model ({j} rows): judge accuracy vs human-estimated accuracy", ""]
            for m, v in report["models"][j].items():
                est = v["human_accuracy_estimate"]
                lines.append(f"- {m}: judge {v['judge_accuracy']:.3f}, human estimate "
                             + ("n/a (a stratum has no labels)" if est is None else f"{est:.3f}")
                             + f" (rows {v['rows']}, labelled units {v['labelled_units']}"
                             + (f", fallback strata {v['strata_using_all_model_fallback']}" if v["strata_using_all_model_fallback"] else "")
                             + ")")
    if report["model_human_ci95"]:
        lines += ["", "Human-estimated accuracy, 95% stratified-bootstrap CIs (secondary, descriptive):", ""]
        point = human_contrasts(population, labelled)
        for k, (lo, hi) in sorted(report["model_human_ci95"].items()):
            pt = point.get(k)
            lines.append(f"- {k}: " + ("n/a" if pt is None else f"{pt:+.3f}") + f" [{lo:+.3f}, {hi:+.3f}]")
    if inter["pending_adjudication"]:
        lines += ["", "Items awaiting adjudication (write adjudication.csv: item_id,label,note,timestamp):"]
        lines += [f"- {x}" for x in inter["pending_adjudication"]]
    (d / "calibration.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--run", action="append", required=True, help="name=run_dir (from run_all.sh)")
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--min-per-stratum", type=int, default=15)
    s.add_argument("--seed", type=int, default=1337)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--force", action="store_true")
    s.add_argument("--embed-subdir", default="icalfa",
                   help="run sub-folder with scores_embed.jsonl (e.g. icalfa_proxy)")
    s.add_argument("--tfidf-subdir", default="icalfa")
    lab = sub.add_parser("label")
    lab.add_argument("--dir", required=True)
    lab.add_argument("--annotator", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--dir", required=True)
    a.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args(argv)
    return {"sample": cmd_sample, "label": cmd_label, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
