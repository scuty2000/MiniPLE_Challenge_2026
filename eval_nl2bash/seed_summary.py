"""Seed replication of the curated-vs-control comparison (pre-registered in LEDGER entry 85).

    python -m eval_nl2bash.seed_summary \
        --run curated:1337=runs/eval_nl2bash/curated --run curated:1338=runs/eval_nl2bash/curated_s1338 ... \
        --run control:1337=runs/eval_nl2bash/control ... --out docs/sft/eval/seed_summary.json

Each directory is a `run_all.sh` output and may also hold `ifeval/summary.json`. `embed` is
read from `icalfa_proxy/` when present (the seed-1337 re-score), else from `icalfa/`; every run
must report `judge_backend = ollama-truncate-proxy/1`. Missing files are reported as null.

Primary outcome: ALFA `embed` accuracy, benchmark errors excluded, one value per checkpoint.
Primary estimate: mean(curated) - mean(control) over seeds, with a Welch 95% t-interval
(the seed is the unit). Secondary: a two-level bootstrap that resamples tasks and seeds
(seed 1337, 2,000 resamples) on the tasks scored `ok` by every checkpoint, which also covers
task sampling. Other metrics get the Welch interval only.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

ARMS = ("curated", "control")
BENCHMARKS = (("hellaswag", "acc_norm"), ("piqa", "acc"), ("arc_easy", "acc"), ("arc_challenge", "acc_norm"))


# ------------------------------------------------------------------ Student t without scipy

def t_cdf(x: float, df: float) -> float:
    """CDF of Student's t via the regularized incomplete beta function (continued fraction)."""
    if x == 0:
        return 0.5
    z = df / (df + x * x)
    ib = _betainc(df / 2, 0.5, z)
    return 1 - 0.5 * ib if x > 0 else 0.5 * ib


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x > (a + 1) / (a + b + 2):
        return 1 - _betainc(b, a, 1 - x)
    # Lentz continued fraction
    tiny, f, c, d = 1e-300, 1.0, 1.0, 0.0
    for m in range(0, 400):
        for k in (0, 1):
            if m == 0 and k == 0:
                num = 1.0
            elif k == 0:
                num = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
            else:
                num = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
            d = 1 + num * d
            d = tiny if abs(d) < tiny else d
            c = 1 + num / c
            c = tiny if abs(c) < tiny else c
            d = 1 / d
            f *= c * d
        if abs(c * d - 1) < 1e-14:
            break
    return math.exp(lbeta) * (f - 1) / a


def t_quantile(p: float, df: float) -> float:
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def welch(a: list[float], b: list[float]) -> dict | None:
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = statistics.variance(a) / len(a), statistics.variance(b) / len(b)
    diff = statistics.fmean(a) - statistics.fmean(b)
    se = math.sqrt(va + vb)
    if se == 0:
        return {"diff": diff, "ci95": [diff, diff], "df": None, "p": 1.0 if diff == 0 else 0.0}
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    q = t_quantile(0.975, df)
    t = diff / se
    return {"diff": diff, "ci95": [diff - q * se, diff + q * se], "df": df, "p": 2 * (1 - t_cdf(abs(t), df))}


# ------------------------------------------------------------------ reading one run directory

def _json(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def read_run(d: Path) -> dict:
    out: dict = {"dir": d.name}
    for mode in ("embed", "tfidf"):
        # The seed-1337 runs keep their proxy re-score of `embed` in icalfa_proxy/ (their icalfa/
        # embed used the legacy endpoint); new runs score embed through the proxy in icalfa/.
        sub = "icalfa_proxy" if mode == "embed" and (d / "icalfa_proxy" / "summary_embed.json").exists() else "icalfa"
        out[f"{mode}_dir"] = sub
        rows = {int(r["index"]): r for r in _jsonl(d / sub / f"scores_{mode}.jsonl")}
        s = _json(d / sub / f"summary_{mode}.json")
        out[f"{mode}_rows"] = {i: int(r["score"]) for i, r in rows.items() if r["status"] == "ok"}
        out[mode] = None if s is None else s["overall"]["excluding_errors"]["accuracy"]
        out[f"{mode}_errors"] = None if s is None else s["overall"]["n_benchmark_errors"]
        out[f"{mode}_backend"] = None if s is None else s.get("judge_backend")
    classic = _jsonl(d / "classic" / "classic_scores.jsonl")
    for m in ("exact_match", "template_match", "syntax_valid"):
        vals = [r[m] for r in classic if m in r]
        out[m] = statistics.fmean(vals) if vals else None
    for key, f in (("alfa_ce", "masked_loss_test.json"), ("dev_ce", "masked_loss_dev.json")):
        j = _json(d / f)
        out[key] = None if j is None else j["ce"]
    bench = (_json(d / "retention" / "benchmarks.json") or {}).get("results") or {}
    for task, metric in BENCHMARKS:
        out[f"{task}_{metric}"] = (bench.get(task) or {}).get(f"{metric},none")
    l2 = _json(d / "retention" / "l2_ce.json")
    out["l2_ce"] = None if l2 is None else l2["loss"]
    ife = _json(d / "ifeval" / "summary.json")
    for k in ("prompt_level_strict", "inst_level_strict", "prompt_level_loose", "inst_level_loose"):
        out[f"ifeval_{k}"] = None if ife is None else ife[k]["accuracy"]
    return out


SCALARS = ("embed", "tfidf", "exact_match", "template_match", "syntax_valid", "alfa_ce", "dev_ce",
           "hellaswag_acc_norm", "piqa_acc", "arc_easy_acc", "arc_challenge_acc_norm", "l2_ce",
           "ifeval_prompt_level_strict", "ifeval_inst_level_strict",
           "ifeval_prompt_level_loose", "ifeval_inst_level_loose")


def two_level_bootstrap(runs: dict[str, dict[int, dict]], mode: str, *, samples: int = 2000,
                        seed: int = 1337) -> dict:
    """Resample tasks, then seeds within each arm; tasks = ok for every checkpoint."""
    tasks = None
    for arm in ARMS:
        for r in runs[arm].values():
            ok = set(r[f"{mode}_rows"])
            tasks = ok if tasks is None else tasks & ok
    tasks = sorted(tasks or [])
    mats = {arm: [[r[f"{mode}_rows"][t] for t in tasks] for r in runs[arm].values()] for arm in ARMS}

    def est(seed_idx: dict[str, list[int]], task_idx: list[int]) -> float:
        acc = {}
        for arm in ARMS:
            rows = [mats[arm][s] for s in seed_idx[arm]]
            acc[arm] = sum(row[t] for row in rows for t in task_idx) / (len(rows) * len(task_idx))
        return acc["curated"] - acc["control"]

    n = len(tasks)
    point = est({a: list(range(len(mats[a]))) for a in ARMS}, list(range(n)))
    rng = random.Random(seed)
    dist = []
    for _ in range(samples):
        t_idx = [rng.randrange(n) for _ in range(n)]
        s_idx = {a: [rng.randrange(len(mats[a])) for _ in mats[a]] for a in ARMS}
        dist.append(est(s_idx, t_idx))
    dist.sort()
    return {"common_tasks": n, "diff": point,
            "ci95": [dist[int(0.025 * samples)], dist[min(samples - 1, int(0.975 * samples))]]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, help="arm:seed=dir")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    runs: dict[str, dict[int, dict]] = {arm: {} for arm in ARMS}
    for spec in a.run:
        label, d = spec.split("=", 1)
        arm, seed = label.split(":")
        if arm not in ARMS:
            raise SystemExit(f"unknown arm {arm!r}")
        runs[arm][int(seed)] = read_run(Path(d))
    backends = {r["embed_backend"] for arm in ARMS for r in runs[arm].values()}
    if backends != {"ollama-truncate-proxy/1"}:
        raise SystemExit(f"embed must be scored through the truncating proxy for every run; got {backends}")
    report: dict = {"seeds": {arm: sorted(runs[arm]) for arm in ARMS}, "per_run": {}, "arms": {}, "welch": {}}
    for arm in ARMS:
        report["per_run"][arm] = {s: {k: r[k] for k in SCALARS + ("embed_errors", "tfidf_errors", "embed_dir", "dir")}
                                  for s, r in sorted(runs[arm].items())}
    for k in SCALARS:
        vals = {arm: [r[k] for r in runs[arm].values() if r[k] is not None] for arm in ARMS}
        report["arms"][k] = {arm: None if not v else {"n": len(v), "mean": statistics.fmean(v),
                                                      "sd": statistics.stdev(v) if len(v) > 1 else None,
                                                      "min": min(v), "max": max(v)} for arm, v in vals.items()}
        report["welch"][k] = welch(vals["curated"], vals["control"])
    report["two_level_bootstrap"] = {m: two_level_bootstrap(runs, m) for m in ("embed", "tfidf")}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"embed": {"arms": report["arms"]["embed"], "welch": report["welch"]["embed"],
                                "two_level": report["two_level_bootstrap"]["embed"]}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
