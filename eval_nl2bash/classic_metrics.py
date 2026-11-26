"""Offline "classic" metrics, no Docker (phase 5).

    python -m eval_nl2bash.classic_metrics --predictions P.jsonl --nl2bash-root ../nl2bash_ext \
        --out-dir runs/<run>/classic

Per example:
  exact_match     prediction == bash or bash2 after whitespace normalization
                  (whitespace runs collapsed to one space, ends stripped)
  syntax_valid    non-empty AND `bash --norc --noprofile -n` accepts it. `-n`
                  reads commands without executing them; the command is fed on
                  stdin with an empty environment. This is the ONLY place a
                  generated command touches the host, and nothing is executed.
  template_match  NL2Bash bashlint: tree_dist.one_match([ast(bash), ast(bash2)],
                  ast(prediction), ignore_arg_value=True), i.e. utilities and
                  flags right, argument values ignored. Unparseable -> 0.
  string_match    same with argument values kept (diagnostic).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_nl2bash.stats import summarize_binary

BASH = "bash"
_WS = re.compile(r"\s+")


def norm_ws(text: str) -> str:
    return _WS.sub(" ", text).strip()


def exact_match(pred: str, golds: list[str]) -> bool:
    p = norm_ws(pred)
    return any(p == norm_ws(g) for g in golds)


def bash_version() -> str:
    out = subprocess.run([BASH, "--version"], capture_output=True, text=True)
    return out.stdout.splitlines()[0] if out.stdout else "unknown"


def syntax_valid(cmd: str, timeout: float = 10.0) -> tuple[bool, str]:
    """(valid, stderr). Uses `bash -n`: parse only, never execute."""
    if not cmd.strip():
        return False, "empty"
    with tempfile.TemporaryDirectory() as cwd:
        try:
            out = subprocess.run([BASH, "--norc", "--noprofile", "-n"], input=cmd, text=True,
                                 capture_output=True, timeout=timeout, cwd=cwd, env={})
        except subprocess.TimeoutExpired:
            return False, "timeout"
    return out.returncode == 0, out.stderr.strip()[-300:]


def score_rows(rows: list[dict], lint) -> list[dict]:
    scored = []
    for r in rows:
        golds = [g for g in (r["bash"], r.get("bash2")) if g]  # NL2Bash test has one gold
        pred = r["prediction"]
        valid, err = syntax_valid(pred)
        item = {"index": r["index"], "difficulty": r.get("difficulty"),
                "exact_match": int(exact_match(pred, golds)), "syntax_valid": int(valid),
                "bash_n_stderr": err}
        if lint is not None:
            gold_asts = [lint.parse(g) for g in golds]
            pred_ast = lint.parse(pred)
            item.update({"template_match": int(lint.template_match(gold_asts, pred_ast)),
                         "string_match": int(lint.string_match(gold_asts, pred_ast)),
                         "pred_parsed": int(pred_ast is not None),
                         "gold_parsed": [int(a is not None) for a in gold_asts],
                         "n_golds": len(golds),
                         "pred_utilities": sorted(lint.utilities(pred_ast)),
                         "gold_utilities": [sorted(lint.utilities(a)) for a in gold_asts]})
        scored.append(item)
    return scored


METRICS = ("exact_match", "syntax_valid", "template_match", "string_match")


def summarize(scored: list[dict]) -> dict:
    def block(rows):
        return {m: summarize_binary([r[m] for r in rows]) for m in METRICS if rows and m in rows[0]}

    out = {"overall": block(scored), "by_difficulty": {}}
    for d in sorted({r["difficulty"] for r in scored if r["difficulty"] is not None}):
        out["by_difficulty"][str(d)] = block([r for r in scored if r["difficulty"] == d])
    if scored and "gold_utilities" in scored[0]:
        # bashlint's grammar knows 124 utilities; on other golds the template
        # degenerates to a near string comparison. Report the covered subset.
        known = [r for r in scored if r["gold_utilities"][0]]
        out["bashlint_known_gold_utility"] = {"n": len(known),
                                              "template_match": summarize_binary(
                                                  [r["template_match"] for r in known])}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--nl2bash-root", type=Path, default=None)
    parser.add_argument("--no-bashlint", action="store_true", help="skip template accuracy")
    args = parser.parse_args()
    rows = [json.loads(l) for l in args.predictions.read_text(encoding="utf-8").splitlines() if l.strip()]
    lint = None
    if not args.no_bashlint:
        from eval_nl2bash.bashlint_adapter import Bashlint

        lint = Bashlint(args.nl2bash_root)
    scored = score_rows(rows, lint)
    summary = summarize(scored)
    summary["meta"] = {"predictions": str(args.predictions), "n": len(scored),
                       "bash_version": bash_version(),
                       "nl2bash_commit": lint.commit if lint else None,
                       "template_accuracy": "tree_dist.one_match(ignore_arg_value=True)"}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "classic_scores.jsonl", "w", encoding="utf-8") as handle:
        for s in scored:
            handle.write(json.dumps(s, ensure_ascii=False) + "\n")
    (args.out_dir / "classic_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"overall": {m: v["accuracy"] for m, v in summary["overall"].items()},
                      **summary["meta"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
