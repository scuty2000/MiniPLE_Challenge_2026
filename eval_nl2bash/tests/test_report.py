"""Report builder tests on FABRICATED fixture files (plumbing only, not results)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval_nl2bash import report as rp  # noqa: E402
from eval_nl2bash import stats  # noqa: E402

N = 300


def fake_test():
    return [{"index": i, "nl": f"task {i}", "bash": "ls -l" if i % 2 else "find . -name x",
             "bash2": "ls -la" if i % 2 else "find . -name x -print", "difficulty": i % 3}
            for i in range(N)]


def write_model(d: Path, correct: set[int], preds: dict[int, str], errors: set[int] = frozenset()):
    test = fake_test()
    (d / "icalfa").mkdir(parents=True)
    (d / "classic").mkdir()
    (d / "retention").mkdir()
    with open(d / "predictions.jsonl", "w") as h:
        for t in test:
            h.write(json.dumps({**t, "prediction": preds.get(t["index"], t["bash"]),
                                "no_stop": False, "multiline": False}) + "\n")
    for mode in ("embed", "tfidf"):
        with open(d / "icalfa" / f"scores_{mode}.jsonl", "w") as h:
            for t in test:
                i = t["index"]
                st = "benchmark_error" if i in errors else "ok"
                h.write(json.dumps({"index": i, "status": st,
                                    "score": None if st != "ok" else int(i in correct)}) + "\n")
        (d / "icalfa" / f"summary_{mode}.json").write_text(json.dumps(
            {"overall": {"n_benchmark_errors": len(errors)}, "run": {}}))
    with open(d / "classic" / "classic_scores.jsonl", "w") as h:
        for t in test:
            p = preds.get(t["index"], t["bash"])
            h.write(json.dumps({"index": t["index"], "difficulty": t["difficulty"],
                                "exact_match": int(p == t["bash"]), "syntax_valid": int(p != "echo ("),
                                "template_match": int(p.split()[:2] == t["bash"].split()[:2]),
                                "string_match": 0}) + "\n")
    (d / "masked_loss_test.json").write_text(json.dumps(
        {"ce": 1.0, "supervised_tokens": 3 * N, "nonpad_input_tokens": 10 * N,
         "per_example_ce_sum_and_count": [[3.0, 3]] * N}))
    # dev: example 0 has CE 10/1, all others 1.0
    (d / "masked_loss_dev.json").write_text(json.dumps(
        {"ce": (10 + 9) / 10, "examples": 10,
         "per_example_ce_sum_and_count": [[10.0, 1]] + [[1.0, 1]] * 9}))
    (d / "nl2bash" / "classic").mkdir(parents=True)
    with open(d / "nl2bash" / "classic" / "classic_scores.jsonl", "w") as h:
        for i in range(4):
            h.write(json.dumps({"index": i, "difficulty": None, "exact_match": int(i == 0),
                                "syntax_valid": 1, "template_match": int(i < 2)}) + "\n")
    (d / "nl2bash" / "masked_loss.json").write_text(json.dumps(
        {"ce": 2.0, "per_example_ce_sum_and_count": [[2.0, 1]] * 4}))


class ReportTests(unittest.TestCase):
    def test_categories(self):
        base = {"bash": "find . -name x", "bash2": "find . -name x -print", "no_stop": False}
        c = lambda p, tm=0, sv=1: rp.categorize({**base, "prediction": p},  # noqa: E731
                                                {"syntax_valid": sv, "template_match": tm})
        self.assertEqual(c("", sv=0), "syntax")
        self.assertEqual(c("echo (", sv=0), "syntax")
        self.assertEqual(c("ls -l"), "irrelevant")
        self.assertEqual(c("find . -name x | wc -l"), "wrong_utility")
        self.assertEqual(c("find . -type f"), "wrong_flag")
        self.assertEqual(c("find / -name y", tm=1), "wrong_argument")
        self.assertEqual(rp.lex_utilities("FOO=1 sudo /usr/bin/find . | xargs -0 rm; echo $(date)"),
                         {"find", "xargs", "echo", "date"})

    def test_mcnemar_exact(self):
        self.assertEqual(stats.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(stats.mcnemar_exact(0, 5), 2 / 32)
        self.assertAlmostEqual(stats.mcnemar_exact(3, 3), 1.0)

    def test_build_end_to_end_on_fixtures(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write_model(d / "base", correct=set(range(0, 100)), preds={5: "ls -l", 7: "echo ("})
            write_model(d / "sft", correct=set(range(50, 200)), preds={}, errors={299})
            with patch("eval_nl2bash.nl2sh_data.load_test", fake_test):
                r, models = rp.build(d / "base", d / "sft", None)
                md = rp.render_markdown(r)
                res = rp.result_json(r, models)
        mc = r["mcnemar"]["icalfa_embed"]
        self.assertEqual(mc["n_paired"], 299)
        self.assertEqual((mc["base_only_correct"], mc["sft_only_correct"], mc["both_correct"]), (50, 100, 50))
        self.assertEqual(r["accuracy"]["icalfa_embed"]["sft"]["all"]["n"], 299)
        self.assertEqual(r["accuracy"]["icalfa_embed"]["base"]["all"]["correct"], 100)
        self.assertEqual(r["diagnostics"]["sft"]["errors_embed"], 1)
        self.assertEqual(r["errors"]["base"]["n_wrong"], 200)
        self.assertIn("not run", md)  # benchmarks were not provided
        self.assertEqual(res["track"], "E")
        self.assertAlmostEqual(r["loss"]["sft"]["all"]["ce"], 1.0)


class AuditColumnsTests(unittest.TestCase):
    def test_untouched_subsets(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write_model(d / "base", correct=set(range(0, 100)), preds={})
            write_model(d / "sft", correct=set(range(0, 100)), preds={})
            audit = d / "audit"
            audit.mkdir()
            with open(audit / "audit_matches.jsonl", "w") as h:
                for held, idx, arms in (("alfa_icalfa", 0, ["train_curated"]),
                                        ("alfa_icalfa", 1, ["train_control_matched"]),
                                        ("test_nl2bash", 0, ["train_curated"]),
                                        ("dev", 0, ["train_control_matched"]),
                                        ("dev", 5, [])):  # pool-only row: ignored
                    h.write(json.dumps({"heldout": held, "heldout_index": idx, "arms": arms}) + "\n")
            with patch("eval_nl2bash.nl2sh_data.load_test", fake_test):
                r, _ = rp.build(d / "base", d / "sft", None, audit, "train_curated")
                md = rp.render_markdown(r)
        self.assertEqual(r["robustness"]["n_excluded_alfa"], 1)
        self.assertEqual(r["robustness"]["alfa"]["icalfa_embed"]["sft"]["n"], 299)
        self.assertEqual(r["robustness"]["alfa"]["icalfa_embed"]["sft"]["correct"], 99)
        self.assertEqual(r["nl2bash"]["sft"]["exact_match"]["correct"], 1)
        self.assertEqual(r["nl2bash"]["sft"]["exact_match_untouched"]["n"], 3)
        self.assertAlmostEqual(r["dev"]["sft"]["untouched_by_any_arm"]["ce"], 1.0)
        self.assertIn("Secondary test: NL2Bash", md)


if __name__ == "__main__":
    unittest.main()
