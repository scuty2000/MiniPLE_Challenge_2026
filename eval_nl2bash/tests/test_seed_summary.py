"""Seed summary: t quantiles, Welch interval, run reading and the two-level bootstrap."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from eval_nl2bash import seed_summary as ss  # noqa: E402


def write_run(d: Path, scores: list[int], *, backend: str = "ollama-truncate-proxy/1", error: int | None = None):
    (d / "icalfa").mkdir(parents=True)
    for mode in ("embed", "tfidf"):
        rows = [{"index": i, "status": "error" if i == error else "ok", "score": s} for i, s in enumerate(scores)]
        (d / "icalfa" / f"scores_{mode}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        ok = [r["score"] for r in rows if r["status"] == "ok"]
        (d / "icalfa" / f"summary_{mode}.json").write_text(json.dumps({
            "judge_backend": backend, "overall": {"n_benchmark_errors": int(error is not None),
                                                  "excluding_errors": {"accuracy": sum(ok) / len(ok)}}}))
    (d / "masked_loss_dev.json").write_text(json.dumps({"ce": 1.0 - sum(scores) / 100}))


class TDistribution(unittest.TestCase):
    def test_known_quantiles(self):
        for df, q in ((1, 12.706), (4, 2.776), (30, 2.042), (1000, 1.962)):
            self.assertAlmostEqual(ss.t_quantile(0.975, df), q, places=2)

    def test_welch(self):
        w = ss.welch([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        self.assertEqual(w["diff"], 0.0)
        self.assertAlmostEqual(w["p"], 1.0, places=6)
        w = ss.welch([10.0, 11.0, 12.0], [1.0, 2.0, 3.0])
        self.assertGreater(w["ci95"][0], 0)
        self.assertIsNone(ss.welch([1.0], [2.0, 3.0]))


class Runs(unittest.TestCase):
    def test_summary_end_to_end(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            specs = []
            for arm, base in (("curated", [1, 1, 0, 0, 1, 0]), ("control", [1, 0, 0, 0, 1, 0])):
                for k, seed in enumerate((1337, 1338, 1339)):
                    d = t / f"{arm}_{seed}"
                    scores = list(base)
                    scores[k] = 1 - scores[k]  # small seed-to-seed change
                    write_run(d, scores, error=5 if (arm, seed) == ("control", 1339) else None)
                    specs += ["--run", f"{arm}:{seed}={d}"]
            out = t / "s.json"
            ss.main(specs + ["--out", str(out)])
            r = json.loads(out.read_text())
            self.assertEqual(r["seeds"], {"curated": [1337, 1338, 1339], "control": [1337, 1338, 1339]})
            self.assertEqual(r["arms"]["embed"]["curated"]["n"], 3)
            self.assertIsNotNone(r["welch"]["embed"])
            self.assertIsNone(r["welch"]["l2_ce"])
            boot = r["two_level_bootstrap"]["embed"]
            self.assertEqual(boot["common_tasks"], 5)  # task 5 errors in one checkpoint
            self.assertLessEqual(boot["ci95"][0], boot["diff"])
            self.assertLessEqual(boot["diff"], boot["ci95"][1])

    def test_proxy_subdir_preferred_for_embed(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "r"
            write_run(d, [0, 0], backend="ollama-legacy")
            (d / "icalfa_proxy").mkdir()
            (d / "icalfa_proxy" / "scores_embed.jsonl").write_text(
                "".join(json.dumps({"index": i, "status": "ok", "score": 1}) + "\n" for i in range(2)))
            (d / "icalfa_proxy" / "summary_embed.json").write_text(json.dumps({
                "judge_backend": "ollama-truncate-proxy/1",
                "overall": {"n_benchmark_errors": 0, "excluding_errors": {"accuracy": 1.0}}}))
            r = ss.read_run(d)
            self.assertEqual((r["embed"], r["embed_dir"], r["embed_backend"]), (1.0, "icalfa_proxy", "ollama-truncate-proxy/1"))
            self.assertEqual((r["tfidf"], r["tfidf_dir"]), (0.0, "icalfa"))

    def test_legacy_backend_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            write_run(t / "a", [1, 0], backend="ollama-legacy")
            write_run(t / "b", [1, 0])
            with self.assertRaises(SystemExit):
                ss.main(["--run", f"curated:1={t / 'a'}", "--run", f"control:1={t / 'b'}", "--out", str(t / "o.json")])


if __name__ == "__main__":
    unittest.main()
