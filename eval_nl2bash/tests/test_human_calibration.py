"""Human-calibration tool on SYNTHETIC predictions and scores (plumbing only, not results)."""
from __future__ import annotations

import csv
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval_nl2bash import human_calibration as hc  # noqa: E402


def write_run(d: Path, model_seed: int, errors=()):
    rng = random.Random(model_seed)
    (d / "icalfa").mkdir(parents=True)
    preds, emb, tfi = [], [], []
    for i in range(300):
        pred = "ls -l" if i % 7 == 0 else f"cmd{i}_{rng.randrange(3)}"
        e, t = int(rng.random() < 0.3), int(rng.random() < 0.2)
        preds.append({"index": i, "nl": f"task {i}", "bash": f"gold{i}", "bash2": f"alt{i}",
                      "difficulty": i % 3, "prediction": pred})
        st = "benchmark_error" if i in errors else "ok"
        emb.append({"index": i, "status": st, "score": None if st != "ok" else e})
        tfi.append({"index": i, "status": "ok", "score": t})
    for name, rows in (("predictions.jsonl", preds), ("icalfa/scores_embed.jsonl", emb),
                       ("icalfa/scores_tfidf.jsonl", tfi)):
        (d / name).write_text("".join(json.dumps(r) + "\n" for r in rows))


class SubdirTests(unittest.TestCase):
    def test_embed_scores_from_other_subdir(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write_run(d / "a", 1, errors=(5,))
            (d / "a" / "icalfa_proxy").mkdir()
            rows = [json.loads(l) for l in (d / "a" / "icalfa" / "scores_embed.jsonl").read_text().splitlines()]
            for r in rows:  # proxy run: no errors, every embed score 1
                r.update(status="ok", score=1)
            (d / "a" / "icalfa_proxy" / "scores_embed.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            got, info = hc.load_runs({"a": d / "a"}, {"embed": "icalfa_proxy"})
            self.assertEqual(len(got), 300)
            self.assertTrue(all(r["embed"] == 1 for r in got))
            self.assertEqual(info["score_subdirs"], {"embed": "icalfa_proxy", "tfidf": "icalfa"})
            self.assertIn("icalfa_proxy/scores_embed.jsonl", info["files"]["a"])


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_run(self.root / "a", 1, errors=(5, 6))
        write_run(self.root / "b", 2)
        self.out = self.root / "cal"

    def tearDown(self):
        self.tmp.cleanup()

    def sample(self, n=60, minh=8):
        return hc.main(["sample", "--run", f"a={self.root/'a'}", "--run", f"b={self.root/'b'}",
                        "--n", str(n), "--min-per-stratum", str(minh), "--out-dir", str(self.out)])

    def key(self):
        return [json.loads(l) for l in (self.out / "key.jsonl").read_text().splitlines()]

    def write_labels(self, name, fn):
        with open(self.out / f"labels_{name}.csv", "w", newline="") as h:
            w = csv.writer(h)
            w.writerow(["item_id", "label", "note", "timestamp"])
            for u in self.key():
                w.writerow([u["item_id"], fn(u), "", "t"])

    def test_allocation_floor_cap_and_sum(self):
        alloc = hc.allocate({"a": 500, "b": 10, "c": 3, "d": 200}, 60, 8)
        self.assertEqual(sum(alloc.values()), 60)
        self.assertEqual(alloc["c"], 3)          # capped at stratum size
        self.assertGreaterEqual(alloc["b"], 8)   # floor
        self.assertEqual(hc.allocate({"a": 5, "b": 4}, 100, 15), {"a": 5, "b": 4})

    def test_sample_is_blind_deterministic_and_dedupes(self):
        self.sample()
        design = json.loads((self.out / "design.json").read_text())
        self.assertEqual(design["n_drawn"], 60)
        self.assertEqual(design["excluded_benchmark_errors"], {"a": 2, "b": 0})
        header = (self.out / "to_label.csv").read_text().splitlines()[0]
        self.assertEqual(header, "item_id,request,reference_bash,reference_bash2,prediction")
        first = (self.out / "key.jsonl").read_text()
        with self.assertRaises(SystemExit):  # frozen
            self.sample()
        hc.main(["sample", "--run", f"a={self.root/'a'}", "--run", f"b={self.root/'b'}", "--n", "60",
                 "--min-per-stratum", "8", "--out-dir", str(self.out), "--force"])
        self.assertEqual(first, (self.out / "key.jsonl").read_text())
        pop = [json.loads(l) for l in (self.out / "population.jsonl").read_text().splitlines()]
        shared = [u for u in pop if len(u["models"]) == 2]
        self.assertTrue(shared)  # identical "ls -l" predictions are one unit

    def test_perfect_judge_and_inter_annotator(self):
        self.sample()
        self.write_labels("x", lambda u: u["embed"])
        self.write_labels("y", lambda u: u["embed"])
        hc.main(["analyze", "--dir", str(self.out), "--bootstrap", "200"])
        rep = json.loads((self.out / "calibration.json").read_text())
        p = rep["judges"]["embed"]["point"]
        self.assertAlmostEqual(p["agreement"], 1.0)
        self.assertAlmostEqual(p["kappa"], 1.0)
        self.assertAlmostEqual(rep["inter_annotator"]["cohen_kappa"], 1.0)
        self.assertTrue(rep["complete"])
        for m, v in rep["models"]["embed"].items():  # HT estimate == judge when labels == judge
            self.assertAlmostEqual(v["human_accuracy_estimate"], v["judge_accuracy"], places=9)

    def test_disagreement_adjudication_and_unsure(self):
        self.sample()
        ids = [u["item_id"] for u in self.key()]
        self.write_labels("x", lambda u: 1)
        self.write_labels("y", lambda u: "?" if u["item_id"] == ids[0] else (0 if u["item_id"] == ids[1] else 1))
        hc.main(["analyze", "--dir", str(self.out), "--bootstrap", "100"])
        rep = json.loads((self.out / "calibration.json").read_text())
        self.assertFalse(rep["complete"])
        self.assertIn("INCOMPLETE", (self.out / "calibration.md").read_text())
        pending = {x["item_id"] for x in rep["inter_annotator"]["pending_adjudication"]}
        self.assertEqual(pending, {ids[0], ids[1]})
        with open(self.out / "adjudication.csv", "w", newline="") as h:
            w = csv.writer(h)
            w.writerow(["item_id", "label", "note", "timestamp"])
            w.writerow([ids[0], "?", "cannot decide", "t"])
            w.writerow([ids[1], "0", "wrong flag", "t"])
        hc.main(["analyze", "--dir", str(self.out), "--bootstrap", "100"])
        rep = json.loads((self.out / "calibration.json").read_text())
        self.assertEqual(rep["inter_annotator"]["pending_adjudication"], [])
        self.assertEqual((rep["n_unsure"], rep["n_labelled_decided"]), (1, 59))

    def test_census_estimate_is_exact(self):
        # n >= population: every unit labelled, weights 1, estimate must equal the truth
        self.sample(n=10_000, minh=1)
        truth = lambda u: int(u["index"] % 2 == 0)  # noqa: E731
        self.write_labels("x", truth)
        hc.main(["analyze", "--dir", str(self.out), "--bootstrap", "50"])
        rep = json.loads((self.out / "calibration.json").read_text())
        pop = [json.loads(l) for l in (self.out / "population.jsonl").read_text().splitlines()]
        for m, v in rep["models"]["embed"].items():
            rows = [u for u in pop if m in u["models"]]
            self.assertAlmostEqual(v["human_accuracy_estimate"], sum(truth(u) for u in rows) / len(rows))

    def test_label_cli_resumes(self):
        self.sample(n=20, minh=2)
        answers = iter(["1", "", "x", "0", "note", "q"])
        out = []
        hc.cmd_label(type("A", (), {"dir": str(self.out), "annotator": "z"}), inp=lambda _: next(answers),
                     out=out.append)
        labs = hc.read_labels(self.out / "labels_z.csv")
        self.assertEqual([v["label"] for v in labs.values()], ["1", "0"])
        self.assertNotIn("embed", "\n".join(out))  # no judge information shown
        answers = iter(["?", "", "q"])
        hc.cmd_label(type("A", (), {"dir": str(self.out), "annotator": "z"}), inp=lambda _: next(answers),
                     out=lambda *_: None)
        self.assertEqual(len(hc.read_labels(self.out / "labels_z.csv")), 3)


if __name__ == "__main__":
    unittest.main()
