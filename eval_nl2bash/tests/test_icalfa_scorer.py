"""CPU-only tests for the icalfa wrapper: no Docker, Ollama or icalfa needed.

A fake `icalfa` package is put on PYTHONPATH for the subprocess tests, so the
real worker protocol (stdin JSON -> marker line, stdout capture, watchdog) is
exercised end to end.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval_nl2bash import icalfa_scorer as sc  # noqa: E402
from eval_nl2bash.icalfa_worker import RESULT_MARKER  # noqa: E402
from eval_nl2bash.validate_benchmark import build_sets  # noqa: E402

FAKE_ICALFA = textwrap.dedent('''
    import json, time
    def submit_command(index, command, eval_mode="openai", eval_param="gpt-4-0613"):
        if command == "SLEEP":
            time.sleep(60)
        if command == "BOOM":
            print("Benchmark Error: boom")
            print("Attempting to reset container.")
            print("Error results in score of zero.")
            return 0
        if command == "CRASH":
            raise SystemExit(3)
        print(f"mode={eval_mode} param={eval_param}")
        print("CMD=" + json.dumps(command))
        return 1 if command == "ok" else 0
''')


class FakeDocker:
    def __init__(self, image_id="sha256:a"):
        self.recreated = 0
        self.built = 0
        self.image_id = image_id

    def recreate_containers(self):
        self.recreated += 1
        return []

    def build_images(self):
        self.built += 1

    def image_ids(self):
        return {img: self.image_id for img in sc.IMAGES}


def outcome(stdout="", stderr="", rc=0, timed_out=False):
    return sc.WorkerOutcome(stdout, stderr, rc, timed_out, 0.01)


class ClassifyTests(unittest.TestCase):
    def test_correct_and_wrong(self):
        r = sc.classify(outcome(RESULT_MARKER + '{"score": 1}\n'))
        self.assertEqual((r["status"], r["score"]), ("ok", 1))
        r = sc.classify(outcome(RESULT_MARKER + '{"score": 0}\n'))
        self.assertEqual((r["status"], r["score"]), ("ok", 0))

    def test_icalfa_error_is_not_a_wrong_answer(self):
        r = sc.classify(outcome("Benchmark Error: x\nAttempting to reset container.\n"
                                + RESULT_MARKER + '{"score": 0}\n'))
        self.assertEqual(r["status"], "benchmark_error")
        self.assertEqual(r["error_kind"], "icalfa_exception")
        self.assertIsNone(r["score"])
        self.assertEqual(r["icalfa_score"], 0)
        self.assertTrue(r["container_reset_by_icalfa"])

    def test_timeout_crash_and_missing_result(self):
        self.assertEqual(sc.classify(outcome(timed_out=True, rc=None))["error_kind"],
                         "watchdog_timeout")
        self.assertEqual(sc.classify(outcome(rc=1))["error_kind"], "worker_crash")
        self.assertEqual(sc.classify(outcome(rc=0))["error_kind"], "no_result")


class IndexTests(unittest.TestCase):
    def test_image_boundaries(self):
        self.assertEqual([sc.image_index(i) for i in (0, 152, 153, 201, 202, 258, 259, 281, 282, 299)],
                         [0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
        with self.assertRaises(ValueError):
            sc.image_index(300)

    def test_read_predictions_validation(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "p.jsonl"
            p.write_text('{"index": 0, "prediction": "ls"}\n{"index": 0, "prediction": "ls"}\n')
            with self.assertRaises(ValueError):
                sc.read_predictions(p, allow_partial=True)
            p.write_text('{"index": 0, "prediction": "ls"}\n')
            with self.assertRaises(ValueError):
                sc.read_predictions(p, allow_partial=False)
            self.assertEqual(len(sc.read_predictions(p, allow_partial=True)), 1)


class ScoreLoopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.cfg = sc.ScoreConfig("tfidf", None, task_timeout=5, max_attempts=2)
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def runner(self, script):
        """script: dict index -> list of outcomes returned on successive calls."""
        def run(task, timeout, cwd):
            self.calls.append(task["index"])
            return script[task["index"]].pop(0)
        return run

    def preds(self, n=3, text="ls"):
        return [{"index": i, "prediction": text, "difficulty": i % 3} for i in range(n)]

    def test_errors_retried_and_kept_separate(self):
        ok1 = outcome(RESULT_MARKER + '{"score": 1}')
        ok0 = outcome(RESULT_MARKER + '{"score": 0}')
        err = outcome("Benchmark Error: x\n" + RESULT_MARKER + '{"score": 0}')
        docker = FakeDocker()
        script = {0: [ok1], 1: [err, ok0], 2: [err, err]}
        s = sc.score_predictions(self.preds(), self.cfg, self.out, docker=docker,
                                 runner=self.runner(script), log=lambda _: None)
        self.assertEqual(self.calls, [0, 1, 1, 2, 2])
        self.assertEqual(s["overall"]["n_benchmark_errors"], 1)
        self.assertEqual(s["overall"]["excluding_errors"]["n"], 2)
        self.assertEqual(s["overall"]["excluding_errors"]["correct"], 1)
        self.assertEqual(s["overall"]["errors_as_wrong"]["n"], 3)
        # start + one recreate per failed attempt
        self.assertEqual(docker.recreated, 1 + 3)
        errors = (self.out / "errors_tfidf.jsonl").read_text().splitlines()
        self.assertEqual(len(errors), 3)

    def test_resume_reuses_ok_and_retries_errors(self):
        ok1 = outcome(RESULT_MARKER + '{"score": 1}')
        err = outcome("Benchmark Error: x\n" + RESULT_MARKER + '{"score": 0}')
        sc.score_predictions(self.preds(2), self.cfg, self.out, docker=FakeDocker(),
                             runner=self.runner({0: [ok1], 1: [err, err]}), log=lambda _: None)
        self.calls.clear()
        s = sc.score_predictions(self.preds(2), self.cfg, self.out, docker=FakeDocker(),
                                 runner=self.runner({1: [ok1]}), log=lambda _: None)
        self.assertEqual(self.calls, [1])
        self.assertEqual(s["overall"]["n_benchmark_errors"], 0)
        rows = [json.loads(l) for l in (self.out / "scores_tfidf.jsonl").read_text().splitlines()]
        self.assertEqual(rows[1]["attempts"], 3)

    def test_cache_invalidated_by_prediction_or_image(self):
        ok1 = lambda: outcome(RESULT_MARKER + '{"score": 1}')  # noqa: E731
        sc.score_predictions(self.preds(1), self.cfg, self.out, docker=FakeDocker(),
                             runner=self.runner({0: [ok1()]}), log=lambda _: None)
        sc.score_predictions(self.preds(1, "ls -l"), self.cfg, self.out, docker=FakeDocker(),
                             runner=self.runner({0: [ok1()]}), log=lambda _: None)
        sc.score_predictions(self.preds(1, "ls -l"), self.cfg, self.out,
                             docker=FakeDocker("sha256:b"),
                             runner=self.runner({0: [ok1()]}), log=lambda _: None)
        sc.score_predictions(self.preds(1, "ls -l"), self.cfg, self.out,
                             docker=FakeDocker("sha256:b"),
                             runner=self.runner({0: []}), log=lambda _: None)
        self.assertEqual(self.calls, [0, 0, 0])


class SummaryTests(unittest.TestCase):
    def test_sensitivity_block_drops_revised_rows(self):
        rows = [{"index": i, "difficulty": 0, "status": "ok", "score": 1 if i in (38, 100) else 0}
                for i in range(300)]
        s = sc.summarize(rows, sc.ScoreConfig("tfidf", None))
        self.assertEqual(s["overall"]["excluding_errors"]["correct"], 2)
        self.assertEqual(s["excluding_revised_rows"]["n_tasks"], 295)
        self.assertEqual(s["excluding_revised_rows"]["excluding_errors"]["correct"], 0)


class WorkerSubprocessTests(unittest.TestCase):
    """Run the real worker module against a fake icalfa package."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        pkg = Path(self.tmp.name) / "fake" / "icalfa"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text(FAKE_ICALFA)
        self.old = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = str(pkg.parent)
        self.cwd = Path(self.tmp.name)

    def tearDown(self):
        if self.old is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = self.old
        self.tmp.cleanup()

    def run_cmd(self, command, mode="embed", param=0.75, timeout=20):
        task = {"index": 0, "command": command, "eval_mode": mode, "eval_param": param}
        return sc.classify(sc.run_worker(task, timeout, self.cwd))

    def test_protocol(self):
        r = self.run_cmd("ok")
        self.assertEqual((r["status"], r["score"]), ("ok", 1))
        self.assertIn("mode=embed param=0.75", r["icalfa_stdout_tail"])
        self.assertEqual(self.run_cmd("ls")["score"], 0)

    def test_tfidf_keeps_icalfa_default_param(self):
        r = self.run_cmd("ok", mode="tfidf", param=None)
        self.assertIn("param=gpt-4-0613", r["icalfa_stdout_tail"])

    def test_benchmark_error_and_crash(self):
        self.assertEqual(self.run_cmd("BOOM")["error_kind"], "icalfa_exception")
        self.assertEqual(self.run_cmd("CRASH")["error_kind"], "worker_crash")

    def test_watchdog(self):
        r = self.run_cmd("SLEEP", timeout=2)
        self.assertEqual(r["error_kind"], "watchdog_timeout")
        self.assertLess(r["seconds"], 15)

    def test_command_with_quotes_and_newlines_passes_unchanged(self):
        # The wrapper must hand icalfa the exact string; icalfa's own quoting
        # (bash -c "<cmd>") is part of the benchmark and is not altered.
        cmd = 'echo "a b" | awk \'{print $2}\'\nls'
        task = {"index": 0, "command": cmd, "eval_mode": "tfidf", "eval_param": None}
        out = sc.run_worker(task, 20, self.cwd)
        self.assertEqual(sc.classify(out)["score"], 0)
        self.assertIn("CMD=" + json.dumps(cmd), out.stdout)


class ValidationSetTests(unittest.TestCase):
    def test_rotation(self):
        rows = [{"index": i, "nl": f"n{i}", "bash": f"b{i}", "bash2": f"c{i}", "difficulty": 0}
                for i in range(300)]
        sets = build_sets(rows)
        self.assertEqual(sets["gold"][5]["prediction"], "b5")
        self.assertEqual(sets["alt"][5]["prediction"], "c5")
        self.assertEqual(sets["rotated"][295]["prediction"], "b5")
        self.assertEqual(sets["rotated"][0]["source_index"], 10)


if __name__ == "__main__":
    unittest.main()
