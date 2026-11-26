"""CPU tests for exact match, `bash -n` and the bashlint bridge (phase 5)."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval_nl2bash import classic_metrics as cm  # noqa: E402


class ExactMatchTests(unittest.TestCase):
    def test_whitespace_only_normalization(self):
        self.assertTrue(cm.exact_match("  ls   -l ", ["ls -l", "ls"]))
        self.assertTrue(cm.exact_match("ls", ["ls -l", "ls"]))
        self.assertFalse(cm.exact_match("ls -L", ["ls -l"]))
        self.assertFalse(cm.exact_match("ls -l;", ["ls -l"]))


class SyntaxTests(unittest.TestCase):
    def test_valid_and_invalid(self):
        self.assertTrue(cm.syntax_valid("ls -l | wc -l")[0])
        self.assertTrue(cm.syntax_valid("for f in *; do echo \"$f\"; done")[0])
        self.assertFalse(cm.syntax_valid("echo (")[0])
        self.assertFalse(cm.syntax_valid("if true; then echo x")[0])
        self.assertEqual(cm.syntax_valid("   "), (False, "empty"))

    def test_bash_n_never_executes(self):
        with tempfile.TemporaryDirectory() as d:
            sentinel = Path(d) / "SENTINEL"
            ok, _ = cm.syntax_valid(f"touch {sentinel}; echo hi > {sentinel}")
            self.assertTrue(ok)
            self.assertFalse(sentinel.exists())


@unittest.skipUnless(os.environ.get("NL2BASH_ROOT"), "set NL2BASH_ROOT to an NL2Bash checkout")
class BashlintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from eval_nl2bash.bashlint_adapter import Bashlint

        cls.lint = Bashlint()

    def test_template_ignores_argument_values_only(self):
        gold = [self.lint.parse("find . -type f -name '*.txt'"), self.lint.parse("ls -l")]
        self.assertTrue(self.lint.template_match(gold, self.lint.parse("find /tmp -type f -name '*.log'")))
        self.assertFalse(self.lint.string_match(gold, self.lint.parse("find /tmp -type f -name '*.log'")))
        self.assertFalse(self.lint.template_match(gold, self.lint.parse("find . -name '*.txt'")))
        self.assertTrue(self.lint.template_match(gold, self.lint.parse("ls -l")))
        self.assertFalse(self.lint.template_match(gold, self.lint.parse("")))

    def test_score_rows(self):
        rows = [{"index": 0, "difficulty": 0, "bash": "ls -l", "bash2": "ls -l .",
                 "prediction": "ls  -l"}]
        s = cm.score_rows(rows, self.lint)[0]
        self.assertEqual((s["exact_match"], s["syntax_valid"], s["template_match"]), (1, 1, 1))


if __name__ == "__main__":
    unittest.main()
