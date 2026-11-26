"""CPU tests for normalization, leakage detection and the validation split rules."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval_nl2bash import leakage as L  # noqa: E402
from eval_nl2bash import make_splits as M  # noqa: E402


class NormalizationTests(unittest.TestCase):
    def test_nl(self):
        self.assertEqual(L.norm_nl("  List   FILES\tin dir. "), "list files in dir")
        self.assertEqual(L.norm_nl("what?!"), "what")

    def test_cmd_keeps_case_and_escaped_semicolon(self):
        self.assertEqual(L.norm_cmd("  ls   -L ; "), "ls -L")
        self.assertEqual(L.norm_cmd("find . -exec rm {} \\;"), "find . -exec rm {} \\;")
        self.assertNotEqual(L.norm_cmd("ls -L"), L.norm_cmd("ls -l"))

    def test_jaccard(self):
        a, b = L.ngrams("abcd"), L.ngrams("abce")
        self.assertAlmostEqual(L.jaccard(a, b), 1 / 3)
        self.assertEqual(L.jaccard(L.ngrams("id"), L.ngrams("id")), 1.0)

    def test_similar_pairs_matches_bruteforce(self):
        texts = ["ls -l", "ls -la", "uname -a", "uname -r", "find . -type f", "find . -type d"]
        grams = [L.ngrams(t) for t in texts]
        for th in (0.3, 0.5, 0.7, 0.9):
            fast = {(i, j) for i, j, _ in L.similar_pairs(grams, grams, th)}
            slow = {(i, j) for i in range(len(texts)) for j in range(len(texts))
                    if L.jaccard(grams[i], grams[j]) >= th}
            self.assertEqual(fast, slow)


def toy():
    train = [
        {"id": 0, "nl": "List files in the current directory", "bash": "ls"},  # exact nl vs test
        {"id": 1, "nl": "show stuff", "bash": "uname -a"},                      # exact cmd vs test
        {"id": 2, "nl": "print the system hostname now", "bash": "hostname"},   # near nl
        {"id": 3, "nl": "show disk usage of /var/log", "bash": "du -sh /var/log"},
        {"id": 4, "nl": "show disk usage of /var/log", "bash": "du -h /var/log"},  # dup nl with 3
        {"id": 5, "nl": "count lines in a.txt", "bash": "wc -l a.txt"},
        {"id": 6, "nl": "count lines in b.txt", "bash": "wc -l b.txt"},
        {"id": 7, "nl": "make a directory called x", "bash": "mkdir x"},
    ]
    test = [
        {"index": 0, "nl": "list files in the current directory.", "bash": "ls -1",
         "bash2": "ls", "difficulty": 0},
        {"index": 1, "nl": "print the kernel name", "bash": "uname -a", "bash2": "uname -s",
         "difficulty": 0},
        {"index": 2, "nl": "print the system hostname", "bash": "cat /etc/hostname",
         "bash2": "hostnamectl", "difficulty": 0},
    ]
    return train, test


class LeakageTests(unittest.TestCase):
    def test_reasons(self):
        train, test = toy()
        hits = L.find_test_leakage(train, test)
        reasons = {tid: {m["reason"] for m in ms} for tid, ms in hits.items()}
        self.assertIn("exact_nl", reasons[0])
        self.assertIn("exact_cmd", reasons[0])  # "ls" == test 0 bash2
        self.assertIn("exact_cmd", reasons[1])
        self.assertIn("near_nl", reasons[2])
        self.assertNotIn(7, hits)
        # an exact match is not double-counted as near
        self.assertNotIn("near_nl", reasons[0])


class HeldoutWithoutBash2Tests(unittest.TestCase):
    def test_rows_without_bash2(self):
        train = [{"id": "a", "nl": "list all files here", "bash": "ls -la"},
                 {"id": "b", "nl": "something else", "bash": "uname -r"}]
        held = [{"index": 0, "nl": "list all files here.", "bash": "ls -lah"}]  # no bash2
        hits = L.find_test_leakage(train, held)
        self.assertEqual({m["reason"] for m in hits["a"]}, {"exact_nl", "near_cmd"})
        self.assertNotIn("b", hits)


class SplitRuleTests(unittest.TestCase):
    def test_candidates_exclude_leaked_and_shared(self):
        train, test = toy()
        hits = L.find_test_leakage(train, test)
        cands = M.validation_candidates(train, set(hits))
        self.assertNotIn(0, cands)          # leaked
        self.assertNotIn(3, cands)          # shares nl with 4
        self.assertNotIn(4, cands)
        self.assertIn(7, cands)

    def test_sampling_is_deterministic_and_order_free(self):
        c = list(range(100))
        a = M.sample_validation(c, 10, 1337)
        self.assertEqual(a, M.sample_validation(list(reversed(c)), 10, 1337))
        self.assertNotEqual(a, M.sample_validation(c, 10, 1338))
        with self.assertRaises(ValueError):
            M.sample_validation(c, 101)

    def test_build_keeps_test_and_val_evidence_apart(self):
        train, test = toy()
        old = M.VAL_SIZE
        M.VAL_SIZE = 2
        try:
            M.sample_validation.__defaults__ = (2, M.VAL_SEED)
            result = M.build(train, test)
        finally:
            M.VAL_SIZE = old
            M.sample_validation.__defaults__ = (old, M.VAL_SEED)
        for ms in result["test_hits"].values():
            self.assertTrue(all(m["reason"].startswith("test_") for m in ms))
        self.assertFalse(set(result["exclude"]) & set(result["val_ids"]))
        self.assertTrue(set(result["test_hits"]) <= set(result["exclude"]))

    def test_val_near_duplicates_flag_rest_of_train(self):
        train, _ = toy()
        hits = M.val_near_duplicates(train, [5])
        self.assertIn(6, hits)               # "count lines in b.txt" ~ a.txt
        self.assertNotIn(5, hits)            # the val pair itself is never flagged
        self.assertTrue(all(m["val_id"] == 5 for ms in hits.values() for m in ms))


if __name__ == "__main__":
    unittest.main()
