"""IFEval evaluator: prompts, stop handling, scoring, aggregation, CLI on a tiny model (CPU)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None
try:
    import lm_eval.tasks.ifeval.utils  # noqa: F401
    HAVE_LM_EVAL = True
except Exception:  # pragma: no cover
    HAVE_LM_EVAL = False

from eval_nl2bash import common, ifeval_eval, prompting  # noqa: E402
from eval_nl2bash.tests.test_chat_infer import _template_available, save_tiny  # noqa: E402

DOCS = [
    {"key": 1, "prompt": "Write two words without commas.", "instruction_id_list": ["punctuation:no_comma"],
     "kwargs": [{}]},
    {"key": 2, "prompt": "Answer in lowercase and without commas.",
     "instruction_id_list": ["change_case:english_lowercase", "punctuation:no_comma"], "kwargs": [{}, {}]},
]


def tok_and_tmpl():
    return common.load_template_and_tokenizer()[::-1]


@unittest.skipUnless(_template_available(), "chat template not available")
class Prompts(unittest.TestCase):
    def test_sft_prompt_is_training_template(self):
        tok, tmpl = tok_and_tmpl()
        ids, method = ifeval_eval.build_prompt("sft", "List the files.", tok, tmpl)
        self.assertEqual((ids, method), prompting.sft_prompt_ids(tmpl, tok, "List the files."))
        self.assertEqual(ids[-1], common.SPECIAL_TOKENS["<|assistant_start|>"])

    def test_base_prompt_is_bos_plus_raw_text(self):
        tok, _ = tok_and_tmpl()
        ids, method = ifeval_eval.build_prompt("base", "List the files.", tok)
        self.assertEqual(ids[0], common.BOS)
        self.assertEqual(tok.decode(ids[1:], skip_special_tokens=False), "List the files.")
        self.assertFalse(set(ids[1:]) & set(common.SPECIAL_TOKENS.values()))
        self.assertEqual(method, "bos+raw_prompt")

    def test_stop_handling(self):
        tok, _ = tok_and_tmpl()
        hello = tok.encode(" hello", add_special_tokens=False).ids
        r = ifeval_eval.extract_response("sft", hello + [common.ASSISTANT_END] + hello, tok)
        self.assertEqual((r["response"], r["no_stop"], r["n_generated_tokens"]), ("hello", False, len(hello)))
        r = ifeval_eval.extract_response("base", hello + [common.BOS] + hello, tok)
        self.assertEqual((r["response"], r["no_stop"]), ("hello", False))
        r = ifeval_eval.extract_response("sft", hello, tok)
        self.assertTrue(r["no_stop"])

    def test_generate_responses_batches_and_context_check(self):
        tok, tmpl = tok_and_tmpl()
        hello = tok.encode(" hi", add_special_tokens=False).ids

        def fake(batch):
            return [(hello + [common.ASSISTANT_END] + [0] * 8)[:8] for _ in batch]

        rows = ifeval_eval.generate_responses(DOCS, "sft", tok, tmpl, fake, batch_size=4, fixed_len=8,
                                              max_new_tokens=8)
        self.assertEqual([r["key"] for r in rows], [1, 2])
        self.assertTrue(all(r["response"] == "hi" and not r["no_stop"] for r in rows))
        with self.assertRaises(SystemExit):
            ifeval_eval.generate_responses(DOCS, "sft", tok, tmpl, fake, batch_size=4, fixed_len=8,
                                           max_new_tokens=ifeval_eval.CONTEXT)


class Aggregation(unittest.TestCase):
    SCORED = [
        {"key": 1, "instruction_id_list": ["punctuation:no_comma"], "prompt_level_strict_acc": True,
         "inst_level_strict_acc": [True], "prompt_level_loose_acc": True, "inst_level_loose_acc": [True]},
        {"key": 2, "instruction_id_list": ["change_case:english_lowercase", "punctuation:no_comma"],
         "prompt_level_strict_acc": False, "inst_level_strict_acc": [False, True],
         "prompt_level_loose_acc": False, "inst_level_loose_acc": [True, False]},
    ]

    def test_prompt_and_instruction_levels_are_separate(self):
        s = ifeval_eval.summarize(self.SCORED)
        self.assertEqual((s["n_prompts"], s["n_instructions"]), (2, 3))
        self.assertEqual(s["prompt_level_strict"]["accuracy"], 0.5)
        self.assertAlmostEqual(s["inst_level_strict"]["accuracy"], 2 / 3)
        self.assertEqual(s["inst_level_strict_by_category"],
                         {"change_case": {"n": 1, "correct": 0}, "punctuation": {"n": 2, "correct": 2}})

    def test_compare_is_paired(self):
        worse = [dict(r, prompt_level_strict_acc=False, inst_level_strict_acc=[False] * len(r["instruction_id_list"]))
                 for r in self.SCORED]
        c = ifeval_eval.compare(self.SCORED, worse)
        self.assertEqual((c["prompt_level_strict"]["a_only"], c["prompt_level_strict"]["b_only"]), (1, 0))
        self.assertAlmostEqual(c["inst_level_strict_diff"]["estimate"], 2 / 3)
        with self.assertRaises(SystemExit):
            ifeval_eval.compare(self.SCORED, self.SCORED[:1])


@unittest.skipUnless(HAVE_LM_EVAL, "lm_eval not installed")
class HarnessScoring(unittest.TestCase):
    def test_harness_rules(self):
        rows = ifeval_eval.score_rows(DOCS, {1: "two words", 2: "Hello, World"})
        self.assertTrue(rows[0]["prompt_level_strict_acc"])
        self.assertEqual(rows[1]["inst_level_strict_acc"], [False, False])
        empty = ifeval_eval.score_rows(DOCS, {1: "", 2: ""})
        self.assertFalse(any(r["prompt_level_loose_acc"] for r in empty))

    def test_scoring_is_deterministic(self):
        # langdetect-based instructions vary between calls unless seeded (LEDGER entry 98).
        docs = [{"key": k, "instruction_id_list": ["change_case:english_lowercase", "language:response_language"],
                 "kwargs": [{}, {"language": "en"}], "prompt": "p"} for k in range(30)]
        # Short shell commands whose detected language changes between unseeded calls.
        texts = ['curl -s https://example.com/ -I "$(shuf -i 1-1000 -n 1)"',
                 "trip -l 300 -o path/to/file.json",
                 'read -n 2 -t "$(date +%s) + "$(shuf -i 1-10000 -n 1)"'] * 10
        resp = {d["key"]: t for d, t in zip(docs, texts)}
        runs = [ifeval_eval.score_rows(docs, resp) for _ in range(5)]
        self.assertTrue(all(r == runs[0] for r in runs))


@unittest.skipUnless(torch is not None and _template_available(), "torch or template not available")
class CliTinyModel(unittest.TestCase):
    def test_generate_then_score_on_cpu(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            save_tiny(d / "sft.pt", sft=True)
            save_tiny(d / "base.pt", sft=False)
            with mock.patch.object(ifeval_eval, "load_docs", lambda limit=None: DOCS[:limit]):
                for kind in ("sft", "base"):
                    out = d / kind / "responses.jsonl"
                    ifeval_eval.main(["generate", "--checkpoint", str(d / f"{kind}.pt"), "--model-kind", kind,
                                      "--out", str(out), "--device", "cpu", "--limit", "2", "--batch-size", "1",
                                      "--max-new-tokens", "4"])
                    rows = [json.loads(l) for l in out.read_text().splitlines()]
                    meta = json.loads(out.with_suffix(".meta.json").read_text())
                    self.assertEqual([r["key"] for r in rows], [1, 2])
                    self.assertEqual(meta["n"], 2)
                    self.assertTrue(all(r["n_generated_tokens"] <= 4 for r in rows))
                with self.assertRaises(SystemExit):  # kind must match the checkpoint
                    ifeval_eval.main(["generate", "--checkpoint", str(d / "base.pt"), "--model-kind", "sft",
                                      "--out", str(d / "x.jsonl"), "--device", "cpu", "--limit", "1"])
                with self.assertRaises(SystemExit):  # full runs need CUDA
                    ifeval_eval.main(["generate", "--checkpoint", str(d / "sft.pt"), "--model-kind", "sft",
                                      "--out", str(d / "x.jsonl"), "--device", "cpu"])
                if HAVE_LM_EVAL:
                    ifeval_eval.main(["score", "--responses", str(d / "sft" / "responses.jsonl"),
                                      "--out", str(d / "sft" / "summary.json"), "--limit", "2"])
                    s = json.loads((d / "sft" / "summary.json").read_text())
                    self.assertEqual((s["n_prompts"], s["n_instructions"]), (2, 3))


if __name__ == "__main__":
    unittest.main()
