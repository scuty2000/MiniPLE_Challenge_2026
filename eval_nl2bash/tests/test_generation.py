"""CPU tests for prompt construction, batching and post-processing (phase 4)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from eval_nl2bash import common, prompting  # noqa: E402
from eval_nl2bash import generate_predictions as gp  # noqa: E402

try:
    from tokenizers import Tokenizer
    TOK = Tokenizer.from_file(str(common.DEFAULT_TOKENIZER))
except ImportError:  # pragma: no cover
    TOK = None

S = common.SPECIAL_TOKENS


class BatchingTests(unittest.TestCase):
    def test_plan_groups_by_length(self):
        plan = gp.plan_batches([3, 5, 3, 3, 5, 4], 2)
        self.assertEqual(plan, [[0, 2], [3], [5], [1, 4]])

    def test_padding_rows_are_discarded_and_rows_map_back(self):
        prompts = [[1] * n + [i] for i, n in enumerate([3, 5, 3, 3, 5, 4, 3])]
        seen_batches = []

        def fake_generate(batch):
            seen_batches.append(len(batch))
            # output encodes the prompt identity so mapping errors are visible
            return [[p[-1], len(p)] + [0] * 6 for p in batch]

        out = gp.run_batches(prompts, 3, 8, fake_generate)
        self.assertTrue(all(b == 3 for b in seen_batches))
        for i, (p, o) in enumerate(zip(prompts, out)):
            self.assertEqual(o[:2], [i, len(p)])

    def test_bad_generator_shape_raises(self):
        with self.assertRaises(RuntimeError):
            gp.run_batches([[1, 2]], 2, 4, lambda b: [[0] * 3 for _ in b])


@unittest.skipIf(TOK is None, "tokenizers not installed")
class PostprocessTests(unittest.TestCase):
    def enc(self, text):
        return TOK.encode(text, add_special_tokens=False).ids

    def test_sft_stop(self):
        gen = self.enc(" ls -la ") + [S["<|assistant_end|>"]] + self.enc("junk")
        p = gp.postprocess_sft(gen, TOK)
        self.assertEqual(p["prediction"], "ls -la")
        self.assertFalse(p["no_stop"])
        self.assertIn("<|assistant_end|>", p["raw_output"])
        p = gp.postprocess_sft(self.enc("echo a\necho b"), TOK)
        self.assertTrue(p["no_stop"])
        self.assertTrue(p["multiline"])

    def test_base_stop(self):
        p = gp.postprocess_base(self.enc(" ls -la\nRequest: next"), TOK)
        self.assertEqual((p["prediction"], p["stop_reason"], p["multiline"]), ("ls -la", "newline", False))
        p = gp.postprocess_base(self.enc(" pwd") + [S["<|bos|>"]] + self.enc("x\ny"), TOK)
        self.assertEqual((p["prediction"], p["stop_reason"]), ("pwd", "bos"))
        p = gp.postprocess_base(self.enc(" pwd pwd pwd"), TOK)
        self.assertTrue(p["no_stop"])


@unittest.skipIf(TOK is None, "tokenizers not installed")
class BasePromptTests(unittest.TestCase):
    def test_frozen_fewshot_is_clean_and_hashed(self):
        from eval_nl2bash.make_fewshot import flagged_ids

        doc = prompting.load_fewshot()
        self.assertEqual(len(doc["examples"]), prompting.FEWSHOT_K)
        flagged = flagged_ids()
        for e in doc["examples"]:
            self.assertNotIn(e["id"], flagged)  # not near any test or dev item
            self.assertTrue(prompting.eligible_fewshot(e))
        self.assertEqual(len({e["bash"].split()[0] for e in doc["examples"]}), prompting.FEWSHOT_K)
        ids = prompting.base_prompt_ids(TOK, "  show the date ", doc)
        self.assertEqual(ids[0], S["<|bos|>"])
        self.assertNotIn(S["<|assistant_start|>"], ids)
        text = TOK.decode(ids[1:], skip_special_tokens=False)
        self.assertTrue(text.endswith("Request: show the date\nCommand:"))

    def test_tampering_is_detected(self):
        doc = json.loads(prompting.FEWSHOT_PATH.read_text())
        doc["examples"][0]["bash"] += " "
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "f.json"
            p.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                prompting.load_fewshot(p)


class StubTemplate:
    """Returns hand-built ids in the documented layout; tests truncation logic only."""

    def __init__(self, render=None):
        if render is not None:
            self.render_prompt = render

    def encode(self, tok, nl, bash):
        user = [1000 + len(nl.strip())]
        cmd = [2000 + len(bash.strip())]
        ids = [S["<|bos|>"], S["<|user_start|>"], *user, S["<|user_end|>"],
               S["<|assistant_start|>"], *cmd, S["<|assistant_end|>"]]
        mask = [0] * 5 + [1, 1]
        return {"input_ids": ids, "labels": [t if m else -1 for t, m in zip(ids, mask)],
                "loss_mask": mask}


class SftPrefixTests(unittest.TestCase):
    def test_fallback_truncates_after_assistant_start(self):
        ids, method = prompting.sft_prompt_ids(StubTemplate(), None, "abc")
        self.assertEqual(method, "encode_truncated_fallback")
        self.assertEqual(ids[-1], S["<|assistant_start|>"])
        self.assertNotIn(S["<|assistant_end|>"], ids)
        self.assertEqual(len(ids), 5)

    def test_render_prompt_must_agree(self):
        good = StubTemplate(render=lambda nl: StubTemplate().encode(None, nl, "x")["input_ids"][:5])
        ids, method = prompting.sft_prompt_ids(good, None, "abc")
        self.assertEqual(method, "render_prompt")
        bad = StubTemplate(render=lambda nl: [S["<|bos|>"]])
        with self.assertRaises(AssertionError):
            prompting.sft_prompt_ids(bad, None, "abc")


def _real_template():
    try:
        return common.load_template_and_tokenizer()
    except SystemExit:
        return None


REAL = _real_template()


@unittest.skipIf(REAL is None, "data_pipeline.chat (feature/data worktree) not importable")
class RealTemplatePrefixTests(unittest.TestCase):
    def test_prefix_on_whole_test_set(self):
        from eval_nl2bash import nl2sh_data

        tmpl, tok = REAL
        for row in nl2sh_data.load_test():
            ids = prompting.sft_prefix_fallback(tmpl, tok, row["nl"])
            full = list(tmpl.encode(tok, row["nl"].strip(), row["bash"].strip())["input_ids"])
            self.assertEqual(full[: len(ids)], ids)  # byte-identical to the training prefix
            self.assertEqual(len(ids), full.index(common.ASSISTANT_START) + 1)
        # padding spaces around nl must not change the prefix (training text is stripped)
        self.assertEqual(prompting.sft_prefix_fallback(tmpl, tok, "  list files \n"),
                         prompting.sft_prefix_fallback(tmpl, tok, "list files"))

    @unittest.skipIf(REAL is None or not hasattr(REAL[0], "render_prompt"),
                     "ChatTemplate.render_prompt not available yet")
    def test_render_prompt_equals_fallback_on_whole_test_set(self):
        from eval_nl2bash import nl2sh_data

        tmpl, tok = REAL
        for row in nl2sh_data.load_test():
            self.assertEqual(prompting._render_prompt_ids(tmpl, tok, row["nl"]),
                             prompting.sft_prefix_fallback(tmpl, tok, row["nl"]))


if __name__ == "__main__":
    unittest.main()
