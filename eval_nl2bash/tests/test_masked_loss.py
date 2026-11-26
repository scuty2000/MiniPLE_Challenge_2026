"""Mask / shift / loss tests (phase 3), CPU only.

* `RealTemplateTests` use data_pipeline.chat.ChatTemplate from the feature/data
  worktree and the frozen tokenizer; they are SKIPPED (not passed) when that
  code is not importable.
* The other tests use hand-built token-id sequences in the documented layout
  <bos><user_start> ... <user_end><assistant_start> CMD <assistant_end>,
  so the loss arithmetic is checked independently of the template.
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None

from eval_nl2bash import common  # noqa: E402

S = common.SPECIAL_TOKENS


def hand_encoding(user: list[int], cmd: list[int]) -> dict:
    ids = [S["<|bos|>"], S["<|user_start|>"], *user, S["<|user_end|>"],
           S["<|assistant_start|>"], *cmd, S["<|assistant_end|>"]]
    k = ids.index(S["<|assistant_start|>"])
    mask = [0] * (k + 1) + [1] * (len(ids) - k - 1)
    labels = [t if m else -1 for t, m in zip(ids, mask)]
    return {"input_ids": ids, "labels": labels, "loss_mask": mask}


def tiny_model():
    from model import MiniPLE, MiniPLEConfig

    torch.manual_seed(0)
    cfg = MiniPLEConfig(vocab_size=32768, max_seq_len=64, n_layers=1, d_model=16, d_ff=32,
                        n_heads=2, n_kv_heads=1, head_dim=8, local_window=8,
                        attention_pattern="G", ple_dim=4, attn_backend="sdpa",
                        loss_backend="chunked")
    model = MiniPLE(cfg)
    # Non-trivial weights so the CE differs across positions.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return model.eval()


@unittest.skipIf(torch is None, "torch not installed")
class ShiftAndMaskTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(ROOT))
        from eval_nl2bash import masked_loss
        self.ml = masked_loss
        self.enc = hand_encoding([100, 101, 102], [200, 201])

    def test_contract_accepts_documented_layout(self):
        common.check_encoding(self.enc)

    def test_contract_rejects_broken_encodings(self):
        bad = dict(self.enc, labels=list(self.enc["input_ids"]))  # prompt supervised
        with self.assertRaises(AssertionError):
            common.check_encoding(bad)
        bad = {k: v[:-1] for k, v in self.enc.items()}           # no <|assistant_end|>
        with self.assertRaises(AssertionError):
            common.check_encoding(bad)

    def test_shift(self):
        x, y = self.ml.shift(self.enc)
        self.assertEqual(len(x), len(y))
        sup = [i for i, t in enumerate(y) if t != -1]
        # first supervised target = first command token, predicted at <|assistant_start|>
        self.assertEqual(y[sup[0]], 200)
        self.assertEqual(x[sup[0]], S["<|assistant_start|>"])
        # last supervised target = <|assistant_end|>, predicted from the last command token
        self.assertEqual(y[sup[-1]], S["<|assistant_end|>"])
        self.assertEqual(x[sup[-1]], 201)
        # <|assistant_start|> itself is never a target; no prompt token is a target
        self.assertNotIn(S["<|assistant_start|>"], [y[i] for i in sup])
        prompt = set(self.enc["input_ids"][: self.enc["input_ids"].index(S["<|assistant_start|>"]) + 1])
        self.assertFalse(prompt & {y[i] for i in sup})
        self.assertEqual(len(sup), 3)  # 2 command tokens + <|assistant_end|>

    def test_loss_matches_manual_cross_entropy_and_is_token_weighted(self):
        model = tiny_model()
        encs = [hand_encoding([100, 101, 102], [200, 201]),
                hand_encoding([103], [202, 203, 204, 205, 206]),
                hand_encoding([104, 105], [207])]
        x, y, _ = self.ml.collate(encs, pad_id=S["<|bos|>"])
        with torch.no_grad():
            logits = model(x)["logits"]
        V = logits.size(-1)
        manual = F.cross_entropy(logits.view(-1, V).float(), y.view(-1), ignore_index=-1)
        got = self.ml.evaluate(model, encs, batch_size=3, device="cpu", dtype=torch.float32,
                               pad_id=S["<|bos|>"])
        self.assertAlmostEqual(got["ce"], float(manual), places=5)
        self.assertEqual(got["supervised_tokens"], 3 + 6 + 2)
        rows = got["per_example_ce_sum_and_count"]
        self.assertEqual([c for _, c in rows], [3, 6, 2])
        self.assertAlmostEqual(sum(s for s, _ in rows) / 11, got["ce"], places=5)
        self.assertEqual(got["nonpad_input_tokens"], sum(len(e["input_ids"]) - 1 for e in encs))
        # not the mean of per-example means
        per = []
        for e in encs:
            r = self.ml.evaluate(model, [e], batch_size=1, device="cpu", dtype=torch.float32,
                                 pad_id=S["<|bos|>"])
            per.append(r["ce"])
        self.assertNotAlmostEqual(got["ce"], sum(per) / len(per), places=4)
        self.assertAlmostEqual(math.exp(got["ce"]), got["perplexity"], places=6)

    def test_padding_and_batch_size_do_not_change_the_loss(self):
        model = tiny_model()
        encs = [hand_encoding([100 + i] * (i + 1), [200 + i] * (3 - i % 3)) for i in range(5)]
        results = [self.ml.evaluate(model, encs, batch_size=b, device="cpu",
                                    dtype=torch.float32, pad_id=S["<|bos|>"])["ce"]
                   for b in (1, 2, 5)]
        for r in results[1:]:
            self.assertAlmostEqual(results[0], r, places=5)
        # padding token value is irrelevant
        other = self.ml.evaluate(model, encs, batch_size=5, device="cpu", dtype=torch.float32,
                                 pad_id=7)["ce"]
        self.assertAlmostEqual(results[0], other, places=5)


class FrozenTokenizerTests(unittest.TestCase):
    def test_special_token_ids_match_tokenizer_json(self):
        try:
            from tokenizers import Tokenizer
        except ImportError:
            self.skipTest("tokenizers not installed")
        tok = Tokenizer.from_file(str(common.DEFAULT_TOKENIZER))
        common.check_special_tokens(tok)
        self.assertEqual(common.sha256_file(common.DEFAULT_TOKENIZER),
                         "78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272")


def _real_template():
    try:
        return common.load_template_and_tokenizer()
    except SystemExit:
        return None


@unittest.skipIf(torch is None or _real_template() is None,
                 "data_pipeline.chat (feature/data worktree) not importable")
class RealTemplateTests(unittest.TestCase):
    """Run against the data owner's ChatTemplate; must pass before any real run."""

    @classmethod
    def setUpClass(cls):
        cls.tmpl, cls.tok = _real_template()

    def examples(self):
        return [("list files in the current directory", "ls"),
                ("  count lines in a.txt ", " wc -l a.txt "),
                ('print "hi" twice', "echo hi; echo hi"),
                ("find big files", "find . -size +100M -print")]

    def test_mask_labels_and_shift(self):
        from eval_nl2bash import masked_loss

        for nl, bash in self.examples():
            enc = self.tmpl.encode(self.tok, nl, bash)
            enc = {k: list(enc[k]) for k in ("input_ids", "labels", "loss_mask")}
            common.check_encoding(enc)
            x, y = masked_loss.shift(enc)
            sup = [i for i, t in enumerate(y) if t != -1]
            k = enc["input_ids"].index(common.ASSISTANT_START)
            self.assertEqual(sup[0], k)
            self.assertEqual(y[sup[0]], enc["input_ids"][k + 1])
            self.assertEqual(y[sup[-1]], common.ASSISTANT_END)
            cmd_ids = enc["input_ids"][k + 1:-1]
            self.assertEqual(self.tok.decode(cmd_ids, skip_special_tokens=False), bash.strip())


if __name__ == "__main__":
    unittest.main()
