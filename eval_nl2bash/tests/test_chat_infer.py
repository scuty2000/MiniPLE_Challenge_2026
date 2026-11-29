"""Chat inference CLI: stop handling, prompt provenance, determinism (CPU only)."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from eval_nl2bash import common, prompting  # noqa: E402

END = common.ASSISTANT_END


def _template_available() -> bool:
    try:
        common.load_template_and_tokenizer()
        return True
    except SystemExit:
        return False


class ScriptedModel:
    """Fake model: the argmax of the last position follows a fixed script."""

    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def __call__(self, x):
        logits = torch.zeros(1, x.shape[1], 32768)
        logits[0, -1, self.script[min(self.calls, len(self.script) - 1)]] = 1.0
        self.calls += 1
        return {"logits": logits}


def save_tiny(path: Path, *, sft: bool = True):
    from model import MiniPLE, MiniPLEConfig

    torch.manual_seed(0)
    cfg = MiniPLEConfig(vocab_size=32768, max_seq_len=128, n_layers=1, d_model=16, d_ff=32,
                        n_heads=2, n_kv_heads=1, head_dim=8, local_window=8,
                        attention_pattern="G", ple_dim=4, attn_backend="sdpa", loss_backend="chunked")
    state = {"model": MiniPLE(cfg).state_dict(), "model_config": asdict(cfg), "step": 3}
    if sft:
        state["format"] = common.SFT_CHECKPOINT_FORMAT
    torch.save(state, path)


@unittest.skipIf(torch is None, "torch not installed")
class GreedyTests(unittest.TestCase):
    def test_stops_at_assistant_end(self):
        from eval_nl2bash.chat_infer import greedy_no_cache

        m = ScriptedModel([101, 102, END, 103, 104])
        out = greedy_no_cache(m, [1, 2, 3], 10, END, torch.device("cpu"))
        self.assertEqual(out, [101, 102, END])
        self.assertEqual(m.calls, 3)

    def test_respects_max_new_tokens(self):
        from eval_nl2bash.chat_infer import greedy_no_cache

        out = greedy_no_cache(ScriptedModel([7]), [1], 4, END, torch.device("cpu"))
        self.assertEqual(out, [7, 7, 7, 7])


@unittest.skipIf(torch is None or not _template_available(), "needs torch and data_pipeline.chat")
class ChatModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.sft = Path(cls.tmp.name) / "sft.pt"
        cls.base = Path(cls.tmp.name) / "base.pt"
        save_tiny(cls.sft)
        save_tiny(cls.base, sft=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_answer_fields_prompt_and_determinism(self):
        from eval_nl2bash.chat_infer import ChatModel

        chat = ChatModel(self.sft, device="cpu", max_new_tokens=6)
        a = chat.answer(["  list files in the current directory "])
        b = chat.answer(["list files in the current directory"])
        self.assertEqual(a, b)  # stripped request, deterministic greedy
        row = a[0]
        for key in ("nl", "prediction", "raw_output", "no_stop", "multiline", "stop_reason",
                    "n_generated_tokens", "checkpoint_sha256", "prompt_hash", "prompt_method",
                    "decoding", "backend"):
            self.assertIn(key, row)
        ids, method = prompting.sft_prompt_ids(chat.tmpl, chat.tok, "list files in the current directory")
        self.assertEqual(row["prompt_hash"], prompting.ids_hash(ids))
        self.assertEqual(method, row["prompt_method"])
        self.assertEqual(row["prompt_method"], "render_prompt")
        self.assertLessEqual(row["n_generated_tokens"], 6)
        self.assertEqual(row["backend"], "cpu-nocache-fp32")
        self.assertEqual(row["checkpoint_sha256"], common.sha256_file(self.sft))

    def test_base_checkpoint_refused_without_flag(self):
        from eval_nl2bash.chat_infer import ChatModel

        with self.assertRaises(SystemExit):
            ChatModel(self.base, device="cpu", max_new_tokens=2)
        ChatModel(self.base, device="cpu", max_new_tokens=2, allow_non_sft=True)

    def test_cli_writes_jsonl(self):
        from eval_nl2bash import chat_infer

        out = Path(self.tmp.name) / "answers.jsonl"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = chat_infer.main(["--checkpoint", str(self.sft), "--device", "cpu",
                                  "--max-new-tokens", "4", "--nl", "show the date",
                                  "--nl", "count lines in a.txt", "--out", str(out)])
        self.assertEqual(rc, 0)
        rows = [json.loads(l) for l in out.read_text().splitlines()]
        self.assertEqual([r["nl"] for r in rows], ["show the date", "count lines in a.txt"])
        self.assertIn("-> ", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
