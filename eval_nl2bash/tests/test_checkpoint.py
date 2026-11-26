"""Checkpoint reading and the evaluator adapter on a tiny CPU model."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


@unittest.skipIf(torch is None, "torch not installed")
class CheckpointTests(unittest.TestCase):
    def make(self, d: Path, *, compiled_prefix=False, trainer_format=True) -> tuple[Path, dict]:
        from model import MiniPLE, MiniPLEConfig

        torch.manual_seed(0)
        cfg = MiniPLEConfig(vocab_size=64, max_seq_len=16, n_layers=1, d_model=8, d_ff=16,
                            n_heads=2, n_kv_heads=1, head_dim=4, local_window=4,
                            attention_pattern="G", ple_dim=4, attn_backend="sdpa")
        sd = MiniPLE(cfg).state_dict()
        model_sd = {("_orig_mod." + k if compiled_prefix else k): v for k, v in sd.items()}
        state = {"model": model_sd, "model_config": asdict(cfg)}
        if trainer_format:
            state.update(step=9, schedule={"tokens_per_step": 128})
        path = d / "c.pt"
        torch.save(state, path)
        return path, sd

    def test_read_and_load(self):
        from eval_nl2bash import common

        with tempfile.TemporaryDirectory() as d:
            path, sd = self.make(Path(d), compiled_prefix=True, trainer_format=False)
            ck = common.read_checkpoint(path)
            self.assertEqual(ck["adapter_notes"], ["stripped _orig_mod. prefix"])
            model, info = common.load_model(path, "cpu")
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(v, sd[k]))
            self.assertEqual(info["parameters"], sum(v.numel() for k, v in sd.items()
                                                     if k in dict(model.named_parameters())))

    def test_adapter_only_repackages(self):
        from eval_nl2bash import make_eval_checkpoint as mec

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            ok, _ = self.make(d)
            self.assertFalse(mec.needs_adapter(ok))
            src, sd = self.make(d, compiled_prefix=True, trainer_format=False)
            self.assertTrue(mec.needs_adapter(src))
            out = d / "eval.pt"
            subprocess.run([sys.executable, "-m", "eval_nl2bash.make_eval_checkpoint",
                            "--source", str(src), "--out", str(out)], cwd=ROOT, check=True,
                           capture_output=True)
            st = torch.load(out, weights_only=False)
            self.assertEqual(set(st["model"]), set(sd))
            self.assertTrue(all(torch.equal(st["model"][k], sd[k]) for k in sd))
            self.assertEqual((st["step"], st["schedule"]["tokens_per_step"]), (0, 0))
            self.assertFalse(mec.needs_adapter(out))


if __name__ == "__main__":
    unittest.main()
