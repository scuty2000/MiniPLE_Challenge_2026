"""CPU correctness checks for the Track E SFT trainer.

These tests use a tiny MiniPLE configuration and hand-built token sequences in
the documented chat layout.  They do not read the training data or download a
checkpoint; every check is deterministic and CPU-only.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:  # Keep the non-torch data checks runnable on a laptop.
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None
    F = None

import train_sft  # noqa: E402

BOS = 32759
USER_START = 32760
USER_END = 32761
ASSISTANT_START = 32762
ASSISTANT_END = 32763
TOKENIZER = ROOT / "baselines" / "validation" / "tokenizer.json"


def hand_encoding(user: list[int], command: list[int]) -> dict:
    """The documented SFT layout with an assistant-only loss mask."""
    ids = [BOS, USER_START, *user, USER_END, ASSISTANT_START, *command, ASSISTANT_END]
    assistant_start = ids.index(ASSISTANT_START)
    mask = [0] * (assistant_start + 1) + [1] * (len(ids) - assistant_start - 1)
    labels = [token if flag else -1 for token, flag in zip(ids, mask)]
    return {"input_ids": ids, "labels": labels, "loss_mask": mask}


def tiny_model(seed: int = 0):
    from model import MiniPLE, MiniPLEConfig

    torch.manual_seed(seed)
    cfg = MiniPLEConfig(
        vocab_size=32768,
        max_seq_len=64,
        n_layers=1,
        d_model=16,
        d_ff=32,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        local_window=8,
        attention_pattern="G",
        ple_dim=4,
        attn_backend="sdpa",
        loss_backend="chunked",
        dropout=0.0,
    )
    model = MiniPLE(cfg)
    # Zero-initialized residual projections are correct for training, but a
    # non-trivial model makes the loss/gradient comparisons more meaningful.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    return model


def tiny_optimizer(model):
    from muon import MuonAdamW

    return MuonAdamW(
        model,
        lr=1e-3,
        muon_lr=2e-3,
        weight_decay=0.1,
        betas=(0.9, 0.95),
        momentum=0.95,
        ns_steps=5,
        compile_ns=False,
    )


def fake_args(**overrides):
    values = {
        "base_checkpoint": Path("baselines/50b/final_l3_mix.pt"),
        "data_dir": Path("data/nl2bash/processed"),
        "train_split": "train_curated",
        "eval_split": "dev",
        "tokenizer": TOKENIZER,
        "out_dir": Path("runs/test_sft"),
        "micro_batch": 2,
        "grad_accum": 1,
        "lr": 1e-3,
        "muon_lr": 2e-3,
        "weight_decay": 0.1,
        "beta1": 0.9,
        "beta2": 0.95,
        "muon_momentum": 0.95,
        "muon_ns_steps": 5,
        "warmup_steps": 0,
        "max_steps": 3,
        "eval_interval": 1,
        "save_interval": 1,
        "log_interval": 1,
        "eval_batch_size": 2,
        "seed": 1337,
        "device": "cpu",
        "dtype": "fp32",
        "grad_clip": 1.0,
        "max_seq_len": 64,
        "too_long": "skip",
        "grad_checkpointing": False,
        "attn": "sdpa",
        "loss_backend": "chunked",
        "resume": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def make_schedule(args, *, step: int, train_tokens: int, assistant_tokens: int,
                  examples: int, val_loss: float | None = 1.25,
                  val_loss_step: int | None = None):
    return train_sft.build_schedule(
        args=args,
        max_steps=args.max_steps,
        base_checkpoint_sha256="a" * 64,
        dataset_manifest_sha256="b" * 64,
        tokenizer_sha256="c" * 64,
        step=step,
        train_tokens=train_tokens,
        assistant_tokens=assistant_tokens,
        examples=examples,
        val_loss=val_loss,
        val_loss_step=step if val_loss_step is None else val_loss_step,
        dtype=torch.float32,
    )


@unittest.skipIf(torch is None, "torch not installed")
class ShiftAndMaskTests(unittest.TestCase):
    def test_shifted_targets_and_assistant_end(self):
        encoded = hand_encoding([101, 102], [201, 202, 203])
        x, y, mask = train_sft.collate([encoded])
        first = encoded["input_ids"].index(ASSISTANT_START)
        self.assertEqual(int(x[0, first]), ASSISTANT_START)
        self.assertEqual(int(y[0, first]), 201)
        self.assertEqual(
            y[0, first:first + 4].tolist(),
            [201, 202, 203, ASSISTANT_END],
        )
        self.assertEqual(int(x[0, first + 1]), 201)
        self.assertEqual(int(x[0, first + 3]), 203)
        self.assertEqual(int(y[0, -1]), ASSISTANT_END)
        # No prompt token is ever a target, and <|assistant_start|> predicts
        # the first command token rather than being predicted itself.
        self.assertTrue(bool((y[0, :first] == -1).all()))
        supervised = y[0][y[0] != -1].tolist()
        self.assertNotIn(ASSISTANT_START, supervised)
        self.assertNotIn(BOS, supervised)
        self.assertEqual(int(mask.sum()), len(encoded["input_ids"]) - first - 1)

    def test_prompt_and_pad_labels_are_ignored(self):
        examples = [
            hand_encoding([101], [201, 202]),
            hand_encoding([102, 103, 104], [203]),
        ]
        x, y, mask = train_sft.collate(examples)
        for row, example in enumerate(examples):
            start = example["input_ids"].index(ASSISTANT_START)
            self.assertTrue(bool((y[row, :start] == -1).all()))
            self.assertFalse(bool(mask[row, :start].any()))
            real_width = len(example["input_ids"]) - 1
            if real_width < x.size(1):
                self.assertTrue(bool((x[row, real_width:] == BOS).all()))
                self.assertTrue(bool((y[row, real_width:] == -1).all()))
                self.assertFalse(bool(mask[row, real_width:].any()))
        self.assertTrue(torch.equal(mask, y != -1))

    def test_supervised_count_matches_loss_mask_shift(self):
        examples = [
            hand_encoding([1, 2], [3]),
            hand_encoding([4], [5, 6, 7]),
            hand_encoding([8, 9, 10, 11], [12, 13]),
        ]
        for example in examples:
            _, y, mask = train_sft.collate([example])
            expected = sum(example["loss_mask"][1:])
            self.assertEqual(int((y != -1).sum()), expected)
            self.assertEqual(int(mask.sum()), expected)


@unittest.skipIf(torch is None, "torch not installed")
class LossTests(unittest.TestCase):
    def setUp(self):
        self.model = tiny_model()

    def test_manual_token_weighted_ce_matches_trainer(self):
        examples = [
            hand_encoding([101, 102], [201, 202, 203]),
            hand_encoding([103], [204]),
            hand_encoding([104, 105, 106], [205, 206]),
        ]
        x, y, mask = train_sft.collate(examples)
        model = self.model.eval()
        with torch.no_grad():
            hidden = model._decoder(x)
            logits = F.linear(hidden, model.token_embedding.weight)
            manual = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                y.reshape(-1),
                ignore_index=-1,
            )
        loss, supervised = train_sft.masked_lm_loss(model, x, y)
        self.assertEqual(supervised, int((y != -1).sum()))
        self.assertEqual(supervised, int(mask.sum()))
        self.assertEqual(supervised, sum(sum(e["loss_mask"][1:]) for e in examples))
        self.assertAlmostEqual(float(loss.detach()), float(manual), places=5)

    def test_ignored_labels_and_padding_do_not_change_loss(self):
        examples = [
            hand_encoding([101], [201, 202]),
            hand_encoding([102, 103, 104], [203]),
        ]
        x, y, mask = train_sft.collate(examples)
        model = self.model.eval()
        loss, supervised = train_sft.masked_lm_loss(model, x, y)

        # The first unshifted label (BOS) is never in y.  Changing it must not
        # matter.
        changed = copy.deepcopy(examples)
        changed[0]["labels"][0] = 12345
        x2, y2, mask2 = train_sft.collate(changed)
        loss2, supervised2 = train_sft.masked_lm_loss(model, x2, y2)
        self.assertEqual(supervised2, supervised)
        self.assertAlmostEqual(float(loss2.detach()), float(loss.detach()), places=6)

        # Extra right-padding labels are -1 and extra padded input positions
        # are causally invisible.  Changing their values must not matter.
        pad = 3
        x3 = torch.cat([x, torch.full((x.size(0), pad), BOS, dtype=torch.long)], dim=1)
        y3 = torch.cat([y, torch.full((y.size(0), pad), -1, dtype=torch.long)], dim=1)
        mask3 = torch.cat(
            [mask, torch.zeros((mask.size(0), pad), dtype=torch.bool)], dim=1
        )
        loss3, supervised3 = train_sft.masked_lm_loss(model, x3, y3)
        self.assertEqual(supervised3, supervised)
        self.assertAlmostEqual(float(loss3.detach()), float(loss.detach()), places=6)
        x4 = x3.clone()
        x4[:, -pad:] = 1234
        loss4, _ = train_sft.masked_lm_loss(model, x4, y3)
        self.assertAlmostEqual(float(loss4.detach()), float(loss.detach()), places=6)

    def test_token_weighted_gradient_accumulation_matches_single_batch(self):
        examples = [
            hand_encoding([101, 102], [201, 202, 203]),
            hand_encoding([103], [204]),
            hand_encoding([104, 105, 106], [205, 206]),
        ]
        model = self.model.train()
        full_x, full_y, full_mask = train_sft.collate(examples)
        full_loss, full_supervised = train_sft.masked_lm_loss(model, full_x, full_y)
        full_loss.backward()
        full_grads = {
            name: parameter.grad.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }
        self.assertEqual(full_supervised, int(full_mask.sum()))
        model.zero_grad(set_to_none=True)

        parts = [train_sft.collate([example]) for example in examples]
        total_supervised = sum(int((y != -1).sum()) for _, y, _ in parts)
        accumulated_loss = 0.0
        for x, y, mask in parts:
            loss, supervised = train_sft.masked_lm_loss(model, x, y)
            self.assertEqual(supervised, int(mask.sum()))
            (loss * (supervised / total_supervised)).backward()
            accumulated_loss += float(loss.detach()) * supervised / total_supervised
        self.assertEqual(total_supervised, full_supervised)
        self.assertAlmostEqual(accumulated_loss, float(full_loss.detach()), places=5)
        for name, parameter in model.named_parameters():
            if name in full_grads:
                self.assertIsNotNone(parameter.grad, name)
                torch.testing.assert_close(
                    parameter.grad, full_grads[name],
                    rtol=1e-5, atol=1e-6,
                )

    def test_finite_gradients_and_optimizer_step(self):
        examples = [
            hand_encoding([101, 102], [201, 202]),
            hand_encoding([103], [204, 205]),
        ]
        model = self.model.train()
        optimizer = tiny_optimizer(model)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        parts = [train_sft.collate([example]) for example in examples]
        batches = [(x, y) for x, y, _ in parts]
        stats = train_sft.run_optimizer_step(
            model, optimizer, scaler, batches,
            grad_clip=1.0,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.assertEqual(
            stats["supervised_tokens"],
            sum(sum(e["loss_mask"][1:]) for e in examples),
        )
        self.assertTrue(all(torch.isfinite(parameter).all() for parameter in model.parameters()))
        for name, parameter in model.named_parameters():
            self.assertIsNone(parameter.grad, name)


@unittest.skipIf(torch is None, "torch not installed")
class CausalityTests(unittest.TestCase):
    def test_changing_a_future_token_does_not_change_earlier_logits(self):
        model = tiny_model().eval()
        x = torch.randint(100, 1000, (2, 12), dtype=torch.long)
        changed = x.clone()
        changed[:, -1] = torch.randint(100, 1000, (2,), dtype=torch.long)
        with torch.no_grad():
            hidden = model._decoder(x)
            hidden_changed = model._decoder(changed)
            logits = F.linear(hidden, model.token_embedding.weight)
            logits_changed = F.linear(hidden_changed, model.token_embedding.weight)
        torch.testing.assert_close(
            hidden[:, :-1], hidden_changed[:, :-1],
            rtol=0.0, atol=1e-6,
        )
        torch.testing.assert_close(
            logits[:, :-1], logits_changed[:, :-1],
            rtol=0.0, atol=1e-6,
        )


@unittest.skipIf(torch is None, "torch not installed")
class CheckpointTests(unittest.TestCase):
    def test_generation_checkpoint_metadata_and_strict_load(self):
        from model import MiniPLE, MiniPLEConfig

        model = tiny_model()
        args = fake_args()
        schedule = make_schedule(
            args, step=3, train_tokens=120, assistant_tokens=48, examples=6,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best_dev.pt"
            train_sft.save_generation_checkpoint(
                path, model, step=3, schedule=schedule, args=args, val_loss=1.25,
            )
            payload = torch.load(path, map_location="cpu", weights_only=False)
            for key in ("model", "model_config", "step", "schedule", "args", "val_loss"):
                self.assertIn(key, payload)
            self.assertEqual(payload["step"], 3)
            self.assertEqual(payload["val_loss"], 1.25)
            self.assertEqual(payload["format"], train_sft.SFT_CHECKPOINT_FORMAT)
            schedule_out = payload["schedule"]
            for key in (
                "tokens_per_step", "base_checkpoint_sha256",
                "inherited_training_tokens", "sft_train_tokens",
                "sft_assistant_tokens", "dataset_manifest_sha256", "args",
                "val_loss",
            ):
                self.assertIn(key, schedule_out)
            self.assertEqual(schedule_out["tokens_per_step"], 40)
            self.assertEqual(schedule_out["inherited_training_tokens"], 49_999_872_000)
            self.assertEqual(schedule_out["base_checkpoint_sha256"], "a" * 64)
            self.assertEqual(schedule_out["dataset_manifest_sha256"], "b" * 64)
            self.assertEqual(schedule_out["sft_train_tokens"], 120)
            self.assertEqual(schedule_out["sft_assistant_tokens"], 48)
            self.assertEqual(schedule_out["args"]["micro_batch"], 2)
            self.assertEqual(schedule_out["val_loss"], 1.25)

            self.assertTrue(payload["model"])
            self.assertFalse(any(key.startswith("_orig_mod.") for key in payload["model"]))
            self.assertEqual(set(payload["model"]), set(model.state_dict()))
            cfg = MiniPLEConfig.from_checkpoint(payload["model_config"])
            loaded = MiniPLE(cfg)
            loaded.load_state_dict(payload["model"], strict=True)

            missing = dict(payload["model"])
            missing.pop(next(iter(missing)))
            with self.assertRaises(RuntimeError):
                loaded.load_state_dict(missing, strict=True)
            extra = dict(payload["model"])
            extra["unexpected.weight"] = torch.zeros(1)
            with self.assertRaises(RuntimeError):
                loaded.load_state_dict(extra, strict=True)

            # The benchmark/eval readers only require model/model_config/step;
            # evaluate_loss additionally requires schedule.tokens_per_step.
            from eval_nl2bash import common
            read = common.read_checkpoint(path)
            self.assertEqual(read["step"], 3)
            self.assertEqual(read["schedule"]["tokens_per_step"], 40)

    def test_resume_metadata_rejects_wrong_lineage(self):
        args = fake_args()
        schedule = make_schedule(
            args, step=3, train_tokens=120, assistant_tokens=48, examples=6,
        )
        train_sft.check_resume_metadata(
            schedule,
            base_checkpoint_sha256="a" * 64,
            dataset_manifest_sha256="b" * 64,
            expected={},
        )
        with self.assertRaisesRegex(ValueError, "base_checkpoint_sha256"):
            train_sft.check_resume_metadata(
                schedule,
                base_checkpoint_sha256="f" * 64,
                dataset_manifest_sha256="b" * 64,
                expected={},
            )
        with self.assertRaisesRegex(ValueError, "dataset_manifest_sha256"):
            train_sft.check_resume_metadata(
                schedule,
                base_checkpoint_sha256="a" * 64,
                dataset_manifest_sha256="f" * 64,
                expected={},
            )
        broken = dict(schedule)
        del broken["inherited_training_tokens"]
        with self.assertRaisesRegex(ValueError, "missing keys"):
            train_sft.check_resume_metadata(
                broken,
                base_checkpoint_sha256="a" * 64,
                dataset_manifest_sha256="b" * 64,
                expected={},
            )

    def test_resume_equivalence_for_a_few_steps(self):
        from model import MiniPLE, MiniPLEConfig

        args = fake_args(max_steps=3, micro_batch=1, grad_accum=1)
        examples = [
            hand_encoding([101, 102], [201, 202]),
            hand_encoding([103], [203, 204]),
        ]
        batches = []
        step_examples = 0
        step_input_tokens = 0
        step_assistant_tokens = 0
        for example in examples:
            x, y, _ = train_sft.collate([example])
            batches.append((x, y))
            step_examples += 1
            step_input_tokens += len(example["input_ids"]) - 1
            step_assistant_tokens += sum(example["loss_mask"][1:])

        model = tiny_model()
        optimizer = tiny_optimizer(model)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        for _ in range(2):
            train_sft.run_optimizer_step(
                model, optimizer, scaler, batches,
                grad_clip=1.0, device=torch.device("cpu"), dtype=torch.float32,
            )
        counters = {
            "train_tokens": 2 * step_input_tokens,
            "assistant_tokens": 2 * step_assistant_tokens,
            "examples": 2 * step_examples,
        }
        schedule = make_schedule(
            args,
            step=2,
            train_tokens=counters["train_tokens"],
            assistant_tokens=counters["assistant_tokens"],
            examples=counters["examples"],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last_state.pt"
            train_sft.save_full_state(
                path, model, optimizer, scaler,
                step=2, schedule=schedule, args=args,
                loader_state={"epoch": 0, "cursor": 2},
                counters=counters, val_loss=1.25, best_val_loss=1.25,
            )

            cfg = MiniPLEConfig.from_checkpoint(asdict(model.cfg))
            resumed = MiniPLE(cfg)
            resumed_optimizer = tiny_optimizer(resumed)
            resumed_scaler = torch.amp.GradScaler("cpu", enabled=False)
            restored = train_sft.restore_full_state(
                path, resumed, resumed_optimizer, resumed_scaler,
                args=args,
                base_checkpoint_sha256="a" * 64,
                dataset_manifest_sha256="b" * 64,
                max_steps=3,
                tokenizer_sha256="c" * 64,
                dtype=torch.float32,
                device=torch.device("cpu"),
            )
        self.assertEqual(restored["step"], 2)
        self.assertEqual(restored["loader"], {"epoch": 0, "cursor": 2})
        self.assertEqual(restored["counters"], counters)
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(
                parameter, dict(resumed.named_parameters())[name],
                rtol=0.0, atol=0.0,
            )

        # Both continue from the same state; the next update must agree.
        train_sft.run_optimizer_step(
            model, optimizer, scaler, batches,
            grad_clip=1.0, device=torch.device("cpu"), dtype=torch.float32,
        )
        train_sft.run_optimizer_step(
            resumed, resumed_optimizer, resumed_scaler, batches,
            grad_clip=1.0, device=torch.device("cpu"), dtype=torch.float32,
        )
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(
                parameter, dict(resumed.named_parameters())[name],
                rtol=1e-6, atol=1e-7,
            )


def _real_template():
    try:
        from data_pipeline.chat import ChatTemplate, load_tokenizer
        return ChatTemplate(), load_tokenizer(str(TOKENIZER))
    except Exception:
        return None


_REAL_TEMPLATE = _real_template()


@unittest.skipIf(torch is None or _REAL_TEMPLATE is None,
                 "torch or the frozen tokenizer is not available")
class RealTemplateTests(unittest.TestCase):
    def test_real_chat_mask_and_shift(self):
        template, tokenizer = _REAL_TEMPLATE
        encoded = template.encode(tokenizer, "list all files", "ls -la")
        clean = {
            "input_ids": list(encoded["input_ids"]),
            "labels": list(encoded["labels"]),
            "loss_mask": list(encoded["loss_mask"]),
        }
        checked, skipped = train_sft.encode_rows(
            [{"id": "test", "nl": "list all files", "bash": "ls -la"}],
            template, tokenizer, max_seq_len=2048, too_long="error",
        )
        self.assertEqual(skipped, 0)
        self.assertEqual(checked, [clean])
        x, y, mask = train_sft.collate([clean])
        start = clean["input_ids"].index(ASSISTANT_START)
        self.assertEqual(int(x[0, start]), ASSISTANT_START)
        self.assertEqual(int(y[0, start]), clean["input_ids"][start + 1])
        self.assertEqual(int(y[0, -1]), ASSISTANT_END)
        self.assertEqual(int(mask.sum()), sum(clean["loss_mask"][1:]))


if __name__ == "__main__":
    unittest.main()
