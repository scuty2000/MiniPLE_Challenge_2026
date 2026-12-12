"""CPU correctness checks for the Track E SFT trainer.

These tests use a tiny MiniPLE configuration and hand-built token sequences in
the documented chat layout.  They do not read the training data or download a
checkpoint; every check is deterministic and CPU-only.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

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


def backend_record(**overrides):
    values = {
        "attn_backend": "sdpa",
        "loss_backend": "chunked",
        "gradient_checkpointing": False,
        "ce_chunk_size": 2048,
        "dtype": "torch.float32",
        "device_type": "cpu",
    }
    values.update(overrides)
    return values


def provenance_record():
    return {
        "git": {"commit": "d" * 40, "dirty": False},
        "source_sha256": {"train_sft.py": "e" * 64},
        "chat_template": {"worktree": "fixture", "instruction": "Write a bash command for: "},
        "backends": backend_record(),
        "environment": {"torch": "fixture", "threads": {"torch": 1}},
    }


def fake_args(**overrides):
    values = {
        "base_checkpoint": Path("baselines/50b/final_l3_mix.pt"),
        "allow_unverified_base": False,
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
        "epochs": 1,
        "lr_cycle": "total",
        "lr_cycle_peak_decay": 1.0,
        "eval_at_epoch_end": False,
        "early_stop_patience": 0,
        "early_stop_min_delta": 0.0,
        "wandb_project": None,
        "wandb_entity": None,
        "wandb_run_name": None,
        "wandb_mode": "disabled",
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
                  val_loss_step: int | None = None,
                  epochs_completed: int = 0, repeated_examples: int = 0,
                  train_split_examples: int | None = None,
                  backends: dict | None = None,
                  provenance: dict | None = None,
                  inherited_training_tokens: int | None = 49_999_872_000):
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
        epochs_completed=epochs_completed,
        repeated_examples=repeated_examples,
        train_split_examples=train_split_examples,
        inherited_training_tokens=inherited_training_tokens,
        backends=backends or backend_record(),
        provenance=provenance or provenance_record(),
    )


def make_counters(*, train_tokens: int, assistant_tokens: int, examples: int,
                  epochs_completed: int = 0, repeated_examples: int = 0):
    return {
        "train_tokens": train_tokens,
        "assistant_tokens": assistant_tokens,
        "examples": examples,
        "train_examples": examples,
        "epochs_completed": epochs_completed,
        "repeated_examples": repeated_examples,
    }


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
        counters = make_counters(
            train_tokens=2 * step_input_tokens,
            assistant_tokens=2 * step_assistant_tokens,
            examples=2 * step_examples,
        )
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


@unittest.skipIf(torch is None, "torch not installed")
class LRFactorTests(unittest.TestCase):
    def test_total_cycle_matches_existing_linear_schedule(self):
        for step in (0, 1, 49, 50, 100, 871):
            self.assertAlmostEqual(
                train_sft.lr_factor_for_step(step, 872, 872, 50, "total"),
                train_sft.lr_factor(step, 872, 50),
            )

    def test_epoch_cycle_resets_at_epoch_boundaries(self):
        one_epoch = 100
        for step in (0, 1, 49, 50, 99):
            self.assertAlmostEqual(
                train_sft.lr_factor_for_step(step, 500, one_epoch, 10, "epoch"),
                train_sft.lr_factor(step, one_epoch, 10),
            )
        self.assertAlmostEqual(
            train_sft.lr_factor_for_step(100, 500, one_epoch, 10, "epoch"),
            train_sft.lr_factor(0, one_epoch, 10),
        )
        self.assertAlmostEqual(
            train_sft.lr_factor_for_step(150, 500, one_epoch, 10, "epoch"),
            train_sft.lr_factor(50, one_epoch, 10),
        )

    def test_epoch_cycle_peak_decay_scales_later_epochs(self):
        one_epoch = 100
        # The first epoch is unchanged.
        self.assertAlmostEqual(
            train_sft.lr_factor_for_step(50, 500, one_epoch, 10, "epoch", 0.25),
            train_sft.lr_factor(50, one_epoch, 10),
        )
        # Epoch 2 starts at 0.25x the one-epoch peak and keeps the same shape.
        self.assertAlmostEqual(
            train_sft.lr_factor_for_step(100, 500, one_epoch, 10, "epoch", 0.25),
            0.25 * train_sft.lr_factor(0, one_epoch, 10),
        )
        self.assertAlmostEqual(
            train_sft.lr_factor_for_step(150, 500, one_epoch, 10, "epoch", 0.25),
            0.25 * train_sft.lr_factor(50, one_epoch, 10),
        )
        # Epoch 3 decays again.
        self.assertAlmostEqual(
            train_sft.lr_factor_for_step(250, 500, one_epoch, 10, "epoch", 0.25),
            0.25**2 * train_sft.lr_factor(50, one_epoch, 10),
        )
        # Total-horizon cycling ignores the peak decay.
        self.assertAlmostEqual(
            train_sft.lr_factor_for_step(50, 500, one_epoch, 10, "total", 0.25),
            train_sft.lr_factor(50, 500, 10),
        )


class EvaluationScheduleTests(unittest.TestCase):
    def test_interval_final_and_epoch_end(self):
        self.assertTrue(train_sft.should_evaluate(
            100, eval_interval=100, epoch_finished=False, is_final=False,
            eval_at_epoch_end=False,
        ))
        self.assertFalse(train_sft.should_evaluate(
            101, eval_interval=100, epoch_finished=False, is_final=False,
            eval_at_epoch_end=False,
        ))
        self.assertTrue(train_sft.should_evaluate(
            101, eval_interval=100, epoch_finished=True, is_final=False,
            eval_at_epoch_end=True,
        ))
        self.assertTrue(train_sft.should_evaluate(
            999, eval_interval=0, epoch_finished=False, is_final=True,
            eval_at_epoch_end=False,
        ))
        self.assertFalse(train_sft.should_evaluate(
            101, eval_interval=0, epoch_finished=False, is_final=False,
            eval_at_epoch_end=False,
        ))


class EpochBoundaryTests(unittest.TestCase):
    def test_partial_final_update_never_repeats_examples(self):
        examples = [hand_encoding([100 + i], [200 + i, 201 + i]) for i in range(14)]
        loader = train_sft.ShuffleLoader(examples, micro_batch=3, seed=1337)
        seen = []
        batches, finished = train_sft.next_accumulation(loader, grad_accum=4)
        self.assertEqual([len(batch) for batch in batches], [3, 3, 3, 3])
        self.assertFalse(finished)
        seen.extend(example["input_ids"][2] for batch in batches for example in batch)
        batches, finished = train_sft.next_accumulation(loader, grad_accum=4)
        self.assertEqual([len(batch) for batch in batches], [2])
        self.assertTrue(finished)
        seen.extend(example["input_ids"][2] for batch in batches for example in batch)
        self.assertEqual(len(seen), 14)
        self.assertEqual(len(set(seen)), 14)
        self.assertEqual(loader.cursor, len(examples))
        self.assertEqual(train_sft.epoch_updates(14, 3, 4), 2)

    def test_last_update_can_have_fewer_microbatches_than_grad_accum(self):
        examples = [hand_encoding([100 + i], [200 + i]) for i in range(10)]
        loader = train_sft.ShuffleLoader(examples, micro_batch=3, seed=1337)
        batches, finished = train_sft.next_accumulation(loader, grad_accum=4)
        self.assertEqual([len(batch) for batch in batches], [3, 3, 3, 1])
        self.assertTrue(finished)
        self.assertEqual(loader.cursor, 10)
        self.assertEqual(train_sft.epoch_updates(10, 3, 4), 1)

    def test_max_steps_and_epochs(self):
        self.assertEqual(train_sft.resolve_max_steps(0, 14, 3, 4), 2)
        self.assertEqual(train_sft.resolve_max_steps(0, 14, 3, 4, epochs=3), 6)
        self.assertEqual(train_sft.resolve_max_steps(1, 14, 3, 4), 1)
        self.assertEqual(train_sft.resolve_max_steps(6, 14, 3, 4), 6)
        self.assertEqual(train_sft.resolve_max_steps(999, 14, 3, 4), 999)

    def test_early_stop_decision(self):
        # First eval is always an improvement.
        self.assertEqual(
            train_sft.early_stop_decision(None, 1.0, 0, min_delta=0.0, patience=2),
            (True, 0, False),
        )
        # A real improvement resets the patience counter.
        self.assertEqual(
            train_sft.early_stop_decision(1.0, 0.9, 1, min_delta=0.01, patience=2),
            (True, 0, False),
        )
        # A sub-threshold change is not an improvement.
        self.assertEqual(
            train_sft.early_stop_decision(1.0, 0.995, 0, min_delta=0.01, patience=2),
            (False, 1, False),
        )
        self.assertEqual(
            train_sft.early_stop_decision(1.0, 1.1, 1, min_delta=0.0, patience=2),
            (False, 2, True),
        )
        # patience=0 disables early stopping.
        self.assertEqual(
            train_sft.early_stop_decision(1.0, 1.1, 10, min_delta=0.0, patience=0),
            (False, 11, False),
        )


@unittest.skipIf(torch is None, "torch not installed")
class WandbHelpersTests(unittest.TestCase):
    def test_wandb_disabled_by_default(self):
        args = fake_args()
        self.assertFalse(train_sft._wandb_enabled(args))
        args.wandb_project = "miniple-track-e"
        args.wandb_mode = "online"
        self.assertTrue(train_sft._wandb_enabled(args))
        args.wandb_mode = "disabled"
        self.assertFalse(train_sft._wandb_enabled(args))

    def test_wandb_metrics_keeps_numeric_fields(self):
        payload = train_sft._wandb_metrics(
            "eval",
            {
                "step": 2,
                "ce": 1.5,
                "improved": True,
                "nested": {"x": 1},
                "path": "somewhere",
            },
        )
        self.assertEqual(
            payload,
            {"event/eval": 1, "eval/ce": 1.5, "eval/improved": True},
        )


class BackendTests(unittest.TestCase):
    def test_choose_device_indexes_bare_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")
        device = train_sft.choose_device("cuda")
        self.assertEqual(device.type, "cuda")
        self.assertIsNotNone(device.index)

    def test_auto_loss_falls_back_to_chunked(self):
        cfg = copy.deepcopy(tiny_model().cfg)
        cfg.attn_backend = "sdpa"
        cfg.loss_backend = "auto"
        with patch.object(train_sft, "_liger_available", return_value=False), patch.object(
            train_sft.MiniPLE,
            "_torch_memory_efficient_ce_available",
            return_value=False,
        ):
            record = train_sft.resolve_backends(
                cfg, torch.device("cpu"), torch.float32
            )
        self.assertEqual(record["loss_backend"], "chunked")

    def test_resolve_explicit_and_auto_backends_on_cpu(self):
        cfg = copy.deepcopy(tiny_model().cfg)
        cfg.attn_backend = "auto"
        cfg.loss_backend = "chunked"
        record = train_sft.resolve_backends(cfg, torch.device("cpu"), torch.float32)
        self.assertEqual(record["attn_backend"], "sdpa")
        self.assertEqual(record["loss_backend"], "chunked")
        self.assertFalse(record["gradient_checkpointing"])
        self.assertEqual(record["ce_chunk_size"], 2048)
        self.assertEqual(record["device_type"], "cpu")

        cfg.attn_backend = "flash"
        with self.assertRaisesRegex(ValueError, "flash"):
            train_sft.resolve_backends(cfg, torch.device("cpu"), torch.float32)
        cfg.attn_backend = "sdpa"
        cfg.loss_backend = "liger"
        with self.assertRaisesRegex(ValueError, "liger"):
            train_sft.resolve_backends(cfg, torch.device("cpu"), torch.float32)

    def test_resume_rejects_each_backend_change(self):
        args = fake_args()
        schedule = make_schedule(
            args, step=2, train_tokens=80, assistant_tokens=40, examples=4,
        )
        changes = (
            backend_record(attn_backend="flash"),
            backend_record(loss_backend="torch"),
            backend_record(gradient_checkpointing=True),
            backend_record(ce_chunk_size=512),
            backend_record(dtype="torch.bfloat16"),
            backend_record(device_type="cuda"),
        )
        for changed in changes:
            with self.assertRaisesRegex(ValueError, "backends"):
                train_sft.check_resume_metadata(
                    schedule,
                    base_checkpoint_sha256="a" * 64,
                    dataset_manifest_sha256="b" * 64,
                    expected={"backends": changed},
                )


class StepConventionTests(unittest.TestCase):
    def test_readers_do_not_add_one_for_sft_checkpoints(self):
        from eval_nl2bash.common import completed_steps, is_sft_checkpoint

        pretrain = {"step": 0, "schedule": {"tokens_per_step": 10}}
        self.assertFalse(is_sft_checkpoint(pretrain))
        self.assertEqual(completed_steps(pretrain), 1)
        self.assertEqual(completed_steps({"step": 4}), 5)
        sft0 = {"format": train_sft.SFT_CHECKPOINT_FORMAT, "step": 0}
        sft7 = {"format": train_sft.SFT_CHECKPOINT_FORMAT, "step": 7}
        self.assertTrue(is_sft_checkpoint(sft0))
        self.assertEqual(completed_steps(sft0), 0)
        self.assertEqual(completed_steps(sft7), 7)


class BaseLineageTests(unittest.TestCase):
    @staticmethod
    def base_state(*, step=1, total_steps=2, total_tokens=49_999_872_000,
                   fmt=None):
        state = {
            "model": {},
            "model_config": {},
            "step": step,
            "schedule": {
                "total_steps": total_steps,
                "total_scheduled_tokens": total_tokens,
            },
        }
        if fmt is not None:
            state["format"] = fmt
        return state

    def validate(self, state, *, sha, allow=False):
        return train_sft.validate_base_checkpoint(
            state, path=Path("base.pt"), sha256=sha, allow_unverified=allow,
        )

    def test_rejects_sft_checkpoints_as_base(self):
        state = self.base_state(fmt=train_sft.SFT_CHECKPOINT_FORMAT)
        with self.assertRaisesRegex(ValueError, "SFT checkpoint"):
            self.validate(state, sha=train_sft.KNOWN_50B_SHA256)
        state = self.base_state(fmt=train_sft.SFT_STATE_FORMAT)
        with self.assertRaisesRegex(ValueError, "SFT checkpoint"):
            self.validate(state, sha=train_sft.KNOWN_50B_SHA256)

    def test_known_50b_requires_declared_budget_and_completion(self):
        state = self.base_state()
        del state["schedule"]["total_scheduled_tokens"]
        with self.assertRaisesRegex(ValueError, "total_scheduled_tokens"):
            self.validate(state, sha=train_sft.KNOWN_50B_SHA256)

        state = self.base_state(total_tokens=1_000)
        with self.assertRaisesRegex(ValueError, "pretraining tokens"):
            self.validate(state, sha=train_sft.KNOWN_50B_SHA256)

        state = self.base_state(step=0, total_steps=2)
        with self.assertRaisesRegex(ValueError, "not complete"):
            self.validate(state, sha=train_sft.KNOWN_50B_SHA256)

        lineage = self.validate(
            self.base_state(), sha=train_sft.KNOWN_50B_SHA256,
        )
        self.assertTrue(lineage["base_verified_50b"])
        self.assertEqual(lineage["base_step"], 1)
        self.assertEqual(lineage["base_declared_total_tokens"], 49_999_872_000)
        self.assertEqual(lineage["inherited_training_tokens"], 49_999_872_000)

    def test_other_bases_require_an_explicit_opt_in(self):
        state = self.base_state(total_tokens=100)
        unknown = "f" * 64
        with self.assertRaisesRegex(ValueError, "allow-unverified-base"):
            self.validate(state, sha=unknown)
        lineage = self.validate(state, sha=unknown, allow=True)
        self.assertFalse(lineage["base_verified_50b"])
        self.assertEqual(lineage["base_declared_total_tokens"], 100)
        self.assertEqual(lineage["inherited_training_tokens"], 100)

        no_budget = self.base_state()
        del no_budget["schedule"]
        lineage = self.validate(no_budget, sha=unknown, allow=True)
        self.assertIsNone(lineage["base_declared_total_tokens"])
        self.assertIsNone(lineage["inherited_training_tokens"])


@unittest.skipIf(torch is None, "torch not installed")
class ProvenanceTests(unittest.TestCase):
    def test_schedule_records_source_template_environment_and_backends(self):
        provenance = train_sft.build_provenance(
            device=torch.device("cpu"),
            dtype=torch.float32,
            backends=backend_record(),
            template_instruction="Write a bash command for: ",
        )
        self.assertEqual(len(provenance["git"]["commit"]), 40)
        for name in train_sft.PROVENANCE_SOURCES:
            self.assertEqual(len(provenance["source_sha256"][name]), 64)
        self.assertEqual(
            provenance["chat_template"]["instruction"], "Write a bash command for: ",
        )
        self.assertIn("torch", provenance["environment"])
        self.assertIsInstance(provenance["environment"]["threads"]["torch"], int)
        self.assertEqual(provenance["backends"]["attn_backend"], "sdpa")

        args = fake_args()
        schedule = make_schedule(
            args, step=1, train_tokens=20, assistant_tokens=10, examples=2,
            provenance=provenance,
        )
        for key in ("git", "source_sha256", "chat_template", "environment"):
            self.assertIn(key, schedule["provenance"])
        self.assertIn("attn_backend", schedule["backends"])
        self.assertEqual(schedule["weight_decay_scope"],
                         "Muon hidden-matrix group only; AdamW group wd=0")


class ManifestTests(unittest.TestCase):
    @staticmethod
    def write_split(root: Path, *, out_dir: str):
        train = root / "train_curated.jsonl"
        dev = root / "dev.jsonl"
        train.write_text('{"nl": "list", "bash": "ls"}\n', encoding="utf-8")
        dev.write_text('{"nl": "show", "bash": "pwd"}\n', encoding="utf-8")
        (root / "split_manifest.json").write_text(json.dumps({
            "out_dir": out_dir,
            "raw_dir": out_dir + "/raw",
            "splits": {"train_curated": {
                "examples": 1, "path": str(root / "train_curated.jsonl"),
            }},
        }), encoding="utf-8")
        stats = {
            "examples": 1, "encoded_sequence_tokens": 10,
            "nonpadding_input_tokens": 9, "assistant_tokens": 4,
            "max_input_tokens": 9, "max_assistant_tokens": 4,
        }
        return train, dev, stats

    def test_split_manifest_hash_is_independent_of_host_path(self):
        with tempfile.TemporaryDirectory() as first, \
                tempfile.TemporaryDirectory() as second:
            hashes = []
            for directory in (Path(first), Path(second)):
                train, dev, stats = self.write_split(directory, out_dir=str(directory))
                manifest, digest = train_sft.build_dataset_manifest(
                    train_split="train_curated",
                    eval_split="dev",
                    train_path=train,
                    eval_path=dev,
                    train_stats=stats,
                    eval_stats=stats,
                    train_skipped=0,
                    eval_skipped=0,
                    tokenizer_sha256="c" * 64,
                    max_seq_len=64,
                    too_long="skip",
                )
                self.assertNotIn("split_manifest_sha256", manifest)
                self.assertIn("split_manifest_content_sha256", manifest)
                hashes.append(digest)
            self.assertEqual(hashes[0], hashes[1])

    def test_manifest_replacement_keeps_previous_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset_manifest.json"
            path.write_text("old manifest\n", encoding="utf-8")
            train_sft.write_dataset_manifest(path, {"manifest_sha256": "new"})
            self.assertEqual(path.with_name("dataset_manifest.json.prev").read_text(),
                             "old manifest\n")
            self.assertIn('"new"', path.read_text())
            self.assertFalse(path.with_name(path.name + ".tmp").exists())


@unittest.skipIf(torch is None, "torch not installed")
class IntegrationTests(unittest.TestCase):
    def test_accumulation_uses_run_optimizer_step(self):
        examples = [
            hand_encoding([101, 102], [201, 202, 203]),
            hand_encoding([103], [204]),
            hand_encoding([104, 105, 106], [205, 206]),
        ]
        model_a = tiny_model(seed=1)
        model_b = copy.deepcopy(model_a)
        optimizer_a = tiny_optimizer(model_a)
        optimizer_b = tiny_optimizer(model_b)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        microbatches = []
        for example in examples:
            x, y, mask = train_sft.collate([example])
            microbatches.append((x, y, mask))
        stats = train_sft.run_optimizer_step(
            model_a, optimizer_a, scaler, microbatches,
            grad_clip=1.0, device=torch.device("cpu"), dtype=torch.float32,
        )
        self.assertEqual(
            stats["supervised_tokens"],
            sum(sum(example["loss_mask"][1:]) for example in examples),
        )

        full_x, full_y, _ = train_sft.collate(examples)
        loss, _ = train_sft.masked_lm_loss(model_b, full_x, full_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_b.parameters(), 1.0)
        optimizer_b.step()
        optimizer_b.zero_grad(set_to_none=True)
        for name, parameter in model_a.named_parameters():
            torch.testing.assert_close(
                parameter, dict(model_b.named_parameters())[name],
                rtol=1e-4, atol=1e-6,
            )

    def test_training_mask_mismatch_is_rejected(self):
        model = tiny_model()
        optimizer = tiny_optimizer(model)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        x, y, mask = train_sft.collate([hand_encoding([1], [2, 3])])
        mask = mask.clone()
        mask[0, 0] = not mask[0, 0]
        with self.assertRaisesRegex(RuntimeError, "loss mask"):
            train_sft.run_optimizer_step(
                model, optimizer, scaler, [(x, y, mask)],
                grad_clip=1.0, device=torch.device("cpu"), dtype=torch.float32,
            )

    def test_resume_through_loader_rng_counters_and_lr_schedule(self):
        args = fake_args(max_steps=4, micro_batch=2, grad_accum=1, warmup_steps=1)
        examples = [hand_encoding([100 + i], [200 + i, 201 + i]) for i in range(8)]

        def begin(model_seed):
            model = tiny_model(seed=model_seed)
            return model, tiny_optimizer(model), torch.amp.GradScaler("cpu", enabled=False)

        def run_step(model, optimizer, scaler, loader, step_index, counters):
            factor = train_sft.lr_factor(step_index, args.max_steps, args.warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * factor
            batches, _ = train_sft.next_accumulation(loader, args.grad_accum)
            microbatches = []
            train_tokens = assistant_tokens = count = 0
            for batch in batches:
                x, y, mask = train_sft.collate(batch)
                microbatches.append((x, y, mask))
                train_tokens += sum(len(example["input_ids"]) - 1 for example in batch)
                assistant_tokens += sum(sum(example["loss_mask"][1:]) for example in batch)
                count += len(batch)
            train_sft.run_optimizer_step(
                model, optimizer, scaler, microbatches,
                grad_clip=1.0, device=torch.device("cpu"), dtype=torch.float32,
            )
            counters["train_tokens"] += train_tokens
            counters["assistant_tokens"] += assistant_tokens
            counters["examples"] += count
            counters["train_examples"] += count

        model_a, optimizer_a, scaler_a = begin(3)
        loader_a = train_sft.ShuffleLoader(examples, 2, args.seed)
        counters_a = make_counters(train_tokens=0, assistant_tokens=0, examples=0)
        for step_index in range(2):
            run_step(model_a, optimizer_a, scaler_a, loader_a, step_index, counters_a)
        schedule = make_schedule(
            args, step=2,
            train_tokens=counters_a["train_tokens"],
            assistant_tokens=counters_a["assistant_tokens"],
            examples=counters_a["examples"],
            val_loss=1.5,
            train_split_examples=len(examples),
        )
        torch_rng_a = torch.get_rng_state().clone()
        python_rng_a = random.getstate()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last_state.pt"
            train_sft.save_full_state(
                path, model_a, optimizer_a, scaler_a,
                step=2, schedule=schedule, args=args,
                loader_state=loader_a.state_dict(), counters=counters_a,
                val_loss=1.5, best_val_loss=1.5,
            )
            model_b, optimizer_b, scaler_b = begin(9)
            loader_b = train_sft.ShuffleLoader(examples, 2, args.seed)
            restored = train_sft.restore_full_state(
                path, model_b, optimizer_b, scaler_b,
                args=args,
                base_checkpoint_sha256="a" * 64,
                dataset_manifest_sha256="b" * 64,
                max_steps=args.max_steps,
                tokenizer_sha256="c" * 64,
                dtype=torch.float32,
                device=torch.device("cpu"),
                backends=backend_record(),
                inherited_training_tokens=49_999_872_000,
            )
            loader_b.load_state_dict(restored["loader"])
        self.assertEqual(restored["step"], 2)
        self.assertEqual(restored["counters"], counters_a)
        self.assertEqual(loader_b.state_dict(), loader_a.state_dict())
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_rng_a))
        self.assertEqual(random.getstate(), python_rng_a)

        torch_state = torch.get_rng_state().clone()
        python_state = random.getstate()
        expected_draw = (torch.rand(3), random.random())
        torch.set_rng_state(torch_state)
        random.setstate(python_state)
        actual_draw = (torch.rand(3), random.random())
        torch.testing.assert_close(expected_draw[0], actual_draw[0])
        self.assertEqual(expected_draw[1], actual_draw[1])

        counters_b = copy.deepcopy(restored["counters"])
        for step_index in range(2, 4):
            run_step(model_a, optimizer_a, scaler_a, loader_a, step_index, counters_a)
            run_step(model_b, optimizer_b, scaler_b, loader_b, step_index, counters_b)
            for name, parameter in model_a.named_parameters():
                torch.testing.assert_close(
                    parameter, dict(model_b.named_parameters())[name],
                    rtol=1e-6, atol=1e-7,
                )
            self.assertEqual(loader_a.state_dict(), loader_b.state_dict())
            self.assertEqual(counters_a, counters_b)
        self.assertEqual(loader_a.state_dict(), {"epoch": 0, "cursor": 8})

    def test_base_weights_ignore_optimizer_and_rng(self):
        from model import MiniPLEConfig

        base_model = tiny_model(seed=4)
        base_state = {
            "model": base_model.state_dict(),
            "model_config": asdict(base_model.cfg),
            "optimizer": {"poison": True},
            "torch_rng": torch.get_rng_state(),
        }
        cfg = MiniPLEConfig.from_checkpoint(base_state["model_config"])
        cfg.attn_backend = "sdpa"
        cfg.loss_backend = "chunked"
        model, stripped = train_sft.load_base_model(
            base_state, cfg, torch.device("cpu"),
        )
        self.assertFalse(stripped)
        for name, parameter in base_model.named_parameters():
            torch.testing.assert_close(parameter, dict(model.named_parameters())[name])
        self.assertFalse(hasattr(model, "optimizer"))

    def test_resume_metadata_rejects_geometry_and_schedule_changes(self):
        args = fake_args(max_steps=3, micro_batch=2, grad_accum=1)
        counters = make_counters(train_tokens=40, assistant_tokens=20, examples=2)
        schedule = make_schedule(
            args, step=2, train_tokens=counters["train_tokens"],
            assistant_tokens=counters["assistant_tokens"],
            examples=counters["examples"],
        )
        cases = {
            "max_steps": 4,
            "dtype": "torch.bfloat16",
            "micro_batch": 3,
            "grad_accum": 2,
            "warmup_steps": 2,
            "seed": 7,
            "backends": backend_record(attn_backend="flash"),
        }
        for key, value in cases.items():
            with self.assertRaisesRegex(ValueError, key):
                train_sft.check_resume_metadata(
                    schedule,
                    base_checkpoint_sha256="a" * 64,
                    dataset_manifest_sha256="b" * 64,
                    expected={key: value},
                )

    @unittest.skipIf(_REAL_TEMPLATE is None, "frozen tokenizer is not available")
    def test_too_long_skip_counts_and_drops_rows(self):
        template, tokenizer = _REAL_TEMPLATE
        rows = [
            {"id": "short", "nl": "list files", "bash": "ls"},
            {"id": "long", "nl": "make a lot of noise",
             "bash": "echo " + "a" * 500},
        ]
        encoded, skipped = train_sft.encode_rows(
            rows, template, tokenizer, max_seq_len=32, too_long="skip",
        )
        self.assertEqual(skipped, 1)
        self.assertEqual(len(encoded), 1)
        with self.assertRaisesRegex(ValueError, "above --max-seq-len"):
            train_sft.encode_rows(
                rows, template, tokenizer, max_seq_len=32, too_long="error",
            )

    def test_eval_is_batch_size_invariant(self):
        examples = [
            hand_encoding([101, 102], [201, 202, 203]),
            hand_encoding([103], [204]),
            hand_encoding([104, 105, 106], [205, 206]),
            hand_encoding([107, 108], [207]),
        ]
        model = tiny_model().train()
        results = [
            train_sft.evaluate_dataset(
                model, examples, batch_size=batch,
                device=torch.device("cpu"), dtype=torch.float32,
            )
            for batch in (1, 2, 5)
        ]
        for result in results[1:]:
            self.assertAlmostEqual(result["ce"], results[0]["ce"], places=5)
            self.assertEqual(result["supervised_tokens"], results[0]["supervised_tokens"])
        self.assertTrue(model.training)

    def test_bf16_autocast_step_and_chunked_ce(self):
        example = hand_encoding([101, 102], [201, 202])
        x, y, mask = train_sft.collate([example])
        model = tiny_model().train()
        optimizer = tiny_optimizer(model)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        stats = train_sft.run_optimizer_step(
            model, optimizer, scaler, [(x, y, mask)],
            grad_clip=1.0, device=torch.device("cpu"), dtype=torch.bfloat16,
        )
        self.assertTrue(torch.isfinite(torch.tensor(stats["loss"])))
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))

    def test_torch_and_chunked_linear_ce_agree(self):
        from model import MiniPLE

        if not MiniPLE._torch_memory_efficient_ce_available():
            self.skipTest("torch memory-efficient linear CE is unavailable")
        example = hand_encoding([101, 102], [201, 202])
        x, y, _ = train_sft.collate([example])
        base = tiny_model()
        chunked = copy.deepcopy(base)
        chunked.cfg.loss_backend = "chunked"
        torch_ce = copy.deepcopy(base)
        torch_ce.cfg.loss_backend = "torch"
        with torch.no_grad():
            loss_chunked, _ = train_sft.masked_lm_loss(chunked, x, y)
            loss_torch, _ = train_sft.masked_lm_loss(torch_ce, x, y)
        torch.testing.assert_close(loss_chunked, loss_torch, rtol=1e-4, atol=1e-5)

    @unittest.skipUnless(
        torch is not None and torch.cuda.is_available()
        and torch.cuda.device_count() > 0 and train_sft._liger_available(),
        "Liger Kernel with a CUDA device is not available",
    )
    def test_liger_and_chunked_linear_ce_agree(self):
        example = hand_encoding([101, 102], [201, 202])
        x, y, _ = train_sft.collate([example])
        base = tiny_model()
        chunked = copy.deepcopy(base).cuda()
        chunked.cfg.loss_backend = "chunked"
        liger = copy.deepcopy(base).cuda()
        liger.cfg.loss_backend = "liger"
        x, y = x.cuda(), y.cuda()
        with torch.no_grad():
            loss_chunked, _ = train_sft.masked_lm_loss(chunked, x, y)
            loss_liger, _ = train_sft.masked_lm_loss(liger, x, y)
        torch.testing.assert_close(loss_chunked, loss_liger, rtol=1e-3, atol=1e-3)

    def test_local_attention_is_causal_and_finite(self):
        from model import MiniPLE

        cfg = copy.deepcopy(tiny_model().cfg)
        cfg.attention_pattern = "L"
        cfg.local_window = 4
        cfg.attn_backend = "sdpa"
        cfg.loss_backend = "chunked"
        model = MiniPLE(cfg).eval()
        x = torch.randint(100, 1000, (2, 12), dtype=torch.long)
        changed = x.clone()
        changed[:, -1] = 7
        with torch.no_grad():
            hidden = model._decoder(x)
            hidden_changed = model._decoder(changed)
        torch.testing.assert_close(
            hidden[:, :-1], hidden_changed[:, :-1], rtol=0.0, atol=1e-6,
        )
        example = hand_encoding([101, 102], [201, 202])
        bx, by, _ = train_sft.collate([example])
        loss, supervised = train_sft.masked_lm_loss(model, bx, by)
        self.assertGreater(supervised, 0)
        self.assertTrue(torch.isfinite(loss))

    def test_atomic_save_leaves_no_temporary_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            train_sft._atomic_save({"value": torch.tensor([1.0])}, path)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            self.assertTrue(torch.equal(payload["value"], torch.tensor([1.0])))
            self.assertFalse(path.with_name(path.name + ".tmp").exists())


def write_jsonl(path: Path, rows) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
    )


def make_tiny_base(path: Path):
    model = tiny_model(seed=5)
    torch.save({
        "model": model.state_dict(),
        "model_config": asdict(model.cfg),
        "step": 1,
        "schedule": {"total_steps": 2, "total_scheduled_tokens": 100},
        "optimizer": {"poison": True},
        "torch_rng": torch.get_rng_state(),
    }, path)


def e2e_argv(root: Path, *, max_steps: int = 0, grad_accum: int = 2,
             epochs: int = 1, lr_cycle: str = "total",
             lr_cycle_peak_decay: float = 1.0,
             eval_at_epoch_end: bool = False,
             early_stop_patience: int = 0,
             early_stop_min_delta: float = 0.0,
             warmup_steps: int = 0,
             resume: Path | None = None):
    argv = [
        "--base-checkpoint", str(root / "base.pt"),
        "--allow-unverified-base",
        "--data-dir", str(root / "data"),
        "--train-split", "train_fixture",
        "--eval-split", "dev_fixture",
        "--tokenizer", str(TOKENIZER),
        "--out-dir", str(root / "run"),
        "--micro-batch", "2",
        "--grad-accum", str(grad_accum),
        "--lr", "1e-3",
        "--muon-lr", "2e-3",
        "--warmup-steps", str(warmup_steps),
        "--max-steps", str(max_steps),
        "--epochs", str(epochs),
        "--lr-cycle", lr_cycle,
        "--lr-cycle-peak-decay", str(lr_cycle_peak_decay),
        *(["--eval-at-epoch-end"] if eval_at_epoch_end else []),
        "--early-stop-patience", str(early_stop_patience),
        "--early-stop-min-delta", str(early_stop_min_delta),
        "--eval-interval", "1",
        "--save-interval", "1",
        "--log-interval", "1",
        "--eval-batch-size", "1",
        "--seed", "1337",
        "--device", "cpu",
        "--dtype", "fp32",
        "--grad-clip", "1.0",
        "--max-seq-len", "64",
        "--too-long", "skip",
        "--attn", "sdpa",
        "--loss-backend", "chunked",
    ]
    if resume is not None:
        argv.extend(["--resume", str(resume)])
    return argv


@unittest.skipIf(torch is None or _REAL_TEMPLATE is None,
                 "torch or the frozen tokenizer is not available")
class EndToEndTests(unittest.TestCase):
    def make_fixture(self, root: Path):
        data = root / "data"
        data.mkdir()
        train_rows = [
            {"id": f"train-{i}", "nl": f"list file {i}",
             "bash": f"ls file{i}.txt"}
            for i in range(5)
        ]
        eval_rows = [
            {"id": f"dev-{i}", "nl": f"show folder {i}", "bash": f"pwd {i}"}
            for i in range(2)
        ]
        write_jsonl(data / "train_fixture.jsonl", train_rows)
        write_jsonl(data / "dev_fixture.jsonl", eval_rows)
        make_tiny_base(root / "base.pt")
        return data, train_rows

    def test_tiny_main_completes_short_final_update_with_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, train_rows = self.make_fixture(root)
            argv = e2e_argv(root)
            train_sft.main(argv)

            run = root / "run"
            last = torch.load(run / "last.pt", map_location="cpu",
                              weights_only=False)
            state = torch.load(run / "last_state.pt", map_location="cpu",
                               weights_only=False)
            self.assertEqual(last["format"], train_sft.SFT_CHECKPOINT_FORMAT)
            self.assertEqual(last["step"], 2)
            self.assertEqual(state["step"], 2)
            self.assertEqual(state["loader"], {"epoch": 0, "cursor": 5})
            self.assertEqual(state["counters"]["examples"], 5)
            self.assertEqual(state["counters"]["train_examples"], 5)
            self.assertEqual(state["counters"]["epochs_completed"], 1)
            self.assertEqual(state["counters"]["repeated_examples"], 0)
            schedule = last["schedule"]
            self.assertEqual(schedule["sft_examples"], 5)
            self.assertEqual(schedule["train_split_examples"], 5)
            self.assertEqual(schedule["epochs_completed"], 1)
            self.assertEqual(schedule["repeated_examples"], 0)
            self.assertEqual(schedule["backends"]["attn_backend"], "sdpa")
            self.assertEqual(schedule["backends"]["loss_backend"], "chunked")
            self.assertIn("git", schedule["provenance"])
            self.assertIn("source_sha256", schedule["provenance"])
            self.assertIn("environment", schedule["provenance"])
            self.assertEqual(last["model_config"]["attn_backend"], "sdpa")
            self.assertEqual(last["model_config"]["loss_backend"], "chunked")
            self.assertFalse(last["model_config"]["gradient_checkpointing"])
            self.assertEqual(schedule["base_declared_total_tokens"], 100)
            self.assertEqual(schedule["base_step"], 1)

            manifest = json.loads((run / "dataset_manifest.json").read_text())
            self.assertIn("manifest_sha256", manifest)
            self.assertFalse((run / "dataset_manifest.json.prev").exists())
            config = json.loads((run / "run_config.json").read_text())
            self.assertIn("provenance", config)
            self.assertIn("backends", config)

            with self.assertRaisesRegex(ValueError, "already contains"):
                train_sft.main(argv)

    def test_tiny_main_completes_two_epochs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            train_sft.main(e2e_argv(root, epochs=2))

            state = torch.load(root / "run/last_state.pt", map_location="cpu",
                               weights_only=False)
            self.assertEqual(state["step"], 4)
            self.assertEqual(state["loader"], {"epoch": 1, "cursor": 5})
            self.assertEqual(state["counters"]["train_examples"], 10)
            self.assertEqual(state["counters"]["epochs_completed"], 2)
            self.assertEqual(state["counters"]["repeated_examples"], 5)
            schedule = state["schedule"]
            self.assertEqual(schedule["requested_epochs"], 2)
            self.assertEqual(schedule["repeated_examples"], 5)
            self.assertEqual(schedule["epochs_completed"], 2)
            self.assertFalse(schedule["early_stopped"])

    def test_resume_across_epoch_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            argv = e2e_argv(root, epochs=2)
            run = root / "run"
            real_step = train_sft.run_optimizer_step
            calls = {"n": 0}

            def crash_third(*args, **kwargs):
                calls["n"] += 1
                if calls["n"] == 3:
                    raise RuntimeError("injected across-epoch interruption")
                return real_step(*args, **kwargs)

            with patch.object(train_sft, "run_optimizer_step",
                              side_effect=crash_third):
                with self.assertRaisesRegex(RuntimeError, "across-epoch"):
                    train_sft.main(argv)

            first = torch.load(run / "last_state.pt", map_location="cpu",
                               weights_only=False)
            self.assertEqual(first["step"], 2)
            self.assertEqual(first["loader"], {"epoch": 0, "cursor": 5})
            self.assertEqual(first["counters"]["epochs_completed"], 1)

            train_sft.main(e2e_argv(root, epochs=2, resume=run / "last_state.pt"))
            state = torch.load(run / "last_state.pt", map_location="cpu",
                               weights_only=False)
            self.assertEqual(state["step"], 4)
            self.assertEqual(state["loader"], {"epoch": 1, "cursor": 5})
            self.assertEqual(state["counters"]["train_examples"], 10)
            self.assertEqual(state["counters"]["epochs_completed"], 2)
            self.assertEqual(state["counters"]["repeated_examples"], 5)

    def test_tiny_main_early_stops_on_dev_ce(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            calls = {"n": 0}

            def fake_eval(*args, **kwargs):
                calls["n"] += 1
                ce = 1.0 if calls["n"] == 1 else 1.1
                return {
                    "ce": ce,
                    "perplexity": ce,
                    "supervised_tokens": 10,
                    "nonpadding_input_tokens": 20,
                    "examples": 2,
                    "unit": "test",
                }

            with patch.object(train_sft, "evaluate_dataset", side_effect=fake_eval):
                train_sft.main(
                    e2e_argv(root, max_steps=4, early_stop_patience=1)
                )

            state = torch.load(root / "run/last_state.pt", map_location="cpu",
                               weights_only=False)
            self.assertEqual(calls["n"], 2)
            self.assertEqual(state["step"], 2)
            schedule = state["schedule"]
            self.assertTrue(schedule["early_stopped"])
            self.assertEqual(schedule["stop_step"], 2)
            self.assertEqual(schedule["best_step"], 1)
            self.assertEqual(schedule["early_stop_patience"], 1)

    def test_repeated_examples_are_updated_before_epoch_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            run = root / "run"
            real_step = train_sft.run_optimizer_step
            calls = {"n": 0}

            def crash_fourth(*args, **kwargs):
                calls["n"] += 1
                if calls["n"] == 4:
                    raise RuntimeError("injected mid-epoch interruption")
                return real_step(*args, **kwargs)

            with patch.object(train_sft, "run_optimizer_step",
                              side_effect=crash_fourth):
                with self.assertRaisesRegex(RuntimeError, "mid-epoch"):
                    train_sft.main(e2e_argv(root, epochs=2))

            state = torch.load(run / "last_state.pt", map_location="cpu",
                               weights_only=False)
            self.assertEqual(state["step"], 3)
            self.assertEqual(state["counters"]["train_examples"], 9)
            self.assertEqual(state["counters"]["repeated_examples"], 4)
            self.assertEqual(state["counters"]["epochs_completed"], 1)

    def test_resume_preserves_bad_evals_and_best_step(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            run = root / "run"
            real_step = train_sft.run_optimizer_step
            calls = {"n": 0, "eval": 0}

            def crash_third(*args, **kwargs):
                calls["n"] += 1
                if calls["n"] == 3:
                    raise RuntimeError("injected resume interruption")
                return real_step(*args, **kwargs)

            def fake_eval(*args, **kwargs):
                index = calls["eval"]
                calls["eval"] += 1
                ce = [1.0, 1.1, 1.2, 1.3][index]
                return {
                    "ce": ce,
                    "perplexity": ce,
                    "supervised_tokens": 10,
                    "nonpadding_input_tokens": 20,
                    "examples": 2,
                    "unit": "test",
                }

            argv = e2e_argv(root, epochs=2, early_stop_patience=2)
            with patch.object(train_sft, "run_optimizer_step",
                              side_effect=crash_third), \
                    patch.object(train_sft, "evaluate_dataset",
                                 side_effect=fake_eval):
                with self.assertRaisesRegex(RuntimeError, "resume interruption"):
                    train_sft.main(argv)

            first = torch.load(run / "last_state.pt", map_location="cpu",
                               weights_only=False)
            self.assertEqual(first["step"], 2)
            self.assertEqual(first["bad_evals"], 1)
            self.assertEqual(first["best_step"], 1)

            with patch.object(train_sft, "evaluate_dataset", side_effect=fake_eval):
                train_sft.main(e2e_argv(
                    root, epochs=2, early_stop_patience=2,
                    resume=run / "last_state.pt",
                ))

            state = torch.load(run / "last_state.pt", map_location="cpu",
                               weights_only=False)
            self.assertEqual(state["step"], 3)
            self.assertEqual(state["bad_evals"], 2)
            self.assertTrue(state["early_stopped"])
            self.assertEqual(state["schedule"]["stop_step"], 3)
            self.assertEqual(state["schedule"]["best_step"], 1)

    def test_early_stop_at_budget_is_not_marked_early(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            calls = {"n": 0}

            def fake_eval(*args, **kwargs):
                calls["n"] += 1
                ce = 1.0 if calls["n"] == 1 else 1.1
                return {
                    "ce": ce,
                    "perplexity": ce,
                    "supervised_tokens": 10,
                    "nonpadding_input_tokens": 20,
                    "examples": 2,
                    "unit": "test",
                }

            with patch.object(train_sft, "evaluate_dataset", side_effect=fake_eval):
                train_sft.main(
                    e2e_argv(root, max_steps=2, early_stop_patience=1)
                )

            state = torch.load(root / "run/last_state.pt", map_location="cpu",
                               weights_only=False)
            self.assertEqual(calls["n"], 2)
            self.assertFalse(state["early_stopped"])
            self.assertFalse(state["schedule"]["early_stopped"])
            self.assertIsNone(state["schedule"]["stop_step"])

    def test_patience_does_not_count_before_warmup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            calls = {"n": 0}

            def fake_eval(*args, **kwargs):
                calls["n"] += 1
                ce = {1: 1.0, 2: 1.1, 3: 1.2}[calls["n"]]
                return {
                    "ce": ce,
                    "perplexity": ce,
                    "supervised_tokens": 10,
                    "nonpadding_input_tokens": 20,
                    "examples": 2,
                    "unit": "test",
                }

            with patch.object(train_sft, "evaluate_dataset", side_effect=fake_eval):
                train_sft.main(
                    e2e_argv(
                        root, max_steps=3, early_stop_patience=1,
                        warmup_steps=2,
                    )
                )

            state = torch.load(root / "run/last_state.pt", map_location="cpu",
                               weights_only=False)
            self.assertEqual(calls["n"], 3)
            self.assertEqual(state["bad_evals"], 1)
            self.assertFalse(state["early_stopped"])
            self.assertIsNone(state["schedule"]["stop_step"])

    def test_failed_resume_does_not_replace_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            argv = e2e_argv(root, max_steps=2)
            real_step = train_sft.run_optimizer_step
            calls = {"count": 0}

            def crash_second(*args, **kwargs):
                calls["count"] += 1
                if calls["count"] == 2:
                    raise RuntimeError("injected interruption")
                return real_step(*args, **kwargs)

            with patch.object(train_sft, "run_optimizer_step",
                              side_effect=crash_second):
                with self.assertRaisesRegex(RuntimeError, "injected"):
                    train_sft.main(argv)

            run = root / "run"
            state = torch.load(run / "last_state.pt", map_location="cpu",
                               weights_only=False)
            self.assertEqual(state["step"], 1)
            manifest_path = run / "dataset_manifest.json"
            sentinel = '{"sentinel": "keep me"}\n'
            manifest_path.write_text(sentinel, encoding="utf-8")

            resume_argv = e2e_argv(
                root, max_steps=2, grad_accum=1,
                resume=run / "last_state.pt",
            )
            with self.assertRaisesRegex(ValueError, "grad_accum"):
                train_sft.main(resume_argv)
            self.assertEqual(manifest_path.read_text(encoding="utf-8"), sentinel)
            self.assertFalse((run / "dataset_manifest.json.prev").exists())


class AuditSplitGuardTests(unittest.TestCase):
    def test_split_name_strips_path_and_suffix(self):
        self.assertEqual(train_sft.split_name("./test_alfa.jsonl"), "test_alfa")
        self.assertEqual(train_sft.split_name("data/train_curated"), "train_curated")

    def test_validate_args_rejects_test_split_path_alias(self):
        args = fake_args(train_split="./test_alfa.jsonl")
        with self.assertRaisesRegex(ValueError, "test split"):
            train_sft._validate_args(args)

    def test_published_split_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train_curated.jsonl"
            path.write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash"):
                train_sft.verify_split_hash(path, "train_curated")


if __name__ == "__main__":
    unittest.main()
