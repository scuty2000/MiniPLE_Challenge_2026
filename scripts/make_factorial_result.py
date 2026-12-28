#!/usr/bin/env python3
"""Fill templates/result.json for one post-hoc factorial arm.

    python scripts/make_factorial_result.py quality_only
    python scripts/make_factorial_result.py cap_only

Requires the completed evaluation under runs/eval_nl2bash/<arm>/.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "sft" / "factorial"
BASE_SHA = "957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898"
TOK_SHA = "78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272"
VAL_SHA = "cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8"
TARGET = 3.0082439556717873
PROJECT_TOTAL = 2.6032  # main project 1.2845 + both factorial arms, single-GPU wall-clock upper bound


def jload(path: Path):
    return json.loads(path.read_text())


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in ("quality_only", "cap_only"):
        raise SystemExit("usage: make_factorial_result.py quality_only|cap_only")
    arm = sys.argv[1]
    run = REPO / "runs" / f"sft_{arm}_full"
    ev = REPO / "runs" / "eval_nl2bash" / arm
    cfg = jload(run / "run_config.json")
    manifest = jload(run / "dataset_manifest.json")["manifest"]
    metrics_rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
    final = metrics_rows[-1]
    tmpl = jload(REPO / "templates" / "result.json")
    main_record = jload(REPO / "docs" / "sft" / "eval" / "result_curated.json")
    proxy = jload(REPO / "docs" / "sft" / "eval" / "proxy_rescore.json")["models"][arm]

    classic = jload(ev / "classic" / "classic_summary.json")["overall"]
    nl2 = jload(ev / "nl2bash" / "classic" / "classic_summary.json")["overall"]
    masked = jload(ev / "masked_loss_test.json")
    dev = jload(ev / "masked_loss_dev.json")
    nl2_ce = jload(ev / "nl2bash" / "masked_loss.json")
    tfidf = jload(ev / "icalfa" / "summary_tfidf.json")
    embed = jload(ev / "icalfa" / "summary_embed.json")
    retention = jload(ev / "retention" / "benchmarks.json")["results"]
    l2 = jload(ev / "retention" / "l2_ce.json")

    started_path = REPO / "runs" / "eval_nl2bash" / "logs" / f"{arm}_started_utc.txt"
    started = started_path.read_text().splitlines()
    resume_path = REPO / "runs" / "eval_nl2bash" / "logs" / f"{arm}_resume_started_utc.txt"
    eval_seconds = None
    if started:
        from datetime import datetime
        a = datetime.fromisoformat(started[0].replace("Z", "+00:00"))
        end_text = None
        if resume_path.exists():
            lines = [x for x in resume_path.read_text().splitlines() if x.strip()]
            end_text = lines[-2] if len(lines) >= 2 else None
        elif len(started) >= 2 and "rc=" in started[-1]:
            end_text = started[-1].split()[0]
        if end_text:
            b = datetime.fromisoformat(end_text.replace("Z", "+00:00"))
            eval_seconds = (b - a).total_seconds()

    tmpl.update({
        "status": "complete",
        "track": "E",
        "run_name": f"sft_{arm}_full",
        "hypothesis": "A post-hoc 2x2 factorial tests whether the utility cap or the remaining quality filters drive the curated-vs-control difference.",
        "code_revision_or_patch": f"training {cfg['provenance']['git']['commit']} (dirty={cfg['provenance']['git']['dirty']}); evaluation branch at the same main-revision code",
        "command": (f"PYTHON=$SFT_ENV_BIN/python GPU_ID=0 OUT_DIR=runs/sft_{arm}_full "
                    f"TRAIN_SPLIT={manifest['train_split']} EVAL_SPLIT=dev MICRO_BATCH=8 GRAD_ACCUM=4 "
                    "LR=1e-4 MUON_LR=2e-4 WARMUP_STEPS=50 MAX_STEPS=0 EVAL_INTERVAL=100 SAVE_INTERVAL=100 "
                    "LOG_INTERVAL=10 EVAL_BATCH_SIZE=8 SEED=1337 DTYPE=bf16 MAX_SEQ_LEN=2048 GRAD_CLIP=1.0 "
                    "bash scripts/train_sft.sh"),
        "seed": 1337,
        "starting_condition": "Adaptation from baselines/50b/final_l3_mix.pt; new SFT stage, fresh optimizer, not scratch.",
        "base_checkpoint_sha256": BASE_SHA,
        "inherited_training_tokens": 49_999_872_000,
        "parameters": {"unique_total_during_training": 146_496_016, "trainable": 146_496_016,
                       "active_per_token": 146_496_016, "auxiliary": 0, "deployed": 146_496_016},
    })
    tmpl["data"] = dict(main_record["data"])
    tmpl["data"].update({
        "manifest": f"runs/sft_{arm}_full/dataset_manifest.json (sha256 {cfg['dataset_manifest_sha256']})",
        "train_split": manifest["train_split"],
        "examples": manifest["train"]["examples"],
        "encoded_sequence_tokens": manifest["train"]["encoded_sequence_tokens"],
        "nonpadding_input_tokens_one_epoch": manifest["train"]["nonpadding_input_tokens"],
        "assistant_tokens_one_epoch": manifest["train"]["assistant_tokens"],
        "max_input_tokens": manifest["train"]["max_input_tokens"],
        "max_assistant_tokens": manifest["train"]["max_assistant_tokens"],
        "mixture_by_token_count": {manifest["train_split"]: {
            "examples": manifest["train"]["examples"],
            "nonpadding_input_tokens": manifest["train"]["nonpadding_input_tokens"],
            "assistant_tokens": manifest["train"]["assistant_tokens"]},
            "note": "post-hoc factorial arm; one epoch, no replay"},
        "nonpadding_token_exposures": final["sft_train_tokens"],
        "replayed_tokens": 0,
        "auxiliary_prediction_events": 0,
        "sft_unmasked_response_tokens": final["sft_assistant_tokens"],
    })
    tmpl["training"] = {
        "effective_batch_tokens": 65536,
        "context_length": 2048,
        "optimizer_and_schedule": "MuonAdamW; AdamW 1e-4, Muon 2e-4, warmup 50, linear decay; wd 0.1; clip 1.0",
        "precision": "BF16 autocast; FP32 masters",
        "eval_grid_tokens": None,
        "eval_interval_updates": 100,
        "all_attempts_gpu_hours": round(final["segment_elapsed_seconds"] / 3600 + (eval_seconds or 0) / 3600, 4),
        "optimizer_updates_unique": final["step"],
        "optimizer_updates_executed": final["step"],
        "replayed_updates": 0,
        "epochs_completed": 1,
        "repeated_examples": 0,
        "all_attempts_scope": "training + final evaluation for this arm (single-GPU wall-clock upper bound)",
    }
    tmpl["evaluation"] = {
        "final_ce": l2["loss"],
        "final_ce_name": "frozen L2 validation CE (128x2048, full vocabulary, nats)",
        "target_ce": TARGET,
        "target_reached": False,
        "target_ce_note": "3.00824 is the assignment's pretraining reference, not an SFT objective.",
        "preceding_evaluation": None,
        "qualifying_evaluation": None,
        "actual_evaluation_token_positions": [],
        "checkpoint_sha256": hashlib.sha256((run / "best_dev.pt").read_bytes()).hexdigest(),
        "benchmark_outputs": [
            "runs/eval_nl2bash/base/retention/benchmarks.json",
            f"runs/eval_nl2bash/{arm}/classic/classic_summary.json",
            f"runs/eval_nl2bash/{arm}/masked_loss_test.json",
            f"runs/eval_nl2bash/{arm}/masked_loss_dev.json",
            f"runs/eval_nl2bash/{arm}/nl2bash/masked_loss.json",
            f"runs/eval_nl2bash/{arm}/icalfa/summary_tfidf.json",
            f"runs/eval_nl2bash/{arm}/icalfa/summary_embed.json",
            f"runs/eval_nl2bash/{arm}/retention/benchmarks.json",
            f"runs/eval_nl2bash/{arm}/retention/l2_ce.json",
        ],
        "task_specific_outputs": ["docs/sft/factorial/summary.md", "docs/sft/factorial/results.json"],
        "test_set_status": "Public development benchmarks (ALFA 300, NL2Bash 606); model selection on dev.",
        "metrics": {
            "classic": {
                "alfa": {"n": 300, **{k: classic[k]["correct"] for k in ("exact_match", "template_match", "syntax_valid")}},
                "nl2bash": {"n": 606, **{k: nl2[k]["correct"] for k in ("exact_match", "template_match", "syntax_valid")}},
            },
            "masked_ce_nats": {"alfa_test": masked["ce"], "dev": dev["ce"], "nl2bash_test": nl2_ce["ce"]},
            "icalfa": {
                "tfidf": {"n_attempted": tfidf["overall"]["n_tasks"], **tfidf["overall"]["excluding_errors"],
                          "errors": tfidf["overall"]["n_benchmark_errors"]},
                "embed": {"n_attempted": embed["overall"]["n_tasks"], **embed["overall"]["excluding_errors"],
                          "errors": embed["overall"]["n_benchmark_errors"],
                          "superseded_by": "embed_proxy"},
                "embed_proxy": {
                    "role": "primary embed result (legacy block 'embed' is superseded)",
                    "backend": "ollama-truncate-proxy/1, icalfa 0.3.6, mxbai-embed-large",
                    "excluding_errors": proxy["excluding_errors"],
                    "errors_as_wrong": proxy["errors_as_wrong"],
                    "benchmark_errors": proxy["benchmark_errors"],
                    "by_difficulty_correct": proxy["by_difficulty_correct"],
                    "audit_clean": proxy["audit_clean"],
                    "source": "docs/sft/eval/proxy_rescore.json",
                },
            },
            "retention_and_l2": {
                "hellaswag_acc_norm": retention["hellaswag"]["acc_norm,none"],
                "piqa_acc": retention["piqa"]["acc,none"],
                "arc_easy_acc": retention["arc_easy"]["acc,none"],
                "arc_challenge_acc_norm": retention["arc_challenge"]["acc_norm,none"],
                "l2_ce": l2["loss"],
            },
        },
    }
    tmpl["timing"] = {
        "definition": "Active training segment plus single-GPU evaluation wall-clock; upper bound on GPU time.",
        "process_to_target_seconds": None,
        "training_start_to_target_seconds": None,
        "compile_cache_policy": "No torch.compile; SDPA; chunked CE.",
        "segments_and_interruptions": ["single training segment; no restart"],
        "preprocessing_seconds": None,
        "peak_allocated_gib": max(r.get("peak_allocated_gib", 0) for r in metrics_rows),
        "peak_reserved_gib": max(r.get("peak_reserved_gib", 0) for r in metrics_rows),
        "training_active_seconds": final["segment_elapsed_seconds"],
        "training_wall_seconds": final["segment_elapsed_seconds"],
        "evaluation_wall_seconds": eval_seconds,
        "arm_total_gpu_hours_upper_bound": round(final["segment_elapsed_seconds"] / 3600 + (eval_seconds or 0) / 3600, 4),
        "project_total_gpu_hours_upper_bound": PROJECT_TOTAL,
    }
    tmpl["environment"] = main_record["environment"]
    checks = list(main_record["correctness_checks"])
    checks.append("factorial split builder reproduces train_curated IDs and SHA256 before writing new splits")
    tmpl["correctness_checks"] = checks
    limitations = []
    for item in main_record["limitations"]:
        if item.startswith("This record describes the seed-1337 checkpoint."):
            item = ("The factorial arms use a single seed (1337); the main curated-vs-control comparison was replicated "
                    "with five seeds per arm (docs/sft/eval/seed_summary.json).")
        elif item.startswith("The legacy icalfa embed block"):
            item = ("The legacy icalfa embed block (512-token Ollama endpoint; benchmark errors curated 3, control 7, "
                    "base 3, quality-only 8, cap-only 5) is kept for history. The primary embed numbers are the "
                    "truncating-proxy re-score (metrics.icalfa.embed_proxy), with no benchmark errors for this arm.")
        elif item.startswith("Functional scores are automatic judge outputs"):
            item = ("Human calibration covers a blind 100-unit sample of curated/control ALFA predictions, not the "
                    "factorial arms; functional scores remain automatic judge outputs.")
        elif item.startswith("IFEval prompts for this checkpoint"):
            item = "IFEval was run for the base model and the two main arms only, not the factorial arms."
        limitations.append(item)
    tmpl["limitations"] = limitations + [
        "Post-hoc 2x2 factorial, not preregistered; one seed.",
        "Cap-only intentionally includes malformed commands; quality-only changes example count and length distribution.",
    ]
    tmpl["record_updates"] = [
        "Host-specific command paths replaced by $SFT_ENV_BIN; primary proxy embed block and limitations aligned with docs/sft/report.md."
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"result_{arm}.json"
    path.write_text(json.dumps(tmpl, indent=2) + "\n")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
