from __future__ import annotations

import hashlib
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import bashlex

from .chat import ChatTemplate, DEFAULT_INSTRUCTION, load_tokenizer
from .common import git_revision, sha256_file, utc_now, write_json, write_jsonl
from .decontaminate import Decontaminator, decontaminate, deduplicate_exact_pairs
from .eval_exclusion import (
    DEFAULT_EVAL_SPLITS_DIR,
    EvalHeldout,
    eval_heldout_records,
    eval_split_provenance,
    exclude_eval_splits,
    load_eval_split_ids,
)
from .sources import Record, load_all_sources
from .text import first_utility, has_placeholder


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    seed: int = 1337
    prompt_threshold: float = 0.80
    command_threshold: float = 0.90
    min_length_ratio: float = 0.70
    utility_cap: int = 2000
    max_command_chars: int | None = None
    max_prompt_chars: int | None = None
    max_seq_len: int = 2048
    instruction: str = DEFAULT_INSTRUCTION
    eval_splits_dir: str | None = None


def _stable_order(record: Record, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{record.id}".encode("utf-8")).hexdigest()


def _percentile(values: Sequence[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def syntax_valid(command: str) -> bool:
    if not command.strip():
        return False
    try:
        bashlex.parse(command)
    except Exception:
        return False
    return True


def token_stats(
    records: Sequence[Record],
    tokenizer: Any,
    chat: ChatTemplate,
    *,
    max_seq_len: int,
) -> dict[str, Any]:
    input_lengths: list[int] = []
    assistant_lengths: list[int] = []
    too_long = 0
    for record in records:
        n_input, n_assistant, is_too_long = chat.count(
            tokenizer, record.nl, record.bash, max_seq_len=max_seq_len
        )
        input_lengths.append(n_input)
        assistant_lengths.append(n_assistant)
        too_long += int(is_too_long)
    return {
        "examples": len(records),
        "input_tokens": sum(input_lengths),
        "assistant_tokens": sum(assistant_lengths),
        "input_mean": round(statistics.mean(input_lengths), 2) if input_lengths else 0.0,
        "input_median": statistics.median(input_lengths) if input_lengths else 0,
        "input_p95": _percentile(input_lengths, 0.95),
        "input_max": max(input_lengths) if input_lengths else 0,
        "assistant_mean": round(statistics.mean(assistant_lengths), 2) if assistant_lengths else 0.0,
        "assistant_median": statistics.median(assistant_lengths) if assistant_lengths else 0,
        "assistant_p95": _percentile(assistant_lengths, 0.95),
        "assistant_max": max(assistant_lengths) if assistant_lengths else 0,
        "too_long": too_long,
    }


def _curate(
    records: Sequence[Record],
    token_counts: dict[str, tuple[int, int, bool]],
    *,
    config: PipelineConfig,
    max_command_chars: int,
    max_prompt_chars: int,
) -> tuple[list[Record], dict[str, int]]:
    rejected: Counter[str] = Counter()
    eligible: list[Record] = []
    for record in records:
        _, _, too_long = token_counts[record.id]
        if too_long:
            rejected["too_long"] += 1
            continue
        if len(record.bash) > max_command_chars:
            rejected["command_too_long"] += 1
            continue
        if len(record.nl) > max_prompt_chars:
            rejected["prompt_too_long"] += 1
            continue
        if "\n" in record.bash or "\r" in record.bash:
            rejected["multiline_command"] += 1
            continue
        if has_placeholder(record.bash):
            rejected["placeholder"] += 1
            continue
        if not syntax_valid(record.bash):
            rejected["syntax_invalid"] += 1
            continue
        eligible.append(record)

    by_utility: dict[str, list[Record]] = defaultdict(list)
    for record in eligible:
        by_utility[record.utility or "__unknown__"].append(record)
    selected: list[Record] = []
    capped: Counter[str] = Counter()
    for utility in sorted(by_utility):
        rows = sorted(by_utility[utility], key=lambda item: _stable_order(item, config.seed))
        selected.extend(rows[: config.utility_cap])
        if len(rows) > config.utility_cap:
            capped[utility] = len(rows) - config.utility_cap
    selected.sort(key=lambda item: item.id)
    rejected["utility_cap"] = sum(capped.values())
    rejected["eligible"] = len(eligible)
    rejected["selected"] = len(selected)
    return selected, dict(sorted(rejected.items()))


def _sample_to_token_budget(
    records: Sequence[Record],
    token_counts: dict[str, tuple[int, int, bool]],
    target_assistant_tokens: int,
    *,
    seed: int,
) -> tuple[list[Record], int]:
    if target_assistant_tokens <= 0:
        return [], 0
    ordered = sorted(records, key=lambda item: _stable_order(item, seed))
    selected: list[Record] = []
    total = 0
    for record in ordered:
        assistant_tokens = token_counts[record.id][1]
        if total + assistant_tokens > target_assistant_tokens and total >= int(
            0.98 * target_assistant_tokens
        ):
            break
        selected.append(record)
        total += assistant_tokens
        if total >= target_assistant_tokens:
            break
    selected.sort(key=lambda item: item.id)
    return selected, total


def _split_summary(
    name: str,
    records: Sequence[Record],
    path: Path,
    tokenizer: Any,
    chat: ChatTemplate,
    *,
    max_seq_len: int,
) -> dict[str, Any]:
    stats = token_stats(records, tokenizer, chat, max_seq_len=max_seq_len)
    return {
        "name": name,
        "path": str(path),
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "sources": dict(sorted(Counter(record.source for record in records).items())),
        "source_splits": dict(
            sorted(Counter(f"{record.source}/{record.source_split}" for record in records).items())
        ),
        "utilities_top": dict(
            sorted(Counter(record.utility or "__unknown__" for record in records).items(), key=lambda kv: (-kv[1], kv[0]))[:25]
        ),
        "token_stats": stats,
    }


def build_dataset(
    raw_dir: str | Path,
    out_dir: str | Path,
    *,
    config: PipelineConfig = PipelineConfig(),
    tokenizer_path: str | Path = "baselines/validation/tokenizer.json",
) -> dict[str, Any]:
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(tokenizer_path)
    chat = ChatTemplate(instruction=config.instruction)

    sources = load_all_sources(raw_dir)
    nl2bash_train = sources["nl2bash_train"]
    nl2bash_dev = sources["nl2bash_dev"]
    nl2bash_test = sources["nl2bash_test"]
    alfa_train = sources["alfa_train"]
    alfa_test = sources["alfa_test"]

    # Freeze the two test sets exactly as published.
    test_alfa = sorted(alfa_test, key=lambda item: item.id)
    test_nl2bash = sorted(nl2bash_test, key=lambda item: item.id)

    eval_splits_dir = (
        Path(config.eval_splits_dir)
        if config.eval_splits_dir
        else DEFAULT_EVAL_SPLITS_DIR
    )
    if not eval_splits_dir.is_absolute():
        eval_splits_dir = Path(__file__).resolve().parents[1] / eval_splits_dir
    eval_ids = load_eval_split_ids(eval_splits_dir)
    eval_heldout = eval_heldout_records(alfa_train, eval_ids)
    eval_index = EvalHeldout(eval_heldout)

    # Dev must not overlap either test set. NL2Bash official dev is already
    # disjoint from NL2Bash test; this also removes the ALFA-test overlap.
    dev_decontaminator = Decontaminator(
        test_alfa + test_nl2bash,
        mode="strict",
        prompt_threshold=config.prompt_threshold,
        command_threshold=config.command_threshold,
        min_length_ratio=config.min_length_ratio,
    )
    dev, dev_removals = decontaminate(nl2bash_dev, dev_decontaminator)
    # Model selection must also stay away from the eval validation content.
    dev, dev_eval_removals = exclude_eval_splits(dev, eval_index, eval_ids)
    dev = sorted(dev, key=lambda item: item.id)

    heldout = dev + test_alfa + test_nl2bash
    train_raw = sorted(nl2bash_train + alfa_train, key=lambda item: item.id)
    train_rows_before_eval = len(train_raw)
    # Remove the eval ids themselves and every NL/command duplicate of them.
    train_raw, train_eval_removals = exclude_eval_splits(train_raw, eval_index, eval_ids)

    strict_decontaminator = Decontaminator(
        heldout,
        mode="strict",
        prompt_threshold=config.prompt_threshold,
        command_threshold=config.command_threshold,
        min_length_ratio=config.min_length_ratio,
    )
    lenient_decontaminator = Decontaminator(
        heldout,
        mode="lenient",
        prompt_threshold=config.prompt_threshold,
        command_threshold=config.command_threshold,
        min_length_ratio=config.min_length_ratio,
    )
    train_strict, strict_removals = decontaminate(train_raw, strict_decontaminator)
    train_lenient, lenient_removals = decontaminate(train_raw, lenient_decontaminator)
    train_strict, strict_duplicates = deduplicate_exact_pairs(train_strict)
    train_lenient, lenient_duplicates = deduplicate_exact_pairs(train_lenient)

    # Token counts are needed for curation, budget matching, and manifests.
    all_for_tokens = train_strict + dev + test_alfa + test_nl2bash
    token_counts: dict[str, tuple[int, int, bool]] = {}
    for record in all_for_tokens:
        token_counts[record.id] = chat.count(
            tokenizer, record.nl, record.bash, max_seq_len=config.max_seq_len
        )

    max_command_chars = config.max_command_chars or _percentile(
        [len(record.bash) for record in train_strict], 0.99
    )
    max_prompt_chars = config.max_prompt_chars or _percentile(
        [len(record.nl) for record in train_strict], 0.99
    )

    curated, curation_report = _curate(
        train_strict,
        token_counts,
        config=config,
        max_command_chars=max_command_chars,
        max_prompt_chars=max_prompt_chars,
    )
    curated_assistant_tokens = sum(token_counts[record.id][1] for record in curated)
    control_matched, control_tokens = _sample_to_token_budget(
        train_strict,
        token_counts,
        curated_assistant_tokens,
        seed=config.seed,
    )

    splits: dict[str, list[Record]] = {
        "test_alfa": test_alfa,
        "test_nl2bash": test_nl2bash,
        "dev": dev,
        "train_clean": train_strict,
        "train_clean_lenient": train_lenient,
        "train_curated": curated,
        "train_control_matched": control_matched,
        "train_nl2bash_only": [record for record in train_strict if record.source == "nl2bash"],
        "train_alfa_only": [record for record in train_strict if record.source == "alfa"],
    }

    paths: dict[str, Path] = {}
    summaries: dict[str, Any] = {}
    for name, records in splits.items():
        path = out_dir / f"{name}.jsonl"
        write_jsonl(path, (record.to_dict() for record in records))
        paths[name] = path
        summaries[name] = _split_summary(
            name, records, path, tokenizer, chat, max_seq_len=config.max_seq_len
        )

    manifest = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "code_revision": git_revision(Path(__file__).resolve().parents[1]),
        "config": asdict(config),
        "tokenizer": {
            "path": str(tokenizer_path),
            "sha256": sha256_file(tokenizer_path),
            "vocab_size": tokenizer.get_vocab_size(),
        },
        "raw_dir": str(raw_dir),
        "out_dir": str(out_dir),
        "splits": summaries,
        "curation": {
            "max_command_chars": max_command_chars,
            "max_prompt_chars": max_prompt_chars,
            "report": curation_report,
            "curated_assistant_tokens": curated_assistant_tokens,
            "control_matched_assistant_tokens": control_tokens,
            "control_target_assistant_tokens": curated_assistant_tokens,
            "control_delta_tokens": control_tokens - curated_assistant_tokens,
        },
        "eval_split_exclusion": {
            **eval_split_provenance(eval_ids, splits_dir=eval_splits_dir),
            "heldout_rows": len(eval_heldout),
            "train": {
                "rows_before": train_rows_before_eval,
                "removed": len(train_eval_removals),
                "kept": train_rows_before_eval - len(train_eval_removals),
                "by_reason": dict(
                    sorted(Counter(row["reason"] for row in train_eval_removals).items())
                ),
                "removals": train_eval_removals,
            },
            "dev": {
                "removed": len(dev_eval_removals),
                "by_reason": dict(
                    sorted(Counter(row["reason"] for row in dev_eval_removals).items())
                ),
                "removals": dev_eval_removals,
            },
        },
        "decontamination": {
            "dev": {
                "removed": len(dev_removals),
                "by_reason": dict(sorted(Counter(row["reason"] for row in dev_removals).items())),
                "removals": dev_removals,
            },
            "train_strict": {
                "removed": len(strict_removals),
                "by_reason": dict(sorted(Counter(row["reason"] for row in strict_removals).items())),
                "removals": strict_removals,
            },
            "train_lenient": {
                "removed": len(lenient_removals),
                "by_reason": dict(sorted(Counter(row["reason"] for row in lenient_removals).items())),
                "removals": lenient_removals,
            },
        },
        "deduplication": {
            "train_strict_removed": len(strict_duplicates),
            "train_lenient_removed": len(lenient_duplicates),
            "train_strict_duplicates": strict_duplicates,
            "train_lenient_duplicates": lenient_duplicates,
        },
        "raw_counts": {
            "nl2bash_train": len(nl2bash_train),
            "nl2bash_dev": len(nl2bash_dev),
            "nl2bash_test": len(nl2bash_test),
            "alfa_train": len(alfa_train),
            "alfa_test": len(alfa_test),
        },
    }
    write_json(out_dir / "split_manifest.json", manifest)
    return manifest
