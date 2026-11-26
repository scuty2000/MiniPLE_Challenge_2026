from __future__ import annotations

import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

from .chat import ChatTemplate, load_tokenizer
from .common import read_json, read_jsonl, sha256_file, utc_now, write_json, write_jsonl
from .decontaminate import NearDuplicateIndex
from .eval_exclusion import (
    EvalHeldout,
    eval_heldout_records,
    find_eval_leakage,
    load_eval_split_ids,
)
from .sources import Record, load_all_sources
from .text import (
    exact_pair_key,
    first_utility,
    normalize_command,
    normalize_prompt,
    token_set,
)

KEY_OVERLAP_PAIRS = [
    ("nl2bash_train", "nl2bash_dev"),
    ("nl2bash_train", "nl2bash_test"),
    ("nl2bash_train", "alfa_test"),
    ("nl2bash_dev", "alfa_test"),
    ("nl2bash_test", "alfa_test"),
    ("alfa_train", "alfa_test"),
    ("alfa_train", "nl2bash_test"),
    ("nl2bash_raw", "alfa_test"),
    ("nl2bash_raw", "alfa_train"),
    ("dev", "test_alfa"),
    ("dev", "test_nl2bash"),
    ("train_clean", "test_alfa"),
    ("train_clean", "test_nl2bash"),
    ("train_clean", "dev"),
    ("train_curated", "test_alfa"),
    ("train_curated", "test_nl2bash"),
    ("train_control_matched", "test_alfa"),
    ("train_control_matched", "test_nl2bash"),
    ("train_clean_lenient", "test_alfa"),
]


def record_from_dict(payload: dict[str, Any]) -> Record:
    return Record(
        id=payload["id"],
        source=payload["source"],
        source_split=payload["source_split"],
        nl=payload["nl"],
        bash=payload["bash"],
        provenance=payload.get("provenance", ""),
        utility=payload.get("utility") or first_utility(payload["bash"]),
        bash2=payload.get("bash2"),
        difficulty=payload.get("difficulty"),
    )


def load_split(out_dir: str | Path, name: str) -> list[Record]:
    return [record_from_dict(row) for row in read_jsonl(Path(out_dir) / f"{name}.jsonl")]


def load_raw_nl2bash(raw_dir: str | Path) -> list[Record]:
    raw_dir = Path(raw_dir)
    nl_lines = (raw_dir / "nl2bash_raw_all.nl").read_text(encoding="utf-8").splitlines()
    cm_lines = (raw_dir / "nl2bash_raw_all.cm").read_text(encoding="utf-8").splitlines()
    if len(nl_lines) != len(cm_lines):
        raise RuntimeError(
            f"Raw NL2Bash line mismatch: {len(nl_lines):,} NL vs {len(cm_lines):,} commands"
        )
    records: list[Record] = []
    for index, (nl, bash) in enumerate(zip(nl_lines, cm_lines)):
        records.append(
            Record(
                id=f"nl2bash_raw:{index:06d}",
                source="nl2bash_raw",
                source_split="raw",
                nl=nl.strip(),
                bash=bash.strip(),
                provenance="TellinaTool/nl2bash:data/bash/all.nl+all.cm",
                utility=first_utility(bash),
            )
        )
    return records


def _percentile(values: Sequence[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def _length_stats(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {"mean": 0, "median": 0, "p95": 0, "max": 0, "min": 0}
    return {
        "mean": round(statistics.mean(values), 2),
        "median": statistics.median(values),
        "p95": _percentile(values, 0.95),
        "max": max(values),
        "min": min(values),
    }


def inventory(records: Sequence[Record]) -> dict[str, Any]:
    prompts = [normalize_prompt(record.nl) for record in records]
    commands = [normalize_command(record.bash) for record in records]
    for record in records:
        if record.bash2:
            commands.append(normalize_command(record.bash2))
    pairs = {exact_pair_key(record.nl, record.bash) for record in records}
    utilities = Counter(record.utility or "__unknown__" for record in records)
    difficulty = Counter(record.difficulty for record in records if record.difficulty)
    return {
        "rows": len(records),
        "unique_prompts": len(set(prompts)),
        "unique_commands": len(set(commands)),
        "unique_pairs": len(pairs),
        "duplicate_pair_rows": len(records) - len(pairs),
        "duplicate_prompt_rows": len(records) - len(set(prompts)),
        "command_rows": len(commands),
        "duplicate_command_rows": len(commands) - len(set(commands)),
        "prompt_chars": _length_stats([len(record.nl) for record in records]),
        "command_chars": _length_stats([len(record.bash) for record in records]),
        "prompt_words": _length_stats([len(token_set(record.nl)) for record in records]),
        "command_words": _length_stats([len(token_set(record.bash)) for record in records]),
        "utilities_top": dict(sorted(utilities.items(), key=lambda kv: (-kv[1], kv[0]))[:30]),
        "difficulty": dict(sorted(difficulty.items())),
    }


class IndexCache:
    def __init__(self, groups: dict[str, Sequence[Record]]) -> None:
        self.groups = groups
        self._prompt: dict[tuple[str, float], NearDuplicateIndex] = {}
        self._command: dict[tuple[str, float], NearDuplicateIndex] = {}

    def prompt(self, name: str, threshold: float) -> NearDuplicateIndex:
        key = (name, threshold)
        if key not in self._prompt:
            self._prompt[key] = NearDuplicateIndex(
                [(record.id, "nl", record.nl) for record in self.groups[name]],
                threshold=threshold,
            )
        return self._prompt[key]

    def command(self, name: str, threshold: float) -> NearDuplicateIndex:
        key = (name, threshold)
        if key not in self._command:
            items: list[tuple[str, str, str]] = []
            for record in self.groups[name]:
                items.append((record.id, "bash", record.bash))
                if record.bash2:
                    items.append((record.id, "bash2", record.bash2))
            self._command[key] = NearDuplicateIndex(items, threshold=threshold)
        return self._command[key]


def overlap(
    left_name: str,
    right_name: str,
    groups: dict[str, Sequence[Record]],
    cache: IndexCache,
    *,
    prompt_threshold: float,
    command_threshold: float,
) -> dict[str, Any]:
    left = groups[left_name]
    right = groups[right_name]
    right_prompts: dict[str, set[str]] = {}
    right_commands: dict[str, set[str]] = {}
    right_pairs: dict[tuple[str, str], set[str]] = {}
    for record in right:
        prompt = normalize_prompt(record.nl)
        command = normalize_command(record.bash)
        right_prompts.setdefault(prompt, set()).add(record.id)
        right_commands.setdefault(command, set()).add(record.id)
        right_pairs.setdefault((prompt, command), set()).add(record.id)
        if record.bash2:
            command2 = normalize_command(record.bash2)
            right_commands.setdefault(command2, set()).add(record.id)
            right_pairs.setdefault((prompt, command2), set()).add(record.id)

    prompt_index = cache.prompt(right_name, prompt_threshold)
    command_index = cache.command(right_name, command_threshold)
    counts = Counter()
    matched_prompt_strings: set[str] = set()
    matched_command_strings: set[str] = set()
    matched_pair_strings: set[tuple[str, str]] = set()
    near_prompt_ids: set[str] = set()
    near_command_ids: set[str] = set()
    examples: list[dict[str, Any]] = []
    for record in left:
        prompt = normalize_prompt(record.nl)
        command = normalize_command(record.bash)
        prompt_ids = right_prompts.get(prompt)
        command_ids = right_commands.get(command)
        pair_ids = right_pairs.get((prompt, command))
        exact_prompt = prompt_ids is not None
        exact_command = command_ids is not None
        exact_pair = pair_ids is not None
        near_prompt = prompt_index.find_best(record.nl)
        near_command = command_index.find_best(record.bash)
        if prompt_ids:
            matched_prompt_strings.add(prompt)
        if command_ids:
            matched_command_strings.add(command)
        if pair_ids:
            matched_pair_strings.add((prompt, command))
        if near_prompt is not None:
            near_prompt_ids.add(near_prompt.heldout_id)
        if near_command is not None:
            near_command_ids.add(near_command.heldout_id)
        counts["exact_prompt"] += int(exact_prompt)
        counts["exact_command"] += int(exact_command)
        counts["exact_pair"] += int(exact_pair)
        counts["near_prompt"] += int(near_prompt is not None)
        counts["near_command"] += int(near_command is not None)
        counts["near_prompt_non_exact"] += int(near_prompt is not None and not exact_prompt)
        counts["near_command_non_exact"] += int(near_command is not None and not exact_command)
        any_overlap = exact_prompt or exact_command or near_prompt is not None or near_command is not None
        counts["any_overlap"] += int(any_overlap)
        if any_overlap and len(examples) < 8:
            examples.append(
                {
                    "id": record.id,
                    "nl": record.nl,
                    "bash": record.bash,
                    "exact_prompt": exact_prompt,
                    "exact_command": exact_command,
                    "near_prompt": near_prompt.score if near_prompt else None,
                    "near_command": near_command.score if near_command else None,
                }
            )
    return {
        "left": left_name,
        "right": right_name,
        "left_rows": len(left),
        "right_rows": len(right),
        "matched_right_prompts": len(matched_prompt_strings),
        "matched_right_commands": len(matched_command_strings),
        "matched_right_pairs": len(matched_pair_strings),
        "near_right_prompts": len(near_prompt_ids),
        "near_right_commands": len(near_command_ids),
        **dict(counts),
        "examples": examples,
    }


def official_split_audit(groups: dict[str, Sequence[Record]]) -> dict[str, Any]:
    pairs = [
        ("nl2bash_train", "nl2bash_dev"),
        ("nl2bash_train", "nl2bash_test"),
        ("nl2bash_dev", "nl2bash_test"),
    ]
    audit: dict[str, Any] = {}
    for left_name, right_name in pairs:
        left = groups[left_name]
        right = groups[right_name]
        left_prompts = {record.nl for record in left}
        right_prompts = {record.nl for record in right}
        left_commands = {record.bash for record in left}
        right_commands = {record.bash for record in right}
        left_pairs = {(record.nl, record.bash) for record in left}
        right_pairs = {(record.nl, record.bash) for record in right}
        audit[f"{left_name}__vs__{right_name}"] = {
            "raw_exact_prompts": len(left_prompts & right_prompts),
            "raw_exact_commands": len(left_commands & right_commands),
            "raw_exact_pairs": len(left_pairs & right_pairs),
        }
    return audit


def threshold_sensitivity(
    left_name: str,
    right_name: str,
    groups: dict[str, Sequence[Record]],
    *,
    thresholds: Sequence[float] = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95),
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        cache = IndexCache(groups)
        result = overlap(
            left_name,
            right_name,
            groups,
            cache,
            prompt_threshold=threshold,
            command_threshold=threshold,
        )
        rows.append(
            {
                "threshold": threshold,
                "near_prompt": result["near_prompt"],
                "near_command": result["near_command"],
                "any_overlap": result["any_overlap"],
            }
        )
    return rows


def write_plots(
    groups: dict[str, Sequence[Record]],
    out_dir: Path,
) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    # Utility distribution for the two training sources.
    utilities = ["nl2bash_train", "alfa_train"]
    top = Counter()
    for name in utilities:
        top.update(record.utility or "__unknown__" for record in groups[name])
    top_names = [name for name, _ in top.most_common(20)]
    width = 0.4
    fig, ax = plt.subplots(figsize=(11, 5))
    for offset, name in enumerate(utilities):
        counts = Counter(record.utility or "__unknown__" for record in groups[name])
        values = [counts.get(util, 0) for util in top_names]
        positions = [index + (offset - 0.5) * width for index in range(len(top_names))]
        ax.bar(positions, values, width=width, label=name)
    ax.set_xticks(range(len(top_names)))
    ax.set_xticklabels(top_names, rotation=60, ha="right")
    ax.set_ylabel("rows")
    ax.set_title("Top utilities by source")
    ax.legend()
    fig.tight_layout()
    path = plots_dir / "utility_distribution.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(str(path))

    # Command character lengths.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name in zip(axes, ("nl2bash_train", "alfa_train")):
        lengths = [len(record.bash) for record in groups[name]]
        ax.hist(lengths, bins=50, range=(0, 250))
        ax.set_title(name)
        ax.set_xlabel("command characters")
        ax.set_ylabel("rows")
    fig.tight_layout()
    path = plots_dir / "command_lengths.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(str(path))

    # Assistant token lengths for the planned arms.
    fig, ax = plt.subplots(figsize=(8, 4))
    for name in ("train_clean", "train_curated", "train_control_matched"):
        lengths = [len(token_set(record.bash)) for record in groups[name]]
        ax.hist(lengths, bins=40, alpha=0.5, label=name)
    ax.set_xlabel("command word tokens (proxy)")
    ax.set_ylabel("rows")
    ax.set_title("Planned training arms")
    ax.legend()
    fig.tight_layout()
    path = plots_dir / "training_arms.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(str(path))
    return paths


def _md_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def build_analysis(
    raw_dir: str | Path,
    out_dir: str | Path,
    reports_dir: str | Path,
    *,
    prompt_threshold: float,
    command_threshold: float,
    max_seq_len: int = 2048,
    instruction: str = "Write a bash command for: ",
) -> dict[str, Any]:
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_json(out_dir / "split_manifest.json")
    tokenizer = load_tokenizer("baselines/validation/tokenizer.json")
    chat = ChatTemplate(instruction=instruction)

    raw_sources = load_all_sources(raw_dir)
    groups: dict[str, Sequence[Record]] = {
        "nl2bash_train": raw_sources["nl2bash_train"],
        "nl2bash_dev": raw_sources["nl2bash_dev"],
        "nl2bash_test": raw_sources["nl2bash_test"],
        "alfa_train": raw_sources["alfa_train"],
        "alfa_test": raw_sources["alfa_test"],
        "nl2bash_raw": load_raw_nl2bash(raw_dir),
        "dev": load_split(out_dir, "dev"),
        "test_alfa": load_split(out_dir, "test_alfa"),
        "test_nl2bash": load_split(out_dir, "test_nl2bash"),
        "train_clean": load_split(out_dir, "train_clean"),
        "train_clean_lenient": load_split(out_dir, "train_clean_lenient"),
        "train_curated": load_split(out_dir, "train_curated"),
        "train_control_matched": load_split(out_dir, "train_control_matched"),
        "train_nl2bash_only": load_split(out_dir, "train_nl2bash_only"),
        "train_alfa_only": load_split(out_dir, "train_alfa_only"),
    }

    inventory_names = [
        "nl2bash_train",
        "nl2bash_dev",
        "nl2bash_test",
        "nl2bash_raw",
        "alfa_train",
        "alfa_test",
    ]
    inventories = {name: inventory(groups[name]) for name in inventory_names}

    eval_ids = load_eval_split_ids()
    eval_heldout = eval_heldout_records(groups["alfa_train"], eval_ids)
    eval_index = EvalHeldout(eval_heldout)
    eval_split_names = [
        "dev",
        "train_clean",
        "train_clean_lenient",
        "train_curated",
        "train_control_matched",
        "train_nl2bash_only",
        "train_alfa_only",
    ]
    eval_leaks = {
        name: find_eval_leakage(groups[name], eval_index, eval_ids)
        for name in eval_split_names
    }

    cache = IndexCache(groups)
    overlaps = {
        f"{left}__vs__{right}": overlap(
            left,
            right,
            groups,
            cache,
            prompt_threshold=prompt_threshold,
            command_threshold=command_threshold,
        )
        for left, right in KEY_OVERLAP_PAIRS
    }

    sensitivity = threshold_sensitivity("alfa_train", "alfa_test", groups)
    sensitivity_nl2bash = threshold_sensitivity("alfa_train", "nl2bash_test", groups)
    split_audit = official_split_audit(groups)

    final_checks = {
        "train_clean_vs_test_alfa": overlaps["train_clean__vs__test_alfa"]["any_overlap"],
        "train_clean_vs_test_nl2bash": overlaps["train_clean__vs__test_nl2bash"]["any_overlap"],
        "train_curated_vs_test_alfa": overlaps["train_curated__vs__test_alfa"]["any_overlap"],
        "train_curated_vs_test_nl2bash": overlaps["train_curated__vs__test_nl2bash"]["any_overlap"],
        "train_control_matched_vs_test_alfa": overlaps["train_control_matched__vs__test_alfa"][
            "any_overlap"
        ],
        "train_control_matched_vs_test_nl2bash": overlaps[
            "train_control_matched__vs__test_nl2bash"
        ]["any_overlap"],
        "dev_vs_test_alfa": overlaps["dev__vs__test_alfa"]["any_overlap"],
        "dev_vs_test_nl2bash": overlaps["dev__vs__test_nl2bash"]["any_overlap"],
        "train_clean_vs_dev": overlaps["train_clean__vs__dev"]["any_overlap"],
    }
    for name in eval_split_names:
        final_checks[f"{name}_vs_eval_val_exclude"] = len(eval_leaks[name])
    leakage_pass = all(value == 0 for value in final_checks.values())

    plot_paths = write_plots(groups, reports_dir)

    # Tokenized samples and a hand-checkable mask report.
    sample_records = [
        record
        for record in groups["train_curated"]
        if len(record.bash) <= 100 and "\n" not in record.bash
    ][:3]
    sample_rows: list[dict[str, Any]] = []
    mask_checks: list[dict[str, Any]] = []
    for record in sample_records:
        encoded = chat.encode(tokenizer, record.nl, record.bash, max_seq_len=max_seq_len)
        sample_rows.append(
            {
                "record": record.to_dict(),
                "input_ids": encoded["input_ids"],
                "labels": encoded["labels"],
                "loss_mask": encoded["loss_mask"],
                "assistant_start": encoded["assistant_start"],
                "assistant_content_end": encoded["assistant_content_end"],
                "assistant_end": encoded["assistant_end"],
                "decoded": tokenizer.decode(encoded["input_ids"], skip_special_tokens=False),
            }
        )
        start = encoded["assistant_start"]
        content_end = encoded["assistant_content_end"]
        end = encoded["assistant_end"]
        prefix_zeros = all(mask == 0 for mask in encoded["loss_mask"][:start])
        assistant_ones = all(mask == 1 for mask in encoded["loss_mask"][start : end + 1])
        labels_ignored = all(label == -1 for label in encoded["labels"][:start])
        mask_checks.append(
            {
                "id": record.id,
                "prefix_zeros": prefix_zeros,
                "assistant_ones": assistant_ones,
                "labels_ignored": labels_ignored,
                "assistant_start_id": encoded["input_ids"][start - 1],
                "first_assistant_id": encoded["input_ids"][start],
                "assistant_end_id": encoded["input_ids"][end],
                "first_target_after_assistant_start": encoded["labels"][start],
                "last_target_before_end": encoded["labels"][end],
                "content_tokens": content_end - start,
                "assistant_loss_tokens": sum(encoded["loss_mask"]),
            }
        )
    write_jsonl(reports_dir / "tokenized_samples.jsonl", sample_rows)
    write_json(reports_dir / "mask_checks.json", mask_checks)

    analysis = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "config": {
            "prompt_threshold": prompt_threshold,
            "command_threshold": command_threshold,
            "max_seq_len": max_seq_len,
            "instruction": instruction,
        },
        "manifest": manifest,
        "inventories": inventories,
        "overlaps": overlaps,
        "official_nl2bash_split_audit": split_audit,
        "threshold_sensitivity_alfa_train_vs_alfa_test": sensitivity,
        "threshold_sensitivity_alfa_train_vs_nl2bash_test": sensitivity_nl2bash,
        "final_leakage_checks": final_checks,
        "eval_leakage_checks": {
            name: {
                "hits": len(eval_leaks[name]),
                "by_reason": dict(
                    sorted(Counter(row["reason"] for row in eval_leaks[name]).items())
                ),
                "examples": eval_leaks[name][:8],
            }
            for name in eval_split_names
        },
        "leakage_pass": leakage_pass,
        "plots": plot_paths,
        "tokenized_samples": [row["record"]["id"] for row in sample_rows],
        "mask_checks": mask_checks,
    }
    write_json(reports_dir / "analysis.json", analysis)

    report = _render_report(analysis, reports_dir)
    (reports_dir / "report.md").write_text(report, encoding="utf-8")
    return analysis


def _render_report(analysis: dict[str, Any], reports_dir: Path) -> str:
    manifest = analysis["manifest"]
    inventories = analysis["inventories"]
    overlaps = analysis["overlaps"]
    checks = analysis["final_leakage_checks"]

    lines: list[str] = []
    lines.append("# NL2Bash / InterCode-ALFA data report")
    lines.append("")
    lines.append(f"Generated: `{analysis['generated_at']}`")
    lines.append("")
    lines.append(
        "This report is generated by `prepare_nl2bash_data.py`. The raw datasets are not "
        "committed; they are pinned by URL and SHA256 in the manifest and regenerated "
        "locally."
    )
    lines.append("")

    lines.append("## Source inventory")
    lines.append("")
    source_rows = []
    for name in ("nl2bash_train", "nl2bash_dev", "nl2bash_test", "nl2bash_raw", "alfa_train", "alfa_test"):
        inv = inventories[name]
        source_rows.append(
            [
                name,
                inv["rows"],
                inv["unique_prompts"],
                inv["unique_commands"],
                inv["duplicate_pair_rows"],
                inv["prompt_chars"]["p95"],
                inv["command_chars"]["p95"],
            ]
        )
    lines.append(
        _md_table(
            ["group", "rows", "unique NL", "unique cmds", "duplicate pairs", "NL p95 chars", "cmd p95 chars"],
            source_rows,
        )
    )
    lines.append("")

    lines.append("## Contamination findings")
    lines.append("")
    lines.append(
        "Exact counts are computed after Unicode/whitespace normalization. Near-duplicate "
        f"counts use prompt Jaccard >= {analysis['config']['prompt_threshold']} and "
        f"command Jaccard >= {analysis['config']['command_threshold']} with a 0.7 length guard. "
        "`left rows any` counts matching left rows; `matched right NL` and `matched right cmd` "
        "count unique right-hand prompts/commands touched; `exact ... rows` and `near ... rows` "
        "count left rows."
    )
    lines.append("")
    overlap_keys = [
        "alfa_train__vs__alfa_test",
        "alfa_train__vs__nl2bash_test",
        "nl2bash_train__vs__nl2bash_test",
        "nl2bash_raw__vs__alfa_test",
        "nl2bash_raw__vs__alfa_train",
        "nl2bash_train__vs__alfa_test",
    ]
    overlap_rows = []
    for key in overlap_keys:
        row = overlaps[key]
        overlap_rows.append(
            [
                key.replace("__vs__", " vs "),
                row["any_overlap"],
                row["matched_right_prompts"],
                row["matched_right_commands"],
                row["exact_prompt"],
                row["exact_command"],
                row["near_prompt"],
                row["near_command"],
            ]
        )
    lines.append(
        _md_table(
            [
                "pair",
                "left rows any",
                "matched right NL",
                "matched right cmd",
                "exact NL rows",
                "exact cmd rows",
                "near NL rows",
                "near cmd rows",
            ],
            overlap_rows,
        )
    )
    lines.append("")
    lines.append(
        "The important trap is that ALFA train is not command-disjoint from ALFA test, and "
        "it is heavily contaminated against the official NL2Bash test. Therefore the ALFA "
        "train pool must be decontaminated against both frozen tests before SFT."
    )
    lines.append("")
    test_overlap = overlaps["nl2bash_test__vs__alfa_test"]
    lines.append("### Frozen test-set overlap")
    lines.append("")
    lines.append(
        "The two frozen tests are kept byte-for-byte, but they are not independent. "
        f"{test_overlap['any_overlap']} NL2Bash test rows touch the ALFA test "
        f"({test_overlap['matched_right_prompts']} ALFA prompts, "
        f"{test_overlap['matched_right_commands']} ALFA commands, "
        f"{test_overlap['exact_pair']} exact pair). Report the two benchmarks separately "
        "and do not treat their scores as independent samples."
    )
    lines.append("")
    lines.append("Official NL2Bash split audit (raw strings, before normalization):")
    lines.append("")
    audit_rows = []
    for key, row in analysis["official_nl2bash_split_audit"].items():
        audit_rows.append(
            [
                key.replace("__vs__", " vs "),
                row["raw_exact_prompts"],
                row["raw_exact_commands"],
                row["raw_exact_pairs"],
            ]
        )
    lines.append(
        _md_table(
            ["official pair", "raw exact NL", "raw exact cmd", "raw exact pairs"],
            audit_rows,
        )
    )
    lines.append("")
    train_test_prompts = analysis["official_nl2bash_split_audit"][
        "nl2bash_train__vs__nl2bash_test"
    ]["raw_exact_prompts"]
    train_dev_prompts = analysis["official_nl2bash_split_audit"][
        "nl2bash_train__vs__nl2bash_dev"
    ]["raw_exact_prompts"]
    dev_test_commands = analysis["official_nl2bash_split_audit"][
        "nl2bash_dev__vs__nl2bash_test"
    ]["raw_exact_commands"]
    lines.append(
        "The official NL2Bash JSON splits are therefore not fully disjoint. The distributed "
        f"train/test split has {train_test_prompts} raw exact prompt overlaps and the train/dev "
        f"split has {train_dev_prompts}; raw exact commands and pairs are disjoint for those "
        f"two pairs, but dev/test shares {dev_test_commands} raw exact commands. No raw exact "
        "pair overlaps were found. The pipeline removes these rows from training and dev; this "
        "explains why "
        "`train_nl2bash_only` is smaller than 8,090 and why `dev` is smaller than 609."
    )
    lines.append("")

    lines.append("## Final splits")
    lines.append("")
    split_rows = []
    for name, summary in manifest["splits"].items():
        stats = summary["token_stats"]
        split_rows.append(
            [
                name,
                stats["examples"],
                stats["input_tokens"],
                stats["assistant_tokens"],
                stats["assistant_mean"],
                stats["assistant_p95"],
                stats["assistant_max"],
                stats["too_long"],
            ]
        )
    lines.append(
        _md_table(
            ["split", "rows", "input tokens", "assistant tokens", "mean asst", "p95 asst", "max asst", "too long"],
            split_rows,
        )
    )
    lines.append("")
    lines.append(
        f"`dev` retains {manifest['splits']['dev']['token_stats']['examples']} of "
        f"{manifest['raw_counts']['nl2bash_dev']} official NL2Bash dev rows; the rest are "
        "removed because they share a normalized prompt/command with a frozen test set or are "
        "near-duplicates. This keeps model selection disjoint from both tests."
    )
    lines.append("")

    lines.append("## Decontamination and deduplication")
    lines.append("")
    train_input = manifest["raw_counts"]["nl2bash_train"] + manifest["raw_counts"]["alfa_train"]
    decon_rows = []
    for name, label, raw_rows in (
        ("dev", "dev", manifest["raw_counts"]["nl2bash_dev"]),
        ("train_lenient", "train_clean_lenient", train_input),
        ("train_strict", "train_clean", train_input),
    ):
        entry = manifest["decontamination"][name]
        reasons = ", ".join(
            f"{reason}={count}" for reason, count in sorted(entry["by_reason"].items())
        )
        dedup_removed = manifest["deduplication"].get(f"{name}_removed", 0)
        kept = manifest["splits"][label]["token_stats"]["examples"]
        decon_rows.append(
            [
                label,
                raw_rows,
                entry["removed"],
                dedup_removed,
                kept,
                reasons,
            ]
        )
    lines.append(
        _md_table(
            ["pool", "input rows", "decon removed", "dedup removed", "kept", "decon reasons"],
            decon_rows,
        )
    )
    lines.append("")
    lines.append(
        "`train_clean` is the primary strict pool; `train_clean_lenient` keeps exact "
        "command-only overlaps and is retained only as a sensitivity pool. Exact-pair "
        "deduplication runs after decontamination and prefers NL2Bash rows when the same "
        "normalized pair appears in both sources."
    )
    lines.append("")

    lines.append("## Eval validation/exclusion barrier")
    lines.append("")
    eval_entry = manifest["eval_split_exclusion"]
    lines.append(
        "The SFT pools are additionally decontaminated against the frozen eval split at "
        f"`{eval_entry['splits_dir']}`: {eval_entry['val']['ids']:,} validation ids and "
        f"{eval_entry['exclude']['ids']:,} excluded ids (0-based ALFA train rows). Both "
        "the ids and all exact/char-3gram near duplicates of their NL and commands are "
        f"removed at Jaccard >= {eval_entry['thresholds']['nl_jaccard']} / "
        f"{eval_entry['thresholds']['cmd_jaccard']} (n={eval_entry['thresholds']['ngram']})."
    )
    lines.append("")
    lines.append(
        _md_table(
            ["pool", "rows before", "removed", "kept", "removal reasons"],
            [
                (
                    "train",
                    eval_entry["train"]["rows_before"],
                    eval_entry["train"]["removed"],
                    eval_entry["train"]["kept"],
                    ", ".join(
                        f"{reason}={count}"
                        for reason, count in sorted(eval_entry["train"]["by_reason"].items())
                    ),
                ),
                (
                    "dev",
                    "-",
                    eval_entry["dev"]["removed"],
                    manifest["splits"]["dev"]["token_stats"]["examples"],
                    ", ".join(
                        f"{reason}={count}"
                        for reason, count in sorted(eval_entry["dev"]["by_reason"].items())
                    )
                    or "-",
                ),
            ],
        )
    )
    lines.append("")
    eval_check_rows = [
        (name, block["hits"], "PASS" if block["hits"] == 0 else "FAIL")
        for name, block in analysis["eval_leakage_checks"].items()
    ]
    lines.append(_md_table(["generated split", "eval val/exclude hits", "result"], eval_check_rows))
    lines.append("")

    curation = manifest["curation"]
    lines.append("## Curation and matched control")
    lines.append("")
    lines.append(
        _md_table(
            ["quantity", "value"],
            [
                ("curated rows", manifest["splits"]["train_curated"]["token_stats"]["examples"]),
                ("curated assistant tokens", curation["curated_assistant_tokens"]),
                ("control rows", manifest["splits"]["train_control_matched"]["token_stats"]["examples"]),
                ("control assistant tokens", curation["control_matched_assistant_tokens"]),
                ("control delta", curation["control_delta_tokens"]),
                ("max command chars", curation["max_command_chars"]),
                ("max prompt chars", curation["max_prompt_chars"]),
                ("utility cap", manifest["config"]["utility_cap"]),
            ],
        )
    )
    lines.append("")
    lines.append("Curation rejection counts:")
    lines.append("")
    for reason, count in curation["report"].items():
        lines.append(f"- `{reason}`: {count}")
    lines.append("")

    lines.append("## Leakage checks on generated splits")
    lines.append("")
    check_rows = [[name, value, "PASS" if value == 0 else "FAIL"] for name, value in checks.items()]
    lines.append(_md_table(["check", "overlap rows", "result"], check_rows))
    lines.append("")
    lines.append(f"Overall: **{'PASS' if analysis['leakage_pass'] else 'FAIL'}**")
    lines.append("")

    lines.append("## Chat format and loss mask")
    lines.append("")
    lines.append("Canonical rendering:")
    lines.append("")
    lines.append("```text")
    lines.append(
        "<|bos|><|user_start|>"
        + analysis["config"]["instruction"]
        + "{NL}<|user_end|><|assistant_start|>{BASH}<|assistant_end|>"
    )
    lines.append("```")
    lines.append("")
    lines.append(
        "The loss mask is 0 for BOS, instruction, user text and user delimiters, and "
        "`assistant_start`; it is 1 for command tokens and `assistant_end`. Targets are "
        "shifted one position right by the SFT loader."
    )
    lines.append("")
    mask_rows = []
    for row in analysis["mask_checks"]:
        mask_rows.append(
            [
                row["id"],
                row["content_tokens"],
                row["assistant_loss_tokens"],
                row["prefix_zeros"],
                row["assistant_ones"],
                row["labels_ignored"],
            ]
        )
    lines.append(
        _md_table(
            ["sample", "content tokens", "loss tokens", "prefix zeros", "assistant ones", "labels ignored"],
            mask_rows,
        )
    )
    lines.append("")

    lines.append("## Threshold sensitivity")
    lines.append("")
    sens_rows = []
    for row in analysis["threshold_sensitivity_alfa_train_vs_alfa_test"]:
        sens_rows.append(
            [row["threshold"], row["near_prompt"], row["near_command"], row["any_overlap"]]
        )
    lines.append(
        _md_table(
            ["Jaccard threshold", "ALFA train near NL vs test", "ALFA train near cmd vs test", "any"],
            sens_rows,
        )
    )
    lines.append("")

    lines.append("## Plots and samples")
    lines.append("")
    for path in analysis["plots"]:
        relative = Path(path).relative_to(reports_dir)
        lines.append(f"- `{relative}`")
    lines.append("- `tokenized_samples.jsonl`")
    lines.append("- `mask_checks.json`")
    lines.append("")

    lines.append("## Decisions recorded")
    lines.append("")
    lines.append(
        "- Primary frozen test: InterCode-ALFA `test.csv` (300 prompts, 600 commands)."
    )
    lines.append(
        "- Secondary frozen test: official NL2Bash test (606 pairs), kept for comparability."
    )
    lines.append(
        "- Dev: official NL2Bash dev after removing overlaps with both frozen test sets."
    )
    lines.append(
        "- Primary training pool: strict decontamination against dev and both tests."
    )
    lines.append(
        "- Treatment: curated subset; control: random subset of the same clean pool matched "
        "on unmasked assistant tokens."
    )
    lines.append("")

    lines.append("## Reproduction")
    lines.append("")
    lines.append("```bash")
    lines.append("python prepare_nl2bash_data.py download --raw-dir data/nl2bash/raw")
    lines.append(
        "python prepare_nl2bash_data.py build --raw-dir data/nl2bash/raw "
        "--out-dir data/nl2bash/processed --reports-dir docs/data/nl2bash"
    )
    lines.append("```")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append(
        "- ALFA train is unverified; the syntax filter is not an execution check."
    )
    lines.append(
        "- Command-level overlap can be generic (`ls`, `grep`); strict removal is conservative "
        "and the lenient pool is retained for sensitivity analysis."
    )
    lines.append(
        "- The 50B checkpoint's pretraining data cannot be decontaminated by this pipeline; "
        "base-vs-SFT evaluation must be reported separately."
    )
    lines.append(
        "- Exact/near-duplicate detection is lexical and can miss semantic paraphrases."
    )
    lines.append("")
    return "\n".join(lines)
