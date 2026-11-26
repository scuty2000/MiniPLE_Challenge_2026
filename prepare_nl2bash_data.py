#!/usr/bin/env python3
"""Build the reproducible NL2Bash / InterCode-ALFA data pipeline.

Examples:
    python prepare_nl2bash_data.py download
    python prepare_nl2bash_data.py build
    python prepare_nl2bash_data.py analyze
    python prepare_nl2bash_data.py all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from data_pipeline.analysis import build_analysis
from data_pipeline.sources import download_sources
from data_pipeline.splits import PipelineConfig, build_dataset

ROOT = Path(__file__).resolve().parent


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=ROOT / "data" / "nl2bash" / "raw",
        help="directory containing pinned raw downloads",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "nl2bash" / "processed",
        help="directory for generated JSONL splits",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=ROOT / "docs" / "data" / "nl2bash",
        help="directory for committed analysis reports",
    )
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--prompt-threshold", type=float, default=0.80)
    parser.add_argument("--command-threshold", type=float, default=0.90)
    parser.add_argument("--min-length-ratio", type=float, default=0.70)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument(
        "--instruction",
        default="Write a bash command for: ",
        help="fixed instruction prefix used by the chat template",
    )


def _add_build_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--utility-cap", type=int, default=2000)
    parser.add_argument("--max-command-chars", type=int, default=None)
    parser.add_argument("--max-prompt-chars", type=int, default=None)


def _config(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(
        seed=args.seed,
        prompt_threshold=args.prompt_threshold,
        command_threshold=args.command_threshold,
        min_length_ratio=args.min_length_ratio,
        utility_cap=args.utility_cap,
        max_command_chars=args.max_command_chars,
        max_prompt_chars=args.max_prompt_chars,
        max_seq_len=args.max_seq_len,
        instruction=args.instruction,
    )


def _download(args: argparse.Namespace) -> int:
    manifest = download_sources(args.raw_dir, nl2bash_zip=args.nl2bash_zip)
    print(f"Wrote {args.raw_dir / 'source_manifest.json'}")
    print(f"Verified {len(manifest['sources'])} source groups")
    return 0


def _build(args: argparse.Namespace) -> int:
    manifest = build_dataset(args.raw_dir, args.out_dir, config=_config(args))
    print(f"Wrote {args.out_dir / 'split_manifest.json'}")
    for name, summary in manifest["splits"].items():
        stats = summary["token_stats"]
        print(
            f"{name:24s} rows={stats['examples']:6d} "
            f"input_tokens={stats['input_tokens']:9d} "
            f"assistant_tokens={stats['assistant_tokens']:8d}"
        )
    return 0


def _analyze(args: argparse.Namespace) -> int:
    analysis = build_analysis(
        args.raw_dir,
        args.out_dir,
        args.reports_dir,
        prompt_threshold=args.prompt_threshold,
        command_threshold=args.command_threshold,
        max_seq_len=args.max_seq_len,
        instruction=args.instruction,
    )
    print(f"Wrote {args.reports_dir / 'report.md'}")
    print(f"Leakage checks: {'PASS' if analysis['leakage_pass'] else 'FAIL'}")
    if analysis["leakage_pass"]:
        return 0
    for name, count in analysis["final_leakage_checks"].items():
        if count:
            print(f"  {name}: {count}")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download", help="download and verify pinned sources")
    download.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "nl2bash" / "raw")
    download.add_argument("--nl2bash-zip", type=Path, default=None)
    download.set_defaults(func=_download)

    build = subparsers.add_parser("build", help="build splits and manifests")
    _add_common(build)
    _add_build_options(build)
    build.set_defaults(func=_build)

    analyze = subparsers.add_parser("analyze", help="write overlap, token, and mask reports")
    _add_common(analyze)
    _add_build_options(analyze)
    analyze.set_defaults(func=_analyze)

    all_cmd = subparsers.add_parser("all", help="download, build, and analyze")
    _add_common(all_cmd)
    _add_build_options(all_cmd)
    all_cmd.add_argument("--nl2bash-zip", type=Path, default=None)
    all_cmd.set_defaults(func=None)

    args = parser.parse_args(argv)
    if args.command == "all":
        rc = _download(args)
        if rc:
            return rc
        rc = _build(args)
        if rc:
            return rc
        return _analyze(args)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
