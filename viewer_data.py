"""Shared, UI-safe data access for the NL2Bash visual documentation."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import streamlit as st

from data_pipeline.chat import ChatTemplate, load_tokenizer
from tokenizer_utils import NANOCHAT_TOKENIZER_REPO, NANOCHAT_TOKENIZER_REVISION

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(
    os.environ.get("NL2BASH_DATA_DIR", ROOT / "data" / "nl2bash" / "processed")
)
MANIFEST_PATH = DATA_DIR / "split_manifest.json"
ANALYSIS_PATH = Path(
    os.environ.get(
        "NL2BASH_ANALYSIS", ROOT / "docs" / "data" / "nl2bash" / "analysis.json"
    )
)
SOURCE_MANIFEST_PATH = Path(
    os.environ.get(
        "NL2BASH_SOURCE_MANIFEST",
        ROOT / "data" / "nl2bash" / "raw" / "source_manifest.json",
    )
)
TOKENIZER_PATH = Path(
    os.environ.get(
        "NL2BASH_TOKENIZER", ROOT / "baselines" / "validation" / "tokenizer.json"
    )
)
REPORTS_DIR = ROOT / "docs" / "data" / "nl2bash"


@dataclass(frozen=True)
class SplitInfo:
    name: str
    label: str
    role: str
    badge: str
    badge_color: str
    when: str
    description: str


SPLIT_INFO: dict[str, SplitInfo] = {
    "test_alfa": SplitInfo(
        name="test_alfa",
        label="Test congelato · InterCode-ALFA",
        role="test",
        badge="congelato",
        badge_color="blue",
        when="solo valutazione finale",
        description=(
            "Prompt pubblici con due comandi di riferimento verificati per prompt. "
            "Da non usare per l'addestramento né per scegliere gli iperparametri."
        ),
    ),
    "test_nl2bash": SplitInfo(
        name="test_nl2bash",
        label="Test congelato · NL2Bash ufficiale",
        role="test",
        badge="congelato",
        badge_color="blue",
        when="solo valutazione finale",
        description=(
            "Coppie del test ufficiale NL2Bash. È un secondo test congelato, "
            "ma non è indipendente da InterCode-ALFA."
        ),
    ),
    "dev": SplitInfo(
        name="dev",
        label="Sviluppo (dev)",
        role="dev",
        badge="dev",
        badge_color="orange",
        when="scelte di modello e early stopping",
        description=(
            "Coppie del dev ufficiale NL2Bash, ripulite dalle sovrapposizioni "
            "con entrambi i test. Da usare solo per le decisioni sul modello e per "
            "l'early stopping."
        ),
    ),
    "train_clean": SplitInfo(
        name="train_clean",
        label="Insieme di addestramento · rigoroso",
        role="pool",
        badge="pool",
        badge_color="gray",
        when="insieme di partenza per i due gruppi",
        description=(
            "Coppie dopo la decontaminazione rigorosa e la deduplicazione esatta. "
            "È l'insieme da cui vengono campionati i due gruppi dell'esperimento."
        ),
    ),
    "train_clean_lenient": SplitInfo(
        name="train_clean_lenient",
        label="Insieme di addestramento · permissivo",
        role="pool",
        badge="pool",
        badge_color="gray",
        when="confronto di sensibilità alla decontaminazione",
        description=(
            "Coppie con una decontaminazione più permissiva; mantiene le "
            "sovrapposizioni in cui coincide solo il comando."
        ),
    ),
    "train_curated": SplitInfo(
        name="train_curated",
        label="Gruppo sperimentale · curated",
        role="train",
        badge="sperimentale",
        badge_color="violet",
        when="addestramento del gruppo sperimentale",
        description=(
            "Coppie dopo i filtri su sintassi, placeholder, lunghezza e numero "
            "massimo di esempi per utility. È la variante sperimentale, con lo "
            "stesso budget di token della risposta del gruppo di controllo."
        ),
    ),
    "train_control_matched": SplitInfo(
        name="train_control_matched",
        label="Gruppo di controllo · control",
        role="train",
        badge="controllo",
        badge_color="green",
        when="addestramento del gruppo di controllo",
        description=(
            "Coppie campionate dall'insieme rigoroso e bilanciate allo stesso "
            "budget di token della risposta della variante sperimentale. È il "
            "gruppo di controllo dell'esperimento."
        ),
    ),
    "train_nl2bash_only": SplitInfo(
        name="train_nl2bash_only",
        label="Insieme di addestramento · solo NL2Bash",
        role="pool",
        badge="pool",
        badge_color="gray",
        when="analisi per sorgente",
        description=(
            "Coppie provenienti solo da NL2Bash, dopo la decontaminazione."
        ),
    ),
    "train_alfa_only": SplitInfo(
        name="train_alfa_only",
        label="Insieme di addestramento · solo ALFA",
        role="pool",
        badge="pool",
        badge_color="gray",
        when="analisi per sorgente",
        description=(
            "Coppie provenienti solo da ALFA train, dopo la decontaminazione."
        ),
    ),
}

SPLIT_ORDER: tuple[str, ...] = (
    "train_curated",
    "train_control_matched",
    "train_clean",
    "train_clean_lenient",
    "dev",
    "test_alfa",
    "test_nl2bash",
    "train_nl2bash_only",
    "train_alfa_only",
)

TRAIN_ARMS: tuple[str, str] = ("train_curated", "train_control_matched")

RAW_COUNT_LABELS = {
    "nl2bash_train": "NL2Bash train",
    "nl2bash_dev": "NL2Bash dev",
    "nl2bash_test": "NL2Bash test",
    "alfa_train": "ALFA train",
    "alfa_test": "ALFA test",
}

OVERLAP_LABELS = {
    "alfa_train__vs__alfa_test": "ALFA train → test ALFA",
    "alfa_train__vs__nl2bash_test": "ALFA train → test NL2Bash",
    "nl2bash_train__vs__nl2bash_test": "NL2Bash train → test NL2Bash",
    "nl2bash_test__vs__alfa_test": "test NL2Bash → test ALFA",
    "nl2bash_train__vs__nl2bash_dev": "NL2Bash train → dev NL2Bash",
    "nl2bash_raw__vs__alfa_test": "NL2Bash raw → test ALFA",
    "nl2bash_raw__vs__alfa_train": "NL2Bash raw → ALFA train",
    "nl2bash_train__vs__alfa_test": "NL2Bash train → test ALFA",
    "nl2bash_dev__vs__alfa_test": "dev NL2Bash → test ALFA",
    "dev__vs__test_alfa": "dev → test ALFA",
    "dev__vs__test_nl2bash": "dev → test NL2Bash",
    "train_clean__vs__dev": "train_clean → dev",
    "train_clean__vs__test_alfa": "train_clean → test ALFA",
    "train_clean__vs__test_nl2bash": "train_clean → test NL2Bash",
    "train_clean_lenient__vs__test_alfa": "train_clean_lenient → test ALFA",
    "train_control_matched__vs__test_alfa": "controllo → test ALFA",
    "train_control_matched__vs__test_nl2bash": "controllo → test NL2Bash",
    "train_curated__vs__test_alfa": "sperimentale → test ALFA",
    "train_curated__vs__test_nl2bash": "sperimentale → test NL2Bash",
}

DEFAULT_OVERLAP_KEYS: tuple[str, ...] = (
    "alfa_train__vs__alfa_test",
    "alfa_train__vs__nl2bash_test",
    "nl2bash_train__vs__nl2bash_test",
    "nl2bash_test__vs__alfa_test",
    "nl2bash_train__vs__nl2bash_dev",
)

LEAKAGE_LABELS = {
    "dev_vs_test_alfa": "dev → test ALFA",
    "dev_vs_test_nl2bash": "dev → test NL2Bash",
    "train_clean_vs_dev": "train_clean → dev",
    "train_clean_vs_test_alfa": "train_clean → test ALFA",
    "train_clean_vs_test_nl2bash": "train_clean → test NL2Bash",
    "train_control_matched_vs_test_alfa": "controllo → test ALFA",
    "train_control_matched_vs_test_nl2bash": "controllo → test NL2Bash",
    "train_curated_vs_test_alfa": "sperimentale → test ALFA",
    "train_curated_vs_test_nl2bash": "sperimentale → test NL2Bash",
}

CURATION_LABELS = {
    "command_too_long": "comando più lungo del limite",
    "placeholder": "placeholder non risolti",
    "prompt_too_long": "prompt più lungo del limite",
    "syntax_invalid": "comando non valido secondo bashlex",
    "utility_cap": "oltre il limite per utility",
}


@dataclass(frozen=True)
class Alignment:
    ok: bool
    reason: str
    mismatched_splits: tuple[str, ...] = ()
    analysis_generated_at: str | None = None
    manifest_generated_at: str | None = None


def format_int(value: Any) -> str:
    if value is None:
        return "n/d"
    return f"{int(value):,}".replace(",", ".")


def short_sha(value: Any, length: int = 12) -> str:
    if not value:
        return "n/d"
    return str(value)[:length]


def _file_state(path: Path) -> tuple[str, int | None, int | None]:
    """Return a cache key that changes whenever the file changes."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return str(path), None, None
    return str(path), stat.st_mtime_ns, stat.st_size


@st.cache_data(show_spinner=False)
def _read_json(
    path: str, mtime_ns: int | None, size: int | None
) -> dict[str, Any] | None:
    if mtime_ns is None:
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data(show_spinner=False)
def _read_jsonl(
    path: str, mtime_ns: int | None, size: int | None
) -> list[dict[str, Any]]:
    if mtime_ns is None:
        raise FileNotFoundError(path)
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_manifest() -> dict[str, Any]:
    manifest = _read_json(*_file_state(MANIFEST_PATH))
    if manifest is None:
        raise FileNotFoundError(MANIFEST_PATH)
    return manifest


def load_analysis() -> dict[str, Any] | None:
    return _read_json(*_file_state(ANALYSIS_PATH))


def load_source_manifest() -> dict[str, Any] | None:
    return _read_json(*_file_state(SOURCE_MANIFEST_PATH))


def load_split(name: str) -> list[dict[str, Any]]:
    manifest = load_manifest()
    summary = manifest["splits"][name]
    path = DATA_DIR / summary["file"]
    return _read_jsonl(*_file_state(path))


@st.cache_resource(show_spinner=False)
def get_tokenizer():
    return load_tokenizer(TOKENIZER_PATH)


@st.cache_resource(show_spinner=False)
def get_chat_template() -> ChatTemplate:
    return ChatTemplate()


def check_alignment(
    manifest: Mapping[str, Any] | None = None,
    analysis: Mapping[str, Any] | None = None,
) -> Alignment:
    if manifest is None and analysis is None:
        manifest = load_manifest()
        analysis = load_analysis()
    elif manifest is None:
        manifest = load_manifest()

    manifest_generated_at = None if manifest is None else manifest.get("generated_at")
    if manifest is None:
        return Alignment(False, "manifest_missing", (), None, None)
    if analysis is None:
        return Alignment(
            False, "analysis_missing", (), None, manifest_generated_at
        )

    snapshot = analysis.get("manifest", {}).get("splits", {})
    local = manifest.get("splits", {})
    analysis_generated_at = analysis.get("generated_at")
    if not snapshot:
        return Alignment(
            False,
            "analysis_snapshot_missing",
            (),
            analysis_generated_at,
            manifest_generated_at,
        )

    mismatched = tuple(
        name
        for name, summary in local.items()
        if snapshot.get(name, {}).get("sha256") != summary.get("sha256")
    )
    mismatched += tuple(name for name in snapshot if name not in local)
    if mismatched:
        return Alignment(
            False,
            "split_mismatch",
            mismatched,
            analysis_generated_at,
            manifest_generated_at,
        )
    return Alignment(
        True,
        "ok",
        (),
        analysis_generated_at,
        manifest_generated_at,
    )


def filter_rows(
    rows: Sequence[Mapping[str, Any]],
    query: str,
    sources: Sequence[str],
    utility: str,
    difficulty: str,
) -> list[Mapping[str, Any]]:
    needle = query.strip().lower()
    selected_sources = set(sources)
    result: list[Mapping[str, Any]] = []
    for row in rows:
        if selected_sources and row.get("source") not in selected_sources:
            continue
        if utility != "Tutte" and row.get("utility") != utility:
            continue
        if difficulty != "Tutte" and row.get("difficulty") != difficulty:
            continue
        if needle:
            haystack = " ".join(
                str(row.get(key, ""))
                for key in ("id", "nl", "bash", "bash2", "utility")
            ).lower()
            if needle not in haystack:
                continue
        result.append(row)
    return result


def split_summary_rows(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    splits = manifest.get("splits", {})
    names = [name for name in SPLIT_ORDER if name in splits]
    names += [name for name in splits if name not in names]
    rows: list[dict[str, Any]] = []
    for name in names:
        summary = splits[name]
        stats = summary.get("token_stats", {})
        info = SPLIT_INFO.get(name)
        rows.append(
            {
                "split": name,
                "nome": info.label if info else name,
                "ruolo": info.role if info else "",
                "esempi": format_int(stats.get("examples")),
                "token_input": format_int(stats.get("input_tokens")),
                "token_risposta": format_int(stats.get("assistant_tokens")),
                "quando_usarlo": info.when if info else "",
                "sha256": summary.get("sha256", ""),
            }
        )
    return rows


def raw_count_rows(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    counts = manifest.get("raw_counts", {})
    return [
        {"split": RAW_COUNT_LABELS.get(name, name), "esempi": format_int(value)}
        for name, value in counts.items()
    ]


def inventory_rows(analysis: Mapping[str, Any]) -> list[dict[str, Any]]:
    inventories = analysis.get("inventories", {})
    rows: list[dict[str, Any]] = []
    for name, inventory in inventories.items():
        rows.append(
            {
                "split": name,
                "esempi": format_int(inventory.get("rows")),
                "prompt_unici": format_int(inventory.get("unique_prompts")),
                "comandi_unici": format_int(inventory.get("unique_commands")),
                "coppie_uniche": format_int(inventory.get("unique_pairs")),
            }
        )
    return rows


def _overlap_label(key: str) -> str:
    if key in OVERLAP_LABELS:
        return OVERLAP_LABELS[key]
    return key.replace("__vs__", " → ").replace("__", " ")


def overlap_rows(
    analysis: Mapping[str, Any],
    keys: Sequence[str] = DEFAULT_OVERLAP_KEYS,
) -> list[dict[str, Any]]:
    overlaps = analysis.get("overlaps", {})
    rows: list[dict[str, Any]] = []
    for key in keys:
        overlap = overlaps.get(key)
        if overlap is None:
            continue
        rows.append(
            {
                "confronto": _overlap_label(key),
                "righe_sinistra": overlap.get("left_rows", 0),
                "prompt_condivisi": overlap.get("matched_right_prompts", 0),
                "comandi_condivisi": overlap.get("matched_right_commands", 0),
                "coppie_esatte": overlap.get("exact_pair", 0),
                "near_prompt": overlap.get("near_prompt", 0),
                "near_command": overlap.get("near_command", 0),
            }
        )
    return rows


def official_audit_rows(analysis: Mapping[str, Any]) -> list[dict[str, Any]]:
    audit = analysis.get("official_nl2bash_split_audit", {})
    rows: list[dict[str, Any]] = []
    for key, value in audit.items():
        rows.append(
            {
                "confronto": _overlap_label(key),
                "prompt_esatti": value.get("raw_exact_prompts", 0),
                "comandi_esatti": value.get("raw_exact_commands", 0),
                "coppie_esatte": value.get("raw_exact_pairs", 0),
            }
        )
    return rows


def threshold_rows(
    analysis: Mapping[str, Any], key: str
) -> list[dict[str, Any]]:
    return list(analysis.get(key, []))


def leakage_rows(analysis: Mapping[str, Any]) -> list[dict[str, Any]]:
    checks = analysis.get("final_leakage_checks", {})
    rows: list[dict[str, Any]] = []
    for key, value in checks.items():
        removed = int(value)
        rows.append(
            {
                "controllo": LEAKAGE_LABELS.get(key, key),
                "rimossi": removed,
                "stato": "PASS" if removed == 0 else "FAIL",
            }
        )
    return rows


def curation_rows(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    report = manifest.get("curation", {}).get("report", {})
    rows: list[dict[str, Any]] = []
    for key, label in CURATION_LABELS.items():
        if key not in report:
            continue
        rows.append(
            {
                "filtro": key,
                "esempi": report[key],
                "cosa_rimuove": label,
            }
        )
    return rows


def token_budget_rows(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    splits = manifest.get("splits", {})
    labels = {
        "train_curated": "Sperimentale",
        "train_control_matched": "Controllo",
    }
    rows: list[dict[str, Any]] = []
    for name in TRAIN_ARMS:
        summary = splits.get(name, {})
        stats = summary.get("token_stats", {})
        rows.append(
            {
                "gruppo": labels.get(name, name),
                "esempi": stats.get("examples", 0),
                "token_risposta": stats.get("assistant_tokens", 0),
            }
        )
    return rows


def decontamination_rows(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    decontamination = manifest.get("decontamination", {})
    labels = {
        "dev": "dev",
        "train_lenient": "train permissivo",
        "train_strict": "train rigoroso",
    }
    rows: list[dict[str, Any]] = []
    for key, summary in decontamination.items():
        by_reason = summary.get("by_reason", {})
        detail = ", ".join(
            f"{reason}={format_int(count)}" for reason, count in by_reason.items()
        )
        rows.append(
            {
                "pool": labels.get(key, key),
                "rimossi": format_int(summary.get("removed", 0)),
                "dettaglio": detail or "—",
            }
        )
    return rows


def hash_rows(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    splits = manifest.get("splits", {})
    names = [name for name in SPLIT_ORDER if name in splits]
    names += [name for name in splits if name not in names]
    return [
        {
            "split": name,
            "esempi": format_int(splits[name].get("token_stats", {}).get("examples")),
            "sha256": splits[name].get("sha256", ""),
            "file": splits[name].get("file", ""),
        }
        for name in names
    ]


def source_hash_rows(
    source_manifest: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    if not source_manifest:
        return []
    rows: list[dict[str, Any]] = []
    for source in source_manifest.get("sources", []):
        base = {
            "fonte": source.get("name", ""),
            "licenza": source.get("license", ""),
            "revisione": source.get("revision", ""),
        }
        files = source.get("files")
        if isinstance(files, dict):
            for filename, info in files.items():
                rows.append(
                    {
                        **base,
                        "file": filename,
                        "sha256": info.get("sha256", ""),
                        "byte": format_int(info.get("bytes")),
                    }
                )
        else:
            local_path = source.get("local_path", "")
            rows.append(
                {
                    **base,
                    "file": Path(local_path).name if local_path else "",
                    "sha256": source.get("sha256", ""),
                    "byte": format_int(source.get("bytes")),
                }
            )
    return rows


__all__ = [
    "Alignment",
    "DEFAULT_OVERLAP_KEYS",
    "MANIFEST_PATH",
    "NANOCHAT_TOKENIZER_REPO",
    "NANOCHAT_TOKENIZER_REVISION",
    "REPORTS_DIR",
    "SPLIT_INFO",
    "SPLIT_ORDER",
    "SplitInfo",
    "TRAIN_ARMS",
    "check_alignment",
    "curation_rows",
    "decontamination_rows",
    "filter_rows",
    "format_int",
    "get_chat_template",
    "get_tokenizer",
    "hash_rows",
    "inventory_rows",
    "leakage_rows",
    "load_analysis",
    "load_manifest",
    "load_source_manifest",
    "load_split",
    "official_audit_rows",
    "overlap_rows",
    "raw_count_rows",
    "short_sha",
    "source_hash_rows",
    "split_summary_rows",
    "threshold_rows",
]
