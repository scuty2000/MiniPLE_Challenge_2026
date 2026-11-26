from __future__ import annotations

import re
import shlex
import unicodedata
from pathlib import Path
from typing import Iterable, Set, Tuple

_WORD_RE = re.compile(r"[a-z0-9_./:+-]+")
_PLACEHOLDER_RE = re.compile(r"\{\{.*?\}\}", re.DOTALL)
_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_EDGE_PUNCTUATION = " \t\r\n.,;:!?\"'`()[]{}"


def normalize_text(value: str) -> str:
    """Unicode-normalize and collapse whitespace without changing meaning."""

    value = unicodedata.normalize("NFKC", value or "")
    value = value.replace("\u00a0", " ").replace("\u2007", " ").replace("\u202f", " ")
    value = value.lower()
    return " ".join(value.split())


def normalize_prompt(value: str) -> str:
    return normalize_text(value).strip(_EDGE_PUNCTUATION)


def normalize_command(value: str) -> str:
    value = normalize_text(value)
    while len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'`":
        value = value[1:-1].strip()
    return value


def exact_pair_key(nl: str, bash: str) -> Tuple[str, str]:
    return normalize_prompt(nl), normalize_command(bash)


def word_tokens(value: str) -> list[str]:
    return _WORD_RE.findall(normalize_text(value))


def token_set(value: str) -> Set[str]:
    return set(word_tokens(value))


def char_ngrams(value: str, n: int = 5) -> Set[str]:
    text = normalize_text(value)
    if len(text) <= n:
        return {text} if text else set()
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    if not left_set and not right_set:
        return 1.0
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


def length_ratio(left: str | int, right: str | int) -> float:
    left_len = len(left) if isinstance(left, str) else int(left)
    right_len = len(right) if isinstance(right, str) else int(right)
    if left_len == 0 and right_len == 0:
        return 1.0
    if left_len == 0 or right_len == 0:
        return 0.0
    return min(left_len, right_len) / max(left_len, right_len)


def has_placeholder(command: str) -> bool:
    return bool(_PLACEHOLDER_RE.search(command))


def first_utility(command: str) -> str:
    """Best-effort first utility name for descriptive statistics.

    This is intentionally lightweight: it is used for imbalance analysis and
    utility caps, not for correctness or execution scoring.
    """

    segment = command.strip().replace("\r", "\n").split("\n", 1)[0]
    for separator in ("|", ";", "&&", "||"):
        segment = segment.split(separator, 1)[0]
    try:
        parts = shlex.split(segment, posix=True)
    except ValueError:
        parts = segment.split()
    wrappers = {
        "sudo",
        "env",
        "time",
        "command",
        "builtin",
        "nohup",
        "nice",
        "ionice",
        "stdbuf",
        "xargs",
    }
    option_takes_value = {
        "-u",
        "-g",
        "-h",
        "-p",
        "-C",
        "-T",
        "-r",
        "-t",
        "-n",
        "-c",
        "-I",
    }
    index = 0
    while index < len(parts):
        part = parts[index]
        if _ASSIGNMENT_RE.match(part):
            index += 1
            continue
        if part in wrappers:
            index += 1
            while index < len(parts) and parts[index].startswith("-"):
                option = parts[index]
                index += 1
                if option in option_takes_value and index < len(parts):
                    index += 1
            continue
        if part.startswith("-"):
            index += 1
            continue
        return Path(part).name
    return ""
