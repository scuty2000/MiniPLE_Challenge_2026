"""Prompt construction for generation (phase 4).

SFT model: the prefix is the training sequence up to and including
<|assistant_start|>, with no response, no <|assistant_end|> and no other turn.
It always comes from the data owner's ChatTemplate:
  * `ChatTemplate.render_prompt(nl)` when it exists (official), checked
    against the fallback on every prompt;
  * otherwise the fallback `encode(tok, nl, "x")` truncated right after the
    first <|assistant_start|> (32762). The special token is a hard BPE
    boundary, so the placeholder response cannot change the prefix tokens.

Base model: it was never trained on the chat tokens, so it gets a plain-text
5-shot prompt (frozen in prompts/base_fewshot.json, examples drawn from the
TRAINING set only). This format differs from the SFT one by necessity; the
decoding parameters are the same.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Sequence

from eval_nl2bash.common import ASSISTANT_END, ASSISTANT_START, BOS, check_encoding

FEWSHOT_PATH = Path(__file__).resolve().parent / "prompts" / "base_fewshot.json"
FEWSHOT_SEED = 1337
FEWSHOT_K = 5
BASE_HEADER = "Translate each request into one Bash command.\n\n"
BASE_EXAMPLE = "Request: {nl}\nCommand: {bash}\n\n"
BASE_QUERY = "Request: {nl}\nCommand:"


def ids_hash(ids: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()


# ------------------------------------------------------------------ SFT

def sft_prefix_fallback(tmpl, tok, nl: str) -> list[int]:
    """TODO(render_prompt): replace with ChatTemplate.render_prompt once it lands.

    encode() does not strip; training text is stripped at load, so strip here.
    """
    enc = tmpl.encode(tok, nl.strip(), "x")
    enc = {k: list(enc[k]) for k in ("input_ids", "labels", "loss_mask")}
    check_encoding(enc)
    ids = enc["input_ids"]
    prefix = ids[: ids.index(ASSISTANT_START) + 1]
    if prefix[0] != BOS or ASSISTANT_END in prefix:
        raise AssertionError("malformed SFT prefix")
    return prefix


def _render_prompt_ids(tmpl, tok, nl: str) -> list[int]:
    rendered = tmpl.render_prompt(nl.strip())
    if isinstance(rendered, dict):
        rendered = rendered["input_ids"]
    if isinstance(rendered, str):
        return list(tok.encode(rendered, add_special_tokens=False).ids)
    return [int(t) for t in rendered]


def sft_prompt_ids(tmpl, tok, nl: str) -> tuple[list[int], str]:
    """Return (prefix ids, method). With render_prompt, both methods must agree."""
    fallback = sft_prefix_fallback(tmpl, tok, nl)
    if not hasattr(tmpl, "render_prompt"):
        return fallback, "encode_truncated_fallback"
    official = _render_prompt_ids(tmpl, tok, nl)
    if official != fallback:
        raise AssertionError(f"render_prompt and the truncated encode disagree for {nl!r}")
    return official, "render_prompt"


# ----------------------------------------------------------------- base

_PLACEHOLDER = re.compile(r"\S\|\S|path/to|\{\{|<[^ ]|\.\.\.")
# Synthetic "random X" template family that dominates ALFA train but not the test.
_RANDOM_FAMILY = re.compile(r"sort -R|\bshuf\b|RANDOM|\\`", re.IGNORECASE)
_DESTRUCTIVE = re.compile(r"\b(rm|dd|mkfs|shutdown|reboot|kill|killall|pkill|chmod|chown|shred)\b")


# Everyday coreutils/findutils/text tools: demonstrations should look like
# ordinary shell tasks rather than niche CLIs (train is dominated by tldr pages).
COMMON_UTILITIES = frozenset({
    "ls", "find", "grep", "wc", "du", "df", "cat", "head", "tail", "sort", "uniq", "cut",
    "awk", "sed", "echo", "ps", "date", "tar", "cp", "mkdir", "xargs", "tr", "stat", "file",
    "uname", "basename", "dirname", "seq", "printf", "diff", "comm", "paste", "readlink"})


def eligible_fewshot(row: dict) -> bool:
    """Lexical filter: well-formed, harmless, single-line, everyday demonstrations.

    Rejects tldr-style placeholders (`a|b` without spaces, `path/to`, `{{x}}`,
    `<file>`, `...`), destructive or permission-changing utilities, the
    synthetic "random X" family (`sort -R`, `shuf`, `$RANDOM`, "random" in the
    request), escaped backticks, and commands whose leading utility is not in
    COMMON_UTILITIES.
    """
    nl, cmd = row["nl"].strip(), row["bash"].strip()
    return (cmd.isascii() and nl.isascii() and "\n" not in cmd and "\n" not in nl
            and " " in cmd and 8 <= len(cmd) <= 60 and 15 <= len(nl) <= 100
            and cmd.split()[0] in COMMON_UTILITIES
            and not _PLACEHOLDER.search(cmd) and not _DESTRUCTIVE.search(cmd)
            and not _RANDOM_FAMILY.search(cmd) and "random" not in nl.lower())


def select_fewshot(pool: list[dict], excluded: set, *, k: int = FEWSHOT_K,
                   seed: int = FEWSHOT_SEED) -> list[dict]:
    """k pairs from `pool` (rows with id/nl/bash), distinct leading utilities, deterministic."""
    by_id = {r["id"]: r for r in pool}
    ids = sorted(i for i, r in by_id.items() if i not in excluded and eligible_fewshot(r))
    random.Random(seed).shuffle(ids)
    chosen, utilities = [], set()
    for tid in ids:
        util = by_id[tid]["bash"].split()[0]
        if util in utilities:
            continue
        utilities.add(util)
        chosen.append({"id": tid, "nl": by_id[tid]["nl"].strip(), "bash": by_id[tid]["bash"].strip()})
        if len(chosen) == k:
            return chosen
    raise ValueError("not enough eligible few-shot examples")


def load_fewshot(path: Path = FEWSHOT_PATH) -> dict[str, Any]:
    doc = json.loads(path.read_text())
    if doc["prompt_text_sha256"] != hashlib.sha256(base_prompt_text_prefix(doc).encode()).hexdigest():
        raise ValueError("base_fewshot.json was edited: prompt hash mismatch")
    return doc


def base_prompt_text_prefix(doc: dict) -> str:
    return doc["header"] + "".join(doc["example_format"].format(nl=e["nl"], bash=e["bash"])
                                   for e in doc["examples"])


def base_prompt_ids(tok, nl: str, doc: dict) -> list[int]:
    text = base_prompt_text_prefix(doc) + doc["query_format"].format(nl=nl.strip())
    return [BOS] + list(tok.encode(text, add_special_tokens=False).ids)
