from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

from .sources import Record
from .text import (
    char_ngrams,
    exact_pair_key,
    length_ratio,
    normalize_command,
    normalize_prompt,
    token_set,
    jaccard,
)


@dataclass(frozen=True, slots=True)
class Match:
    heldout_id: str
    field: str
    score: float
    char_score: float


class NearDuplicateIndex:
    """Inverted-index near-duplicate lookup for a small held-out set."""

    def __init__(
        self,
        items: Sequence[tuple[str, str, str]],
        *,
        threshold: float,
        min_length_ratio: float = 0.7,
    ) -> None:
        # items: (heldout_id, field, text)
        self.threshold = threshold
        self.min_length_ratio = min_length_ratio
        self.rows: list[tuple[str, str, set[str], set[str], int]] = []
        for heldout_id, field, text in items:
            tokens = token_set(text)
            self.rows.append((heldout_id, field, tokens, char_ngrams(text), len(tokens)))

        document_frequency: dict[str, int] = defaultdict(int)
        for _, _, tokens, _, _ in self.rows:
            for token in tokens:
                document_frequency[token] += 1
        max_df = max(20, int(0.25 * max(1, len(self.rows))))
        self.token_index: dict[str, list[int]] = defaultdict(list)
        for index, (_, _, tokens, _, _) in enumerate(self.rows):
            for token in tokens:
                if document_frequency[token] <= max_df:
                    self.token_index[token].append(index)

    def find_best(self, text: str) -> Match | None:
        tokens = token_set(text)
        ngrams = char_ngrams(text)
        candidates: set[int] = set()
        for token in tokens:
            candidates.update(self.token_index.get(token, ()))
        # Short prompts can be near-duplicates even when every token is common.
        if not candidates and len(tokens) <= 8:
            candidates = set(range(len(self.rows)))
        best: Match | None = None
        for index in candidates:
            heldout_id, field, other_tokens, other_ngrams, _ = self.rows[index]
            if length_ratio(len(tokens), len(other_tokens)) < self.min_length_ratio:
                continue
            score = jaccard(tokens, other_tokens)
            if score < self.threshold:
                continue
            char_score = jaccard(ngrams, other_ngrams)
            if best is None or (score, char_score) > (best.score, best.char_score):
                best = Match(
                    heldout_id=heldout_id,
                    field=field,
                    score=score,
                    char_score=char_score,
                )
        return best


class Decontaminator:
    """Strict/lenient removal of training rows that overlap held-out rows."""

    def __init__(
        self,
        heldout: Sequence[Record],
        *,
        mode: str = "strict",
        prompt_threshold: float = 0.80,
        command_threshold: float = 0.90,
        min_length_ratio: float = 0.70,
    ) -> None:
        if mode not in {"strict", "lenient"}:
            raise ValueError("mode must be 'strict' or 'lenient'")
        self.mode = mode
        self.prompt_exact: dict[str, list[str]] = defaultdict(list)
        self.command_exact: dict[str, list[str]] = defaultdict(list)
        self.pair_exact: dict[tuple[str, str], list[str]] = defaultdict(list)
        for record in heldout:
            prompt_key = normalize_prompt(record.nl)
            command_key = normalize_command(record.bash)
            self.prompt_exact[prompt_key].append(record.id)
            self.command_exact[command_key].append(record.id)
            self.pair_exact[(prompt_key, command_key)].append(record.id)
            if record.bash2:
                command2_key = normalize_command(record.bash2)
                self.command_exact[command2_key].append(record.id)
                self.pair_exact[(prompt_key, command2_key)].append(record.id)
        for records in (self.prompt_exact, self.command_exact, self.pair_exact):
            for key in records:
                records[key] = sorted(set(records[key]))

        prompt_items = [(record.id, "nl", record.nl) for record in heldout]
        command_items = []
        for record in heldout:
            command_items.append((record.id, "bash", record.bash))
            if record.bash2:
                command_items.append((record.id, "bash2", record.bash2))
        self.prompt_near = NearDuplicateIndex(
            prompt_items,
            threshold=prompt_threshold,
            min_length_ratio=min_length_ratio,
        )
        self.command_near = NearDuplicateIndex(
            command_items,
            threshold=command_threshold,
            min_length_ratio=min_length_ratio,
        )

    def check(self, record: Record) -> tuple[str, dict[str, object]] | None:
        prompt_key = normalize_prompt(record.nl)
        command_key = normalize_command(record.bash)

        if self.mode == "lenient":
            pair_ids = self.pair_exact.get((prompt_key, command_key))
            if pair_ids:
                return "exact_pair", {"match_id": pair_ids[0], "field": "pair", "score": 1.0}
            near_prompt = self.prompt_near.find_best(record.nl)
            if near_prompt is not None:
                return "near_prompt", {
                    "match_id": near_prompt.heldout_id,
                    "field": near_prompt.field,
                    "score": near_prompt.score,
                    "char_score": near_prompt.char_score,
                }
            return None

        prompt_ids = self.prompt_exact.get(prompt_key)
        if prompt_ids:
            return "exact_prompt", {"match_id": prompt_ids[0], "field": "nl", "score": 1.0}
        command_ids = self.command_exact.get(command_key)
        if command_ids:
            return "exact_command", {
                "match_id": command_ids[0],
                "field": "bash",
                "score": 1.0,
            }
        near_prompt = self.prompt_near.find_best(record.nl)
        if near_prompt is not None:
            return "near_prompt", {
                "match_id": near_prompt.heldout_id,
                "field": near_prompt.field,
                "score": near_prompt.score,
                "char_score": near_prompt.char_score,
            }
        near_command = self.command_near.find_best(record.bash)
        if near_command is not None:
            return "near_command", {
                "match_id": near_command.heldout_id,
                "field": near_command.field,
                "score": near_command.score,
                "char_score": near_command.char_score,
            }
        return None


def decontaminate(
    records: Iterable[Record],
    decontaminator: Decontaminator,
) -> tuple[list[Record], list[dict[str, object]]]:
    kept: list[Record] = []
    removals: list[dict[str, object]] = []
    for record in records:
        result = decontaminator.check(record)
        if result is None:
            kept.append(record)
            continue
        reason, metadata = result
        removals.append({"id": record.id, "reason": reason, **metadata})
    return kept, removals


def deduplicate_exact_pairs(
    records: Iterable[Record],
) -> tuple[list[Record], list[dict[str, str]]]:
    """Keep one row per exact normalized (prompt, command) pair.

    NL2Bash provenance is preferred over ALFA when both describe the same pair.
    """

    priority = {"nl2bash": 0, "alfa": 1}
    ordered = sorted(records, key=lambda item: (priority.get(item.source, 9), item.id))
    seen: dict[tuple[str, str], str] = {}
    kept: list[Record] = []
    duplicates: list[dict[str, str]] = []
    for record in ordered:
        key = exact_pair_key(record.nl, record.bash)
        if key in seen:
            duplicates.append({"id": record.id, "kept_id": seen[key]})
            continue
        seen[key] = record.id
        kept.append(record)
    kept.sort(key=lambda item: item.id)
    return kept, duplicates
