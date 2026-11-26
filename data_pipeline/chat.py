from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

EXPECTED_VOCAB_SIZE = 32_768
SPECIAL_TOKENS = {
    "bos": "<|bos|>",
    "user_start": "<|user_start|>",
    "user_end": "<|user_end|>",
    "assistant_start": "<|assistant_start|>",
    "assistant_end": "<|assistant_end|>",
}
EXPECTED_IDS = {
    "bos": 32759,
    "user_start": 32760,
    "user_end": 32761,
    "assistant_start": 32762,
    "assistant_end": 32763,
}
DEFAULT_INSTRUCTION = "Write a bash command for: "


def load_tokenizer(path: str | Path) -> Tokenizer:
    tokenizer = Tokenizer.from_file(str(path))
    if tokenizer.get_vocab_size() != EXPECTED_VOCAB_SIZE:
        raise RuntimeError(
            f"Expected vocab size {EXPECTED_VOCAB_SIZE:,}, got {tokenizer.get_vocab_size():,}"
        )
    for name, token in SPECIAL_TOKENS.items():
        token_id = tokenizer.token_to_id(token)
        if token_id != EXPECTED_IDS[name]:
            raise RuntimeError(
                f"Tokenizer token {token!r} has id {token_id}, expected {EXPECTED_IDS[name]}"
            )
    probe = "Hello, tokenizer! 12345 — café 🌍"
    ids = tokenizer.encode(probe, add_special_tokens=False).ids
    if tokenizer.decode(ids, skip_special_tokens=False) != probe:
        raise RuntimeError("Tokenizer byte-level round-trip check failed")
    return tokenizer


@dataclass(frozen=True, slots=True)
class ChatTemplate:
    instruction: str = DEFAULT_INSTRUCTION

    def render(self, nl: str, bash: str) -> str:
        return (
            f"{SPECIAL_TOKENS['bos']}"
            f"{SPECIAL_TOKENS['user_start']}{self.instruction}{nl}"
            f"{SPECIAL_TOKENS['user_end']}"
            f"{SPECIAL_TOKENS['assistant_start']}{bash}"
            f"{SPECIAL_TOKENS['assistant_end']}"
        )

    def render_prompt(self, nl: str) -> str:
        """Prompt prefix up to and including <|assistant_start|>.

        This is the exact prefix of `render(nl, bash)` for any non-empty
        assistant response. The evaluation pipeline encodes this string and
        cross-checks it against `encode(tok, nl, "x")` truncated after
        <|assistant_start|>.
        """
        for name, token in SPECIAL_TOKENS.items():
            if token in nl:
                raise ValueError(f"Input contains reserved special token {name}: {token!r}")
        return (
            f"{SPECIAL_TOKENS['bos']}"
            f"{SPECIAL_TOKENS['user_start']}{self.instruction}{nl}"
            f"{SPECIAL_TOKENS['user_end']}"
            f"{SPECIAL_TOKENS['assistant_start']}"
        )

    def encode(
        self,
        tokenizer: Tokenizer,
        nl: str,
        bash: str,
        *,
        max_seq_len: int = 2048,
    ) -> dict[str, Any]:
        for name, token in SPECIAL_TOKENS.items():
            if token in nl or token in bash:
                raise ValueError(f"Input contains reserved special token {name}: {token!r}")
        prefix_text = self.render_prompt(nl)
        suffix_text = SPECIAL_TOKENS["assistant_end"]
        prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False).ids
        assistant_ids = tokenizer.encode(bash, add_special_tokens=False).ids
        suffix_ids = tokenizer.encode(suffix_text, add_special_tokens=False).ids
        if not prefix_ids or prefix_ids[0] != EXPECTED_IDS["bos"]:
            raise RuntimeError("Rendered prefix does not start with BOS")
        if prefix_ids[-1] != EXPECTED_IDS["assistant_start"]:
            raise RuntimeError("Rendered prefix does not end with assistant_start")
        if suffix_ids != [EXPECTED_IDS["assistant_end"]]:
            raise RuntimeError("assistant_end is not a single token")
        if not assistant_ids:
            raise ValueError("Empty assistant response")
        input_ids = prefix_ids + assistant_ids + suffix_ids
        loss_mask = [0] * len(prefix_ids) + [1] * (len(assistant_ids) + len(suffix_ids))
        labels = [token_id if mask else -1 for token_id, mask in zip(input_ids, loss_mask)]
        return {
            "input_ids": input_ids,
            "labels": labels,
            "loss_mask": loss_mask,
            "assistant_start": len(prefix_ids),
            "assistant_content_end": len(prefix_ids) + len(assistant_ids),
            "assistant_end": len(input_ids) - 1,
            "n_input_tokens": len(input_ids),
            "n_assistant_tokens": sum(loss_mask),
            "too_long": len(input_ids) > max_seq_len,
            "text": self.render(nl, bash),
        }

    def count(
        self,
        tokenizer: Tokenizer,
        nl: str,
        bash: str,
        *,
        max_seq_len: int = 2048,
    ) -> tuple[int, int, bool]:
        encoded = self.encode(tokenizer, nl, bash, max_seq_len=max_seq_len)
        return encoded["n_input_tokens"], encoded["n_assistant_tokens"], encoded["too_long"]
