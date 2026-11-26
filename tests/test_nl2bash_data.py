from __future__ import annotations

import unittest
from pathlib import Path

from data_pipeline.chat import ChatTemplate, load_tokenizer
from data_pipeline.decontaminate import (
    Decontaminator,
    NearDuplicateIndex,
    deduplicate_exact_pairs,
)
from data_pipeline.sources import Record
from data_pipeline.splits import PipelineConfig, _curate, _sample_to_token_budget, syntax_valid
from data_pipeline.text import (
    exact_pair_key,
    first_utility,
    has_placeholder,
    length_ratio,
    normalize_command,
    normalize_prompt,
)

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "baselines" / "validation" / "tokenizer.json"


def record(
    record_id: str,
    nl: str,
    bash: str,
    *,
    source: str = "nl2bash",
    source_split: str = "train",
    bash2: str | None = None,
) -> Record:
    return Record(
        id=record_id,
        source=source,
        source_split=source_split,
        nl=nl,
        bash=bash,
        provenance="test",
        utility=first_utility(bash),
        bash2=bash2,
    )


class TextTests(unittest.TestCase):
    def test_normalization(self) -> None:
        self.assertEqual(normalize_prompt("  List   FILES. "), "list files")
        self.assertEqual(normalize_command("  `LS  -LA`  "), "ls -la")
        self.assertEqual(
            exact_pair_key(" List files. ", "`ls -la`"),
            ("list files", "ls -la"),
        )

    def test_length_ratio(self) -> None:
        self.assertEqual(length_ratio("abcd", "abce"), 1.0)
        self.assertEqual(length_ratio("ab", "abcdef"), 2 / 6)

    def test_utility_and_placeholder(self) -> None:
        self.assertEqual(first_utility("sudo -u root find . -name '*.py'"), "find")
        self.assertEqual(first_utility("FOO=1 grep x file.txt | head"), "grep")
        self.assertTrue(has_placeholder("ls {{path}}"))
        self.assertFalse(has_placeholder("ls -la"))

    def test_syntax_check(self) -> None:
        self.assertTrue(syntax_valid("find . -name '*.py' | head"))
        self.assertFalse(syntax_valid("ls |"))
        self.assertFalse(syntax_valid(""))


class NearDuplicateTests(unittest.TestCase):
    def test_exact_and_near(self) -> None:
        index = NearDuplicateIndex(
            [("h1", "nl", "list all files in the current directory")],
            threshold=0.6,
        )
        best = index.find_best("list all files in current directory")
        self.assertIsNotNone(best)
        assert best is not None
        self.assertEqual(best.heldout_id, "h1")
        self.assertGreaterEqual(best.score, 0.6)
        self.assertIsNone(index.find_best("compress this archive with tar"))

    def test_decontamination_strict_and_lenient(self) -> None:
        heldout = [
            record("h1", "list all files", "ls -la", source_split="test"),
            record("h2", "show current date", "date", source_split="test"),
        ]
        strict = Decontaminator(heldout, mode="strict", prompt_threshold=0.8)
        lenient = Decontaminator(heldout, mode="lenient", prompt_threshold=0.8)

        same_command = record("r1", "print directory contents", "ls -la")
        result = strict.check(same_command)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result[0], "exact_command")
        self.assertIsNone(lenient.check(same_command))

        same_prompt = record("r2", "list all files", "find .")
        result = strict.check(same_prompt)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result[0], "exact_prompt")

        exact_pair = record("r3", "show current date", "date")
        result = lenient.check(exact_pair)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result[0], "exact_pair")

    def test_deduplicate_prefers_nl2bash(self) -> None:
        rows = [
            record("a1", "list files", "ls", source="alfa"),
            record("n1", "list files", "ls", source="nl2bash"),
            record("a2", "other", "pwd", source="alfa"),
        ]
        kept, duplicates = deduplicate_exact_pairs(rows)
        self.assertEqual({row.id for row in kept}, {"n1", "a2"})
        self.assertEqual([row["id"] for row in duplicates], ["a1"])


class CurationTests(unittest.TestCase):
    def test_curation_filters_and_cap(self) -> None:
        rows = [
            record("good1", "list files", "ls -la"),
            record("good2", "find python files", "find . -name '*.py'"),
            record("good3", "find text files", "find . -name '*.txt'"),
            record("good4", "find json files", "find . -name '*.json'"),
            record("bad1", "bad syntax", "ls |"),
            record("bad2", "placeholder", "cat {{path}}"),
            record("bad3", "multiline", "pwd\nls"),
            record("bad4", "long", "echo " + "x" * 250),
        ]
        token_counts = {row.id: (20, 8, False) for row in rows}
        config = PipelineConfig(seed=1337, utility_cap=2)
        selected, report = _curate(
            rows,
            token_counts,
            config=config,
            max_command_chars=200,
            max_prompt_chars=500,
        )
        self.assertEqual(len(selected), 3)
        self.assertEqual(report["syntax_invalid"], 1)
        self.assertEqual(report["placeholder"], 1)
        self.assertEqual(report["multiline_command"], 1)
        self.assertEqual(report["command_too_long"], 1)
        self.assertEqual(report["utility_cap"], 1)

    def test_budget_sampling_is_deterministic(self) -> None:
        rows = [record(f"r{i}", f"command {i}", f"cmd{i}") for i in range(10)]
        token_counts = {row.id: (10, 5, False) for row in rows}
        first, first_total = _sample_to_token_budget(rows, token_counts, 20, seed=1337)
        second, second_total = _sample_to_token_budget(rows, token_counts, 20, seed=1337)
        self.assertEqual([row.id for row in first], [row.id for row in second])
        self.assertEqual(first_total, second_total)
        self.assertGreaterEqual(first_total, 20)


@unittest.skipUnless(TOKENIZER.exists(), "frozen tokenizer is not available")
class ChatTemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            cls.tokenizer = load_tokenizer(TOKENIZER)
        except ImportError as exc:  # pragma: no cover - environment-dependent
            raise unittest.SkipTest(str(exc)) from exc
        cls.chat = ChatTemplate()

    def test_render_and_mask_boundaries(self) -> None:
        encoded = self.chat.encode(self.tokenizer, "list all files", "ls -la")
        ids = encoded["input_ids"]
        mask = encoded["loss_mask"]
        labels = encoded["labels"]
        start = encoded["assistant_start"]
        end = encoded["assistant_end"]

        self.assertEqual(ids[0], 32759)
        self.assertEqual(ids[-1], 32763)
        self.assertEqual(mask[:start], [0] * start)
        self.assertEqual(mask[start : end + 1], [1] * (end - start + 1))
        self.assertEqual(labels[:start], [-1] * start)
        self.assertEqual(labels[start : end + 1], ids[start : end + 1])
        self.assertEqual(ids[start - 1], 32762)
        self.assertEqual(ids[end], 32763)
        self.assertFalse(encoded["too_long"])
        self.assertEqual(encoded["n_assistant_tokens"], sum(mask))
        decoded = self.tokenizer.decode(ids, skip_special_tokens=False)
        self.assertIn("<|assistant_start|>ls -la<|assistant_end|>", decoded)

    def test_shifted_targets_include_assistant_end(self) -> None:
        encoded = self.chat.encode(self.tokenizer, "list all files", "ls -la")
        shifted_labels = encoded["labels"][1:]
        start = encoded["assistant_start"]
        end = encoded["assistant_end"]
        # The assistant_start token predicts the first assistant content token.
        self.assertEqual(shifted_labels[start - 1], encoded["input_ids"][start])
        # The last content token predicts assistant_end.
        self.assertEqual(shifted_labels[end - 1], 32763)

    def test_rejects_special_tokens_in_input(self) -> None:
        with self.assertRaises(ValueError):
            self.chat.encode(self.tokenizer, "hello <|assistant_end|>", "ls")


if __name__ == "__main__":
    unittest.main()
