from __future__ import annotations

import json
import unittest
from pathlib import Path

from data_pipeline import sources
from data_pipeline.analysis import load_split
from data_pipeline.chat import ChatTemplate, load_tokenizer
from data_pipeline.decontaminate import (
    Decontaminator,
    NearDuplicateIndex,
    deduplicate_exact_pairs,
)
from data_pipeline.eval_exclusion import (
    EvalHeldout,
    EvalSplitIds,
    eval_heldout_records,
    exclude_eval_splits,
    find_eval_leakage,
    load_eval_split_ids,
)
from data_pipeline.sources import Record, load_alfa_splits
from data_pipeline.splits import PipelineConfig, _curate, _sample_to_token_budget, syntax_valid
from data_pipeline.text import (
    exact_pair_key,
    first_utility,
    has_placeholder,
    length_ratio,
    normalize_command,
    normalize_prompt,
)
from eval_nl2bash import nl2sh_data

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "baselines" / "validation" / "tokenizer.json"
RAW_ALFA = ROOT / "data" / "nl2bash" / "raw" / "alfa_train.csv"
PROCESSED = ROOT / "data" / "nl2bash" / "processed"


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


class AlfaRevisionTests(unittest.TestCase):
    def test_pinned_to_the_icalfa_0_3_6_revision(self) -> None:
        self.assertEqual(
            sources.ALFA_REVISION, "aa717c642bea32c8eca775d9a29108f405c90716"
        )
        self.assertEqual(sources.ALFA_REVISION, nl2sh_data.DATASET_REVISION)
        self.assertIn(sources.ALFA_REVISION, sources.ALFA_TRAIN_URL)
        self.assertIn(sources.ALFA_REVISION, sources.ALFA_TEST_URL)
        self.assertEqual(
            sources.ALFA_TRAIN_SHA256,
            "f45ada6ba1f0f78c26a5859e827b27c12f17dd1fb131c783dd43ebc580a3afc0",
        )
        self.assertEqual(
            sources.ALFA_TEST_SHA256,
            "69bb88d7d4b5f6c19dcbfe3cc56f7ce00f314d6759882e97ee4b637d1357df40",
        )
        # The pipeline and eval must agree on the exact 300 test rows.
        self.assertEqual(
            sources.ALFA_TEST_ROWS_SHA256, nl2sh_data.EXPECTED_TEST_ROWS_SHA256
        )


def eval_ids_fixture(val: list[int], exclude: list[int]) -> EvalSplitIds:
    return EvalSplitIds(
        val_ids=tuple(val),
        exclude_ids=tuple(exclude),
        val_sha256="val",
        exclude_sha256="exclude",
        val_bytes=0,
        exclude_bytes=0,
        revision=sources.ALFA_REVISION,
        val_seed=1337,
        n_candidates=None,
    )


class EvalSplitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.val = record(
            "alfa:train:000015",
            "delete all temporary files in the current directory",
            "find . -name '*.tmp' -delete",
            source="alfa",
            source_split="train",
        )
        self.excluded = record(
            "alfa:train:000019",
            "print the system hostname",
            "hostname",
            source="alfa",
            source_split="train",
        )
        self.ids = eval_ids_fixture([15], [19])
        self.heldout = EvalHeldout([self.val, self.excluded])

    def test_frozen_eval_ids_are_disjoint_and_complete(self) -> None:
        ids = load_eval_split_ids()
        self.assertEqual(len(ids.val_ids), 1000)
        self.assertEqual(len(ids.exclude_ids), 1849)
        self.assertEqual(len(ids.union), 2849)
        self.assertFalse(set(ids.val_ids) & set(ids.exclude_ids))
        self.assertEqual(ids.revision, sources.ALFA_REVISION)

    def test_id_exclusion_removes_alfa_rows_even_with_other_content(self) -> None:
        same_id = record(
            "alfa:train:000015",
            "something unrelated",
            "pwd",
            source="alfa",
            source_split="train",
        )
        clean = record(
            "nl2bash:train:000001",
            "compile the kernel module",
            "make -C /lib/modules",
        )
        kept, removals = exclude_eval_splits(
            [same_id, self.excluded, clean], self.heldout, self.ids
        )
        self.assertEqual([row.id for row in kept], [clean.id])
        self.assertEqual(
            {row["id"]: row["reason"] for row in removals},
            {
                "alfa:train:000015": "eval_id_val",
                "alfa:train:000019": "eval_id_exclude",
            },
        )

    def test_near_duplicate_nl_and_command_are_removed(self) -> None:
        near_prompt = record(
            "nl2bash:train:000002",
            "delete all temporary files in the current working directory",
            "rm -rf build",
        )
        near_command = record(
            "nl2bash:train:000003",
            "clean the build tree",
            "find . -name '*.tmp' -delete -print",
        )
        kept, removals = exclude_eval_splits(
            [near_prompt, near_command], self.heldout, self.ids
        )
        self.assertEqual(kept, [])
        self.assertEqual(
            {row["id"]: row["reason"] for row in removals},
            {
                near_prompt.id: "eval_near_nl",
                near_command.id: "eval_near_cmd",
            },
        )

    def test_char_ngram_index_matches_bruteforce(self) -> None:
        from data_pipeline.eval_exclusion import _CharNGramIndex
        from eval_nl2bash import leakage

        items = [
            ("h1", "nl", leakage.norm_nl("list all files in the current directory")),
            ("h2", "nl", leakage.norm_nl("delete all temporary files")),
            ("h3", "nl", leakage.norm_nl("print the system hostname")),
        ]
        index = _CharNGramIndex(items, threshold=0.7)
        for text in (
            "list every file in the current directory",
            "delete all temporary file",
            "print the host name",
            "compress this archive with tar",
        ):
            query = leakage.ngrams(leakage.norm_nl(text))
            expected = None
            for heldout_id, field, normalized in items:
                other = leakage.ngrams(normalized)
                if min(len(query), len(other)) < 0.7 * max(len(query), len(other)):
                    continue
                score = leakage.jaccard(query, other)
                if score >= 0.7 and (
                    expected is None or (score, heldout_id, field) > expected
                ):
                    expected = (score, heldout_id, field)
            found = index.find_best(leakage.norm_nl(text))
            if expected is None:
                self.assertIsNone(found, text)
            else:
                assert found is not None
                self.assertEqual((found.score, found.heldout_id, found.field), expected)

    def test_leakage_audit_returns_zero_after_exclusion(self) -> None:
        near_prompt = record(
            "nl2bash:train:000002",
            "delete all temporary files in the current working directory",
            "rm -rf build",
        )
        kept, _ = exclude_eval_splits([near_prompt], self.heldout, self.ids)
        self.assertEqual(kept, [])
        self.assertEqual(find_eval_leakage(kept, self.heldout, self.ids), [])

    @unittest.skipUnless(RAW_ALFA.exists(), "local ALFA raw data missing")
    def test_alfa_train_count_and_test_rows_match_eval(self) -> None:
        alfa = load_alfa_splits(RAW_ALFA.parent)
        self.assertEqual(len(alfa["train"]), 40639)
        payload = [
            {
                "index": index,
                "nl": row.nl,
                "bash": row.bash,
                "bash2": row.bash2,
                "difficulty": {v: int(k) for k, v in sources.DIFFICULTY_NAMES.items()}[
                    row.difficulty
                ],
            }
            for index, row in enumerate(alfa["test"])
        ]
        self.assertEqual(
            nl2sh_data.rows_sha256(payload), nl2sh_data.EXPECTED_TEST_ROWS_SHA256
        )

    @unittest.skipUnless(
        (PROCESSED / "test_alfa.jsonl").exists(), "local processed split missing"
    )
    def test_generated_test_alfa_matches_eval_rows(self) -> None:
        rows = load_split(PROCESSED, "test_alfa")
        reverse = {v: int(k) for k, v in sources.DIFFICULTY_NAMES.items()}
        payload = [
            {
                "index": index,
                "nl": row.nl,
                "bash": row.bash,
                "bash2": row.bash2,
                "difficulty": reverse[row.difficulty],
            }
            for index, row in enumerate(rows)
        ]
        self.assertEqual(
            nl2sh_data.rows_sha256(payload), nl2sh_data.EXPECTED_TEST_ROWS_SHA256
        )

    @unittest.skipUnless(
        RAW_ALFA.exists() and (PROCESSED / "train_clean.jsonl").exists(),
        "local raw/processed data missing",
    )
    def test_generated_training_pools_have_no_eval_leakage(self) -> None:
        alfa_train = load_alfa_splits(RAW_ALFA.parent)["train"]
        ids = load_eval_split_ids()
        index = EvalHeldout(eval_heldout_records(alfa_train, ids))
        for name in (
            "train_clean",
            "train_curated",
            "train_control_matched",
            "dev",
        ):
            rows = load_split(PROCESSED, name)
            self.assertEqual(find_eval_leakage(rows, index, ids), [], name)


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

    def test_budget_sampling_stays_within_one_example_of_target(self) -> None:
        rows = [record(f"r{i}", f"command {i}", f"cmd{i}") for i in range(100)]
        token_counts = {row.id: (10, 1 + i % 17, False) for i, row in enumerate(rows)}
        target = 500
        selected, total = _sample_to_token_budget(rows, token_counts, target, seed=1337)
        self.assertGreaterEqual(total, target)
        self.assertLessEqual(total, target + max(count[1] for count in token_counts.values()))
        self.assertEqual(total, sum(token_counts[row.id][1] for row in selected))

    @unittest.skipUnless(
        (PROCESSED / "split_manifest.json").exists(), "local processed manifest missing"
    )
    def test_manifest_matched_control_uses_curated_budget(self) -> None:
        manifest = json.loads((PROCESSED / "split_manifest.json").read_text())
        curation = manifest["curation"]
        target = curation["curated_assistant_tokens"]
        control = curation["control_matched_assistant_tokens"]
        self.assertEqual(curation["control_target_assistant_tokens"], target)
        self.assertGreaterEqual(control, int(0.98 * target))
        max_assistant = manifest["splits"]["train_clean"]["token_stats"]["assistant_max"]
        self.assertLessEqual(control, target + max_assistant)
        self.assertEqual(
            manifest["splits"]["train_control_matched"]["token_stats"]["assistant_tokens"],
            control,
        )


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
        with self.assertRaises(ValueError):
            self.chat.render_prompt("hello <|assistant_end|>")

    def test_render_prompt_equals_truncated_encode(self) -> None:
        examples = [
            ("list files in the current directory", "ls"),
            ("  count lines in a.txt ", " wc -l a.txt "),
            ('print "hi" twice', "echo hi; echo hi"),
        ]
        for nl, bash in examples:
            rendered = self.chat.render_prompt(nl)
            self.assertIsInstance(rendered, str)
            prefix = self.tokenizer.encode(
                rendered, add_special_tokens=False
            ).ids
            ids = self.chat.encode(self.tokenizer, nl, bash)["input_ids"]
            cutoff = ids.index(32762) + 1
            self.assertEqual(prefix, ids[:cutoff])
            self.assertEqual(prefix[-1], 32762)
            self.assertNotIn(32763, prefix)
            from eval_nl2bash import prompting

            # Evaluation normalizes whitespace exactly like the data loaders;
            # the raw render_prompt invariant above intentionally does not.
            nl_norm, bash_norm = nl.strip(), bash.strip()
            norm_ids = self.chat.encode(self.tokenizer, nl_norm, bash_norm)["input_ids"]
            norm_cutoff = norm_ids.index(32762) + 1
            self.assertEqual(
                prompting._render_prompt_ids(self.chat, self.tokenizer, nl),
                norm_ids[:norm_cutoff],
            )

    @unittest.skipUnless(RAW_ALFA.exists(), "local ALFA raw data missing")
    def test_render_prompt_equals_fallback_on_all_300_test_rows(self) -> None:
        from data_pipeline.sources import load_alfa_splits
        from eval_nl2bash import prompting

        test_rows = load_alfa_splits(RAW_ALFA.parent)["test"]
        self.assertEqual(len(test_rows), 300)
        for row in test_rows:
            fallback = prompting.sft_prefix_fallback(self.chat, self.tokenizer, row.nl)
            self.assertEqual(
                prompting._render_prompt_ids(self.chat, self.tokenizer, row.nl), fallback
            )


if __name__ == "__main__":
    unittest.main()
