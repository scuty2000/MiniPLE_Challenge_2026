from __future__ import annotations

import json
import logging
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent

try:
    import streamlit  # noqa: F401
except ImportError:  # pragma: no cover - Streamlit is optional for data tests
    STREAMLIT_AVAILABLE = False
else:
    STREAMLIT_AVAILABLE = True

if STREAMLIT_AVAILABLE:
    logging.getLogger("streamlit.runtime.caching.cache_data_api").setLevel(logging.ERROR)
    logging.getLogger(
        "streamlit.runtime.scriptrunner_utils.script_run_context"
    ).setLevel(logging.ERROR)
    import viewer_data as vd
    from streamlit.testing.v1 import AppTest
else:  # pragma: no cover
    vd = None
    AppTest = None


@unittest.skipIf(vd is None, "Streamlit not installed")
class AlignmentTests(unittest.TestCase):
    def test_alignment_accepts_matching_snapshot(self) -> None:
        manifest = {"splits": {"train_clean": {"sha256": "aaa"}}}
        analysis = {"manifest": {"splits": {"train_clean": {"sha256": "aaa"}}}}
        result = vd.check_alignment(manifest, analysis)
        self.assertTrue(result.ok)
        self.assertEqual(result.reason, "ok")
        self.assertEqual(result.mismatched_splits, ())

    def test_alignment_flags_changed_split_and_missing_analysis(self) -> None:
        manifest = {"splits": {"train_clean": {"sha256": "aaa"}}}
        stale = {"manifest": {"splits": {"train_clean": {"sha256": "bbb"}}}}
        result = vd.check_alignment(manifest, stale)
        self.assertFalse(result.ok)
        self.assertEqual(result.reason, "split_mismatch")
        self.assertIn("train_clean", result.mismatched_splits)
        self.assertEqual(vd.check_alignment(manifest, None).reason, "analysis_missing")


@unittest.skipIf(vd is None, "Streamlit not installed")
class CacheTests(unittest.TestCase):
    def test_analysis_cache_invalidates_when_file_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            analysis_path = Path(tmp) / "analysis.json"
            with mock.patch.object(vd, "ANALYSIS_PATH", analysis_path):
                self.assertIsNone(vd.load_analysis())
                analysis_path.write_text(
                    json.dumps({"schema_version": 1}), encoding="utf-8"
                )
                loaded = vd.load_analysis()
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["schema_version"], 1)


@unittest.skipUnless(vd is not None and vd.MANIFEST_PATH.exists(), "local build missing")
class SummaryTests(unittest.TestCase):
    def test_split_summary_uses_manifest_counts(self) -> None:
        manifest = vd.load_manifest()
        rows = vd.split_summary_rows(manifest)
        self.assertEqual(len(rows), 9)
        self.assertEqual({row["split"] for row in rows}, set(vd.SPLIT_INFO))
        self.assertEqual(vd.format_int(528201), "528.201")

    def test_split_descriptions_do_not_embed_build_counts(self) -> None:
        stale_counts = (
            "300",
            "600",
            "606",
            "573",
            "41.506",
            "41.713",
            "30.271",
            "26.595",
            "528.201",
            "528.186",
            "7.483",
            "34.023",
        )
        for info in vd.SPLIT_INFO.values():
            for count in stale_counts:
                self.assertNotIn(count, info.description)

    def test_overlap_and_curation_rows_are_ui_safe(self) -> None:
        analysis = {
            "overlaps": {
                "alfa_train__vs__nl2bash_test": {
                    "left_rows": 681,
                    "matched_right_prompts": 490,
                    "matched_right_commands": 492,
                    "exact_pair": 492,
                    "near_prompt": 639,
                    "near_command": 543,
                }
            }
        }
        manifest = {
            "curation": {
                "report": {
                    "eligible": 40610,
                    "selected": 30271,
                    "syntax_invalid": 129,
                    "utility_cap": 10339,
                }
            }
        }
        overlap = vd.overlap_rows(
            analysis, keys=("alfa_train__vs__nl2bash_test",)
        )[0]
        self.assertEqual(overlap["confronto"], "ALFA train → test NL2Bash")
        self.assertEqual(overlap["prompt_condivisi"], 490)
        self.assertNotIn("examples", overlap)

        curation = vd.curation_rows(manifest)
        self.assertEqual(
            {row["filtro"] for row in curation},
            {"syntax_invalid", "utility_cap"},
        )
        self.assertNotIn(
            "eligible", {row["filtro"] for row in curation}
        )


@unittest.skipIf(AppTest is None, "Streamlit not installed")
class EntrypointTests(unittest.TestCase):
    def test_entrypoint_and_panoramica_render(self) -> None:
        at = AppTest.from_file(ROOT / "viewer.py", default_timeout=30).run()
        self.assertFalse(at.exception)
        self.assertTrue(at.title)
        page = AppTest.from_file(
            ROOT / "app_pages" / "1_panoramica.py", default_timeout=30
        ).run()
        self.assertFalse(page.exception)
        self.assertTrue(any("Panoramica" in item.value for item in page.title))

    def test_missing_manifest_shows_setup_not_exception(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.json"
            with mock.patch.object(vd, "MANIFEST_PATH", missing):
                at = AppTest.from_file(
                    ROOT / "viewer.py", default_timeout=30
                ).run()
        self.assertFalse(at.exception)
        self.assertTrue(at.error)
        self.assertTrue(at.code)


@unittest.skipIf(AppTest is None, "Streamlit not installed")
class SourcesPageTests(unittest.TestCase):
    def test_sources_page_names_both_datasets_and_tokenizer(self) -> None:
        page = AppTest.from_file(
            ROOT / "app_pages" / "2_fonti.py", default_timeout=30
        ).run()
        self.assertFalse(page.exception)
        text = " ".join(
            [item.value for item in page.title]
            + [item.value for item in page.markdown]
            + [item.value for item in page.caption]
            + [item.value for item in page.subheader]
        )
        for needle in ("NL2Bash", "InterCode-ALFA", "tokenizer"):
            self.assertIn(needle, text)


@unittest.skipIf(AppTest is None, "Streamlit not installed")
class ContaminationPageTests(unittest.TestCase):
    def test_contamination_page_renders_tables_and_leakage_status(self) -> None:
        page = AppTest.from_file(
            ROOT / "app_pages" / "3_contaminazione_split.py", default_timeout=30
        ).run()
        self.assertFalse(page.exception)
        self.assertTrue(page.dataframe)
        text = " ".join(
            [item.value for item in page.title]
            + [item.value for item in page.markdown]
            + [item.value for item in page.caption]
            + [item.value for item in page.subheader]
            + [item.value for item in page.warning]
        )
        self.assertIn("Contaminazione", text)
        self.assertIn("PASS", text)
        self.assertIn("non sono indipendenti", text)

    def test_failing_leakage_renders_fail_instead_of_pass(self) -> None:
        analysis = json.loads(
            (ROOT / "docs" / "data" / "nl2bash" / "analysis.json").read_text(
                encoding="utf-8"
            )
        )
        first_check = next(iter(analysis["final_leakage_checks"]))
        analysis["final_leakage_checks"][first_check] = 1
        analysis["leakage_pass"] = False
        alignment = vd.Alignment(
            True,
            "ok",
            (),
            analysis.get("generated_at"),
            analysis.get("manifest", {}).get("generated_at"),
        )
        with (
            mock.patch.object(vd, "check_alignment", return_value=alignment),
            mock.patch.object(vd, "load_analysis", return_value=analysis),
        ):
            page = AppTest.from_file(
                ROOT / "app_pages" / "3_contaminazione_split.py",
                default_timeout=30,
            ).run()
        self.assertFalse(page.exception)
        errors = " ".join(item.value for item in page.error)
        self.assertIn("FAIL", errors)
        self.assertNotIn("PASS —", errors)

    def test_stale_analysis_hides_analysis_sections_but_keeps_local_splits(self) -> None:
        stale = vd.Alignment(
            ok=False,
            reason="split_mismatch",
            mismatched_splits=("train_clean",),
            analysis_generated_at=None,
            manifest_generated_at=None,
        )
        with mock.patch.object(vd, "check_alignment", return_value=stale):
            page = AppTest.from_file(
                ROOT / "app_pages" / "3_contaminazione_split.py",
                default_timeout=30,
            ).run()
        self.assertFalse(page.exception)
        text = " ".join(
            [item.value for item in page.markdown]
            + [item.value for item in page.caption]
            + [item.value for item in page.warning]
            + [item.value for item in page.code]
            + [item.value for item in page.subheader]
        )
        self.assertIn("python prepare_nl2bash_data.py analyze", text)
        self.assertTrue(page.warning)
        self.assertTrue(page.dataframe)


    def test_default_overlap_rows_include_both_frozen_tests(self) -> None:
        analysis = {
            "overlaps": {
                "nl2bash_test__vs__alfa_test": {
                    "left_rows": 606,
                    "matched_right_prompts": 2,
                    "matched_right_commands": 4,
                    "exact_pair": 1,
                    "near_prompt": 5,
                    "near_command": 4,
                }
            }
        }
        rows = vd.overlap_rows(analysis)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["confronto"], "test NL2Bash → test ALFA")
        self.assertEqual(rows[0]["coppie_esatte"], 1)


@unittest.skipIf(AppTest is None, "Streamlit not installed")
class ExplorerPageTests(unittest.TestCase):
    def test_explorer_supports_filters_detail_and_alfa_command_b(self) -> None:
        page = AppTest.from_file(
            ROOT / "app_pages" / "4_esplora.py", default_timeout=30
        ).run()
        self.assertFalse(page.exception)
        page.selectbox(key="explore_split").select("test_alfa").run()
        self.assertFalse(page.exception)
        page.text_input(key="explore_query").set_value("list").run()
        page.number_input(key="explore_detail_index").set_value(2).run()
        page.radio(key="explore_command").set_value("bash2").run()
        self.assertFalse(page.exception)

    def test_explorer_warns_when_query_has_no_matches(self) -> None:
        page = AppTest.from_file(
            ROOT / "app_pages" / "4_esplora.py", default_timeout=30
        ).run()
        page.text_input(key="explore_query").set_value("__no_match__").run()
        self.assertFalse(page.exception)
        self.assertTrue(page.warning)
        text = " ".join(item.value for item in page.warning)
        self.assertIn("Nessun esempio", text)

    def test_non_alfa_split_has_no_command_selector(self) -> None:
        page = AppTest.from_file(
            ROOT / "app_pages" / "4_esplora.py", default_timeout=30
        ).run()
        page.selectbox(key="explore_split").select("test_nl2bash").run()
        self.assertFalse(page.exception)
        self.assertFalse(
            any(widget.key == "explore_command" for widget in page.radio)
        )


@unittest.skipIf(AppTest is None, "Streamlit not installed")
class RecipePageTests(unittest.TestCase):
    def test_recipe_page_names_both_training_groups(self) -> None:
        page = AppTest.from_file(
            ROOT / "app_pages" / "5_ricetta_gruppi.py", default_timeout=30
        ).run()
        self.assertFalse(page.exception)
        text = " ".join(
            [item.value for item in page.title]
            + [item.value for item in page.markdown]
            + [item.value for item in page.caption]
            + [item.value for item in page.subheader]
        )
        self.assertIn("train_curated", text)
        self.assertIn("train_control_matched", text)

    def test_utility_cap_callout_uses_manifest_value(self) -> None:
        manifest = json.loads(json.dumps(vd.load_manifest()))
        manifest["curation"]["report"]["utility_cap"] = 123
        with mock.patch.object(vd, "load_manifest", return_value=manifest):
            page = AppTest.from_file(
                ROOT / "app_pages" / "5_ricetta_gruppi.py", default_timeout=30
            ).run()
        self.assertFalse(page.exception)
        text = " ".join(
            [item.value for item in page.markdown]
            + [item.value for item in page.caption]
            + [item.value for item in page.info]
        )
        self.assertIn("123", text)
        self.assertNotIn("10.339", text)


@unittest.skipIf(AppTest is None, "Streamlit not installed")
class ReproducibilityPageTests(unittest.TestCase):
    def test_reproducibility_page_shows_commands_and_hashes(self) -> None:
        page = AppTest.from_file(
            ROOT / "app_pages" / "6_riproducibilita_limiti.py",
            default_timeout=30,
        ).run()
        self.assertFalse(page.exception)
        text = " ".join(
            [item.value for item in page.title]
            + [item.value for item in page.markdown]
            + [item.value for item in page.caption]
            + [item.value for item in page.subheader]
            + [item.value for item in page.code]
        )
        self.assertIn("prepare_nl2bash_data.py", text)
        self.assertIn("streamlit run viewer.py", text)
        self.assertIn("SHA256", text)


if __name__ == "__main__":
    unittest.main()
