# Viewer as visual data documentation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the existing single-page Streamlit dataset viewer into a six-page, read-only visual documentation of the NL2Bash / InterCode-ALFA data pipeline, while preserving the explorer as one dedicated page.

**Architecture:** `viewer.py` becomes the entrypoint with `st.navigation` and six direct-script pages under `app_pages/`. Shared data access and safe JSON summaries live in `viewer_data.py`; native presentation helpers live in `viewer_ui.py`. Counts come from the local split manifest, derived overlap/threshold numbers come from `analysis.json`, and the two are joined only when their split hashes match.

**Tech Stack:** Python 3.13, Streamlit 1.67, `unittest` + `streamlit.testing.v1.AppTest`, existing `tokenizers`/`bashlex` environment. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-11-26-viewer-visual-documentation-design.md`

## Global Constraints

- UI copy in Italian; keep standard technical terms in English (`split`, `prompt`, `token`, `loss`, `SFT`).
- No custom CSS and no new dependencies; native Streamlit elements only.
- No changes to `data/`, `baselines/`, the tokenizer, the pipeline, or the canonical documents.
- Read all displayed numbers from the JSON artifacts; do not hardcode counts.
- Never render `manifest["decontamination"][*]["removed"]` or `manifest["deduplication"][*]["duplicates"]`; use counts and summaries only.
- `split_manifest.json` is authoritative for local split counts and hashes.
- `analysis.json` may be used only when `check_alignment()` confirms that its manifest snapshot has the same split SHA256s as the local manifest.
- If data is missing, show setup commands and stop; no traceback.
- Explorer widget keys use the `explore_` prefix.
- Every table and chart has an accessible `alt=`.
- Test sets are labelled frozen and read-only; no page may imply a training result.
- Work on branch `feature/data`; leave untracked `.agents/` and `.claude/` alone.

## Review Focus

- **Missing or stale `analysis.json`:** a reviewer opens the app after rebuilding splits; page 3 must warn and hide analysis-derived overlap/threshold/leakage numbers instead of mixing builds.
- **Missing local split data:** a fresh clone has no `data/nl2bash/processed/`; the entrypoint must show `download`/`build` commands and stop cleanly.
- **Empty filter result or page beyond the last page:** the explorer must show a clear message and clamp navigation, never raise `IndexError`.
- **Non-ALFA example without `bash2` or `difficulty`:** the detail panel must omit those controls instead of crashing.
- **Long example near the 2048-token context:** the token view must show `finestra di contesto: SUPERATA` without failing, and the chat/token tabs must still render.

---

### Task 1: Shared data layer and alignment guardrail

**Files:**
- Create: `viewer_data.py`
- Create: `tests/test_viewer.py`

**Interfaces:**
- Consumes: `data_pipeline.chat.ChatTemplate`, `data_pipeline.chat.load_tokenizer`, `tokenizer_utils.NANOCHAT_TOKENIZER_REPO`, `tokenizer_utils.NANOCHAT_TOKENIZER_REVISION`.
- Produces:
  - `SplitInfo` frozen dataclass with fields `name: str`, `label: str`, `role: str` (`test`/`dev`/`pool`/`train`), `badge: str`, `badge_color: str`, `when: str`, `description: str`.
  - `SPLIT_INFO: dict[str, SplitInfo]`, `SPLIT_ORDER: tuple[str, ...]`, `TRAIN_ARMS: tuple[str, str] = ("train_curated", "train_control_matched")`.
  - `Alignment` frozen dataclass with `ok: bool`, `reason: str`, `mismatched_splits: tuple[str, ...]`, `analysis_generated_at: str | None`, `manifest_generated_at: str | None`.
  - `check_alignment(manifest: Mapping[str, Any] | None = None, analysis: Mapping[str, Any] | None = None) -> Alignment`.
  - Cached loaders: `load_manifest()`, `load_analysis()`, `load_source_manifest()`, `load_split(name: str)`, `get_tokenizer()`, `get_chat_template()`.
  - Pure helpers: `filter_rows(...)`, `split_summary_rows(manifest)`, `raw_count_rows(manifest)`, `inventory_rows(analysis)`, `overlap_rows(analysis, keys=...)`, `official_audit_rows(analysis)`, `threshold_rows(analysis, key)`, `leakage_rows(analysis)`, `curation_rows(manifest)`, `token_budget_rows(manifest)`, `decontamination_rows(manifest)`, `hash_rows(manifest)`, `source_hash_rows(source_manifest)`, `format_int(value)`, `short_sha(value, length=12)`.

- [ ] **Step 1: Write the failing tests for the guardrail and safe summaries**

In `tests/test_viewer.py`, add `unittest` tests that import `viewer_data` only when Streamlit is installed:

```python
try:
    import viewer_data as vd
    from streamlit.testing.v1 import AppTest
except ImportError:  # Streamlit is optional for the data tests
    vd = None
    AppTest = None
```

Add:

```python
@unittest.skipIf(vd is None, "Streamlit not installed")
def test_alignment_accepts_matching_snapshot(self):
    manifest = {"splits": {"train_clean": {"sha256": "aaa"}}}
    analysis = {"manifest": {"splits": {"train_clean": {"sha256": "aaa"}}}}
    result = vd.check_alignment(manifest, analysis)
    self.assertTrue(result.ok)
    self.assertEqual(result.reason, "ok")

@unittest.skipIf(vd is None, "Streamlit not installed")
def test_alignment_flags_changed_split_and_missing_analysis(self):
    manifest = {"splits": {"train_clean": {"sha256": "aaa"}}}
    stale = {"manifest": {"splits": {"train_clean": {"sha256": "bbb"}}}}
    result = vd.check_alignment(manifest, stale)
    self.assertFalse(result.ok)
    self.assertIn("train_clean", result.mismatched_splits)
    self.assertEqual(vd.check_alignment(manifest, None).reason, "analysis_missing")
```

Add a skip-if-no-data test:

```python
@unittest.skipUnless(vd is not None and vd.MANIFEST_PATH.exists(), "local build missing")
def test_split_summary_uses_manifest_counts(self):
    manifest = vd.load_manifest()
    rows = vd.split_summary_rows(manifest)
    self.assertEqual(len(rows), 9)
    self.assertEqual({row["split"] for row in rows}, set(vd.SPLIT_INFO))
    self.assertEqual(vd.format_int(528201), "528.201")
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m unittest discover -s tests -p 'test_viewer.py' -v`
Expected: FAIL or ERROR because `viewer_data` does not exist yet.

- [ ] **Step 3: Implement `viewer_data.py`**

Use module paths:

```python
ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("NL2BASH_DATA_DIR", ROOT / "data" / "nl2bash" / "processed"))
MANIFEST_PATH = DATA_DIR / "split_manifest.json"
ANALYSIS_PATH = Path(os.environ.get("NL2BASH_ANALYSIS", ROOT / "docs" / "data" / "nl2bash" / "analysis.json"))
SOURCE_MANIFEST_PATH = Path(os.environ.get("NL2BASH_SOURCE_MANIFEST", ROOT / "data" / "nl2bash" / "raw" / "source_manifest.json"))
TOKENIZER_PATH = Path(os.environ.get("NL2BASH_TOKENIZER", ROOT / "baselines" / "validation" / "tokenizer.json"))
REPORTS_DIR = ROOT / "docs" / "data" / "nl2bash"
```

Keep all nine `SPLIT_INFO` entries, reusing the Italian labels/descriptions from the current `viewer.py`. Add `role`, `badge`, `badge_color`, and `when` for each:

| split | role | badge | when |
|---|---|---|---|
| `test_alfa` | `test` | `congelato` | solo valutazione finale |
| `test_nl2bash` | `test` | `congelato` | solo valutazione finale |
| `dev` | `dev` | `dev` | scelte di modello e early stopping |
| `train_clean` | `pool` | `pool` | insieme di partenza per i due gruppi |
| `train_clean_lenient` | `pool` | `pool` | confronto di sensibilità alla decontaminazione |
| `train_curated` | `train` | `sperimentale` | addestramento del gruppo sperimentale |
| `train_control_matched` | `train` | `controllo` | addestramento del gruppo di controllo |
| `train_nl2bash_only` | `pool` | `pool` | analisi per sorgente |
| `train_alfa_only` | `pool` | `pool` | analisi per sorgente |

Set `SPLIT_ORDER` to the explorer order already used by the current viewer:
`train_curated`, `train_control_matched`, `train_clean`, `train_clean_lenient`, `dev`, `test_alfa`, `test_nl2bash`, `train_nl2bash_only`, `train_alfa_only`.

Implement `check_alignment` without touching files when both arguments are supplied:

```python
def check_alignment(manifest=None, analysis=None):
    manifest = load_manifest() if manifest is None else manifest
    analysis = load_analysis() if analysis is None else analysis
    if analysis is None:
        return Alignment(False, "analysis_missing", ...)
    snapshot = analysis.get("manifest", {}).get("splits", {})
    local = manifest.get("splits", {})
    if not snapshot:
        return Alignment(False, "analysis_snapshot_missing", ...)
    mismatched = tuple(
        name for name, summary in local.items()
        if snapshot.get(name, {}).get("sha256") != summary.get("sha256")
    )
    if mismatched:
        return Alignment(False, "split_mismatch", mismatched, ...)
    return Alignment(True, "ok", (), ...)
```

`load_manifest`, `load_analysis`, `load_source_manifest`, `load_split` use `@st.cache_data(show_spinner=False)` and return `None` for missing analysis/source files. `get_tokenizer` uses `@st.cache_resource`; `get_chat_template` returns a cached `ChatTemplate`.

Implement row builders with Italian labels:

- `split_summary_rows`: `split`, `nome`, `ruolo`, `esempi`, `token_input`, `token_risposta`, `quando_usarlo`, `sha256`.
- `raw_count_rows`: `split`, `esempi`.
- `inventory_rows`: `split`, `esempi`, `prompt_unici`, `comandi_unici`, `coppie_uniche`.
- `overlap_rows`: map keys to labels (`alfa_train__vs__nl2bash_test` → `ALFA train → test NL2Bash`, etc.) and return `confronto`, `righe_sinistra`, `prompt_condivisi`, `comandi_condivisi`, `coppie_esatte`, `near_prompt`, `near_command`.
- `official_audit_rows`: `confronto`, `prompt_esatti`, `comandi_esatti`, `coppie_esatte`.
- `threshold_rows`: return the six dicts unchanged.
- `leakage_rows`: `controllo`, `rimossi`, `stato` (`PASS` when zero).
- `curation_rows`: `filtro`, `esempi`, `cosa_rimuove` for the five rejection keys; never include `eligible`/`selected` as rejections.
- `token_budget_rows`: `gruppo`, `esempi`, `token_risposta` for `train_curated` and `train_control_matched`.
- `decontamination_rows`: pool, removed, by-reason counts from the summary dicts.
- `hash_rows`: `split`, `esempi`, `sha256`, `file`.
- `source_hash_rows`: flatten the source list into `fonte`, `licenza`, `revisione`, `file`, `sha256`, `byte`; omit missing fields rather than inventing values.

Keep `format_int` as Italian thousands formatting (`f"{int(value):,}".replace(",", ".")`) and `short_sha` as first 12 characters.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m unittest discover -s tests -p 'test_viewer.py' -v`
Expected: PASS (data-dependent tests may skip if the local build is absent).

- [ ] **Step 5: Commit**

```bash
git add viewer_data.py tests/test_viewer.py
git commit -m "feat(viewer): add shared data layer and alignment guardrail"
```

---

### Task 2: Presentation helpers, entrypoint, and Panoramica

**Files:**
- Create: `viewer_ui.py`
- Create: `app_pages/1_panoramica.py`
- Modify: `viewer.py` (replace with entrypoint/navigation)
- Modify: `tests/test_viewer.py`

**Interfaces:**
- Consumes: `viewer_data` Task 1 interfaces.
- Produces:
  - `viewer_ui.page_header(title: str, subtitle: str, *, icon: str | None = None) -> None`
  - `viewer_ui.callout(title: str, body: str, *, icon: str = ":material/info:", kind: str = "info") -> None`
  - `viewer_ui.metric_row(items: list[tuple[str, str]], *, columns: int | None = None) -> None`
  - `viewer_ui.table(rows: list[dict[str, Any]], *, alt: str, column_config=None, column_order=None) -> None`
  - `viewer_ui.bullet_list(items: list[str]) -> None`

- [ ] **Step 1: Write the failing entrypoint/page test**

Append to `tests/test_viewer.py`:

```python
@unittest.skipIf(AppTest is None, "Streamlit not installed")
def test_entrypoint_and_panoramica_render(self):
    at = AppTest.from_file("viewer.py", default_timeout=30).run()
    self.assertFalse(at.exception)
    self.assertTrue(at.title)
    page = AppTest.from_file("app_pages/1_panoramica.py", default_timeout=30).run()
    self.assertFalse(page.exception)
    self.assertTrue(any("Panoramica" in item.value for item in page.title))
```

Add the missing-data guardrail test using `unittest.mock.patch.object` on `viewer_data.MANIFEST_PATH` with a temporary missing path; assert the entrypoint renders an error and the setup commands instead of an exception.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m unittest discover -s tests -p 'test_viewer.py' -v`
Expected: FAIL because the entrypoint and page do not exist.

- [ ] **Step 3: Implement `viewer_ui.py`**

Use only native elements. `page_header` calls `st.title(title, icon=icon)` and `st.caption(subtitle)`. `callout` dispatches `st.info` / `st.warning` / `st.success` with `title=` and `icon=`. `metric_row` creates `st.columns(len(items))` and one `st.metric` per item. `table` calls `st.dataframe(rows, hide_index=True, width="stretch", alt=alt, ...)` and only passes `column_config`/`column_order` when supplied. `bullet_list` writes one Markdown bullet per item.

- [ ] **Step 4: Implement `viewer.py` and `app_pages/1_panoramica.py`**

`viewer.py`:

```python
import streamlit as st
import viewer_data as vd

st.set_page_config(
    page_title="Documentazione NL2Bash / InterCode-ALFA",
    page_icon=":material/menu_book:",
    layout="wide",
    initial_sidebar_state="expanded",
)

if not vd.MANIFEST_PATH.exists():
    st.error("Manifest locale non trovato.")
    st.code(
        "python prepare_nl2bash_data.py download\n"
        "python prepare_nl2bash_data.py build",
        language="bash",
    )
    st.stop()

alignment = vd.check_alignment()
if not alignment.ok:
    st.warning(
        "L'analisi non corrisponde al build locale. "
        "Le sezioni derivate restano nascoste finché non rigeneri `analysis.json`.",
        title="Analisi da rigenerare",
        icon=":material/warning:",
    )

page = st.navigation(
    [
        st.Page("app_pages/1_panoramica.py", title="Panoramica", icon=":material/dashboard:"),
        st.Page("app_pages/2_fonti.py", title="Le fonti", icon=":material/database:"),
        st.Page("app_pages/3_contaminazione_split.py", title="Contaminazione e split", icon=":material/account_tree:"),
        st.Page("app_pages/4_esplora.py", title="Esplora i dati", icon=":material/table_view:"),
        st.Page("app_pages/5_ricetta_gruppi.py", title="Ricetta e gruppi", icon=":material/science:"),
        st.Page("app_pages/6_riproducibilita_limiti.py", title="Riproducibilità e limiti", icon=":material/fact_check:"),
    ]
)
page.run()
```

Page 1 uses `vd.load_manifest()`, `vd.load_analysis()`, `vd.load_source_manifest()`, and `vd.check_alignment()`:
- Header + badge “Build e analisi allineati” or “Analisi da rigenerare”.
- Four metrics: `Fonti inventariate`, `Coppie grezze`, `Split finali`, `Controlli leakage` (value `n/d` when analysis is missing/stale).
- `callout("In una frase", ...)` with the two-source/two-test/dev/two-group summary.
- Pipeline flow as a Markdown arrow line plus a 3-column table (`Fase`, `Cosa produce`, `Perché`).
- “Cosa trovi dove” table with one row per page and the question it answers.
- Callout “Questa è documentazione dei dati, non un risultato di addestramento.”

- [ ] **Step 5: Run tests and compile**

Run:
```bash
python -m py_compile viewer.py viewer_data.py viewer_ui.py app_pages/1_panoramica.py
python -m unittest discover -s tests -p 'test_viewer.py' -v
```
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add viewer.py viewer_ui.py app_pages/1_panoramica.py tests/test_viewer.py
git commit -m "feat(viewer): add navigation and overview page"
```

---

### Task 3: Le fonti

**Files:**
- Create: `app_pages/2_fonti.py`
- Modify: `tests/test_viewer.py`

**Interfaces:**
- Consumes: Task 1 loaders/row builders and Task 2 `viewer_ui` helpers.
- Produces: the sources page; no new shared interfaces.

- [ ] **Step 1: Write the failing page test**

Add an `AppTest` test that runs `app_pages/2_fonti.py`, asserts no exception, and checks that the page contains `NL2Bash`, `InterCode-ALFA`, and `tokenizer`.

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m unittest discover -s tests -p 'test_viewer.py' -v`
Expected: FAIL because the page does not exist.

- [ ] **Step 3: Implement the page**

- Header “Le fonti”, subtitle “Cosa entra nella pipeline e con quale provenienza”.
- Two-column “Perché due fonti”: NL2Bash historical reference; ALFA extra data + verified test but contaminated train.
- Three bordered cards:
  1. NL2Bash: official splits URL, SHA256, bytes, MIT license, counts `8090 / 609 / 606`.
  2. InterCode-ALFA: repository, revision, license, `train.csv` / `test.csv` counts, role of the 300-prompt test.
  3. Tokenizer: assignment asset, local path, SHA256, vocab 32.768, upstream repo/revision from `tokenizer_utils`; explicitly “licenza non specificata nel repository dell'assignment”.
- Raw split table from `vd.raw_count_rows` and, only when `vd.check_alignment().ok`, unique prompt/command/pair counts from `vd.inventory_rows`.
- Qualitative preprocessing note: a small share of ALFA fields was stripped of leading/trailing whitespace; no test row was modified; exact counts stay in `docs/data/nl2bash-data-pipeline.md`.
- Link/path to the canonical provenance document.

- [ ] **Step 4: Run tests and compile**

Run:
```bash
python -m py_compile app_pages/2_fonti.py
python -m unittest discover -s tests -p 'test_viewer.py' -v
```
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app_pages/2_fonti.py tests/test_viewer.py
git commit -m "feat(viewer): document data sources"
```

---

### Task 4: Contaminazione e split

**Files:**
- Create: `app_pages/3_contaminazione_split.py`
- Modify: `tests/test_viewer.py`

**Interfaces:**
- Consumes: Task 1 `check_alignment`, `overlap_rows`, `official_audit_rows`, `threshold_rows`, `leakage_rows`, `decontamination_rows`, `split_summary_rows`; Task 2 UI helpers.
- Produces: the contamination/split page; no new shared interfaces.

- [ ] **Step 1: Write the failing page and guardrail tests**

Add tests that:
1. Run `app_pages/3_contaminazione_split.py` with real data; assert no exception and at least one table/dataframe.
2. Patch `viewer_data.check_alignment` to return `Alignment(False, "split_mismatch", ("train_clean",), ...)`; run the page; assert a warning and the `python prepare_nl2bash_data.py analyze` command are present, and the page still renders the local split table.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m unittest discover -s tests -p 'test_viewer.py' -v`
Expected: FAIL because the page does not exist.

- [ ] **Step 3: Implement the page**

- Header + the problem in three bullets: official NL2Bash splits overlap; ALFA train contains much of the NL2Bash test; ALFA train/test share commands.
- If `alignment.ok`:
  - overlap table (`ALFA train → test NL2Bash`, `ALFA train → ALFA test`, `NL2Bash train → test NL2Bash`, `NL2Bash train → dev`, `test NL2Bash → ALFA test`) using `vd.overlap_rows`;
  - official NL2Bash split audit table;
  - two line charts from `vd.threshold_rows` for ALFA-vs-ALFA and ALFA-vs-NL2Bash, with `alt=`;
  - leakage table from `vd.leakage_rows`, badge “PASS”;
  - warning that the two frozen tests are not independent, with the actual `nl2bash_test__vs__alfa_test` numbers.
- If `alignment.ok` is false: show a warning, the `analyze` command, and skip all analysis-derived sections.
- Policy paragraph: strict decontamination, lenient variant retained, exact-pair deduplication with NL2Bash preference.
- Decontamination summary table from `vd.decontamination_rows`.
- Final split table from `vd.split_summary_rows`: nine rows with role and “quando usarlo”.
- Note that the local manifest is authoritative and the analysis is derived.

- [ ] **Step 4: Run tests and compile**

Run:
```bash
python -m py_compile app_pages/3_contaminazione_split.py
python -m unittest discover -s tests -p 'test_viewer.py' -v
```
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app_pages/3_contaminazione_split.py tests/test_viewer.py
git commit -m "feat(viewer): document contamination and final splits"
```

---

### Task 5: Esplora i dati

**Files:**
- Create: `app_pages/4_esplora.py`
- Modify: `tests/test_viewer.py`
- Delete: the old explorer body from `viewer.py` is already gone after Task 2.

**Interfaces:**
- Consumes: `load_manifest`, `load_split`, `get_tokenizer`, `get_chat_template`, `filter_rows`, `SPLIT_INFO`, `SPLIT_ORDER`; Task 2 UI helpers.
- Produces: the explorer page; no new shared interfaces.

- [ ] **Step 1: Write the failing explorer tests**

Add an `AppTest` test on `app_pages/4_esplora.py`:

```python
at = AppTest.from_file("app_pages/4_esplora.py", default_timeout=30).run()
self.assertFalse(at.exception)
at.selectbox(key="explore_split").select("test_alfa").run()
self.assertFalse(at.exception)
at.text_input(key="explore_query").set_value("list").run()
at.number_input(key="explore_detail_index").set_value(2).run()
at.radio(key="explore_command").set_value("bash2").run()
self.assertFalse(at.exception)
```

Add a test for an impossible query: set `explore_query` to `__no_match__`, assert a warning and no exception. Add a test that a non-ALFA split (`test_nl2bash`) renders without a command selector.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m unittest discover -s tests -p 'test_viewer.py' -v`
Expected: FAIL because the page does not exist.

- [ ] **Step 3: Port the existing explorer into the page**

- Start from the current `viewer.py` explorer body; replace all widget keys with `explore_*` (`explore_split`, `explore_query`, `explore_sources`, `explore_utility`, `explore_difficulty`, `explore_page`, `explore_page_size`, `explore_detail_index`, `explore_command`) and internal keys with `_explore_active_split` / `_explore_active_detail`.
- Keep `filtered_rows` logic in `viewer_data.filter_rows`.
- Header “Esplora i dati”, caption “Qui vedi i dati reali, non esempi inventati.”
- Sidebar filters only on this page. Keep split, search, source, utility, difficulty, page size.
- Show the “quando usare questo split” caption directly under the selected split.
- Keep the table, detail panel, ALFA A/B selector, chat template, token/loss table, JSON tab, and the legend expanded/collapsed as in the current viewer.
- Clamp `explore_page` and `explore_detail_index` before creating the widgets; if `visible` is empty, show the warning and skip the table/detail.
- Preserve the `SUPERATA` context-window message.

- [ ] **Step 4: Run tests and compile**

Run:
```bash
python -m py_compile app_pages/4_esplora.py
python -m unittest discover -s tests -p 'test_viewer.py' -v
```
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app_pages/4_esplora.py tests/test_viewer.py
git commit -m "feat(viewer): move explorer to its own page"
```

---

### Task 6: Ricetta e gruppi

**Files:**
- Create: `app_pages/5_ricetta_gruppi.py`
- Modify: `tests/test_viewer.py`

**Interfaces:**
- Consumes: `curation_rows`, `token_budget_rows`, `split_summary_rows`; Task 2 UI helpers.
- Produces: the recipe/group page; no new shared interfaces.

- [ ] **Step 1: Write the failing page test**

Add an `AppTest` test that runs the page, asserts no exception, and checks that the text contains both `train_curated` and `train_control_matched`.

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m unittest discover -s tests -p 'test_viewer.py' -v`
Expected: FAIL because the page does not exist.

- [ ] **Step 3: Implement the page**

- Header + hypothesis callout: quality filters should improve functional accuracy at the same assistant-token budget versus a random control.
- Two bordered cards for the groups, showing rows and assistant tokens from `vd.token_budget_rows`.
- Two `st.bar_chart` charts (rows; assistant tokens) with `alt=`.
- Curation metrics: eligible 40.610, selected 30.271, delta control −15; then the rejection table from `vd.curation_rows`.
- Note that the utility cap is the largest filter and, in the documented build, removes only `find`.
- Confound list: bundled filters; `find`-only cap; more examples in curated at equal tokens; lexical near-duplicate detection; non-independent tests; ALFA train not execution-verified; single-turn template.
- Falsification list: no gain beyond noise on ALFA functional/exact accuracy; gain only on NL2Bash; retention drop on the four multiple-choice tasks; gain vanishing under length/utility/example-count controls.
- “Quando usare” mini-table: train groups, dev, two frozen tests.

- [ ] **Step 4: Run tests and compile**

Run:
```bash
python -m py_compile app_pages/5_ricetta_gruppi.py
python -m unittest discover -s tests -p 'test_viewer.py' -v
```
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app_pages/5_ricetta_gruppi.py tests/test_viewer.py
git commit -m "feat(viewer): document training recipe and groups"
```

---

### Task 7: Riproducibilità e limiti

**Files:**
- Create: `app_pages/6_riproducibilita_limiti.py`
- Modify: `tests/test_viewer.py`

**Interfaces:**
- Consumes: `hash_rows`, `source_hash_rows`, `MANIFEST_PATH`, `ANALYSIS_PATH`, `SOURCE_MANIFEST_PATH`, `REPORTS_DIR`; Task 2 UI helpers.
- Produces: the reproducibility/limits page; no new shared interfaces.

- [ ] **Step 1: Write the failing page test**

Add an `AppTest` test that runs the page, asserts no exception, and checks for `prepare_nl2bash_data.py`, `streamlit run viewer.py`, and `SHA256`.

- [ ] **Step 2: Run the test to verify it fails**

Run: `python -m unittest discover -s tests -p 'test_viewer.py' -v`
Expected: FAIL because the page does not exist.

- [ ] **Step 3: Implement the page**

- Header + subtitle.
- Four command blocks: `download`, `build`, `analyze`, `streamlit run viewer.py`.
- Environment card: `platform.python_version()`, `requirements-data.txt`, `requirements-viewer.txt`.
- Split hash table from `vd.hash_rows` (full SHA256, rows, file) with `alt=`.
- Source hash/revision table from `vd.source_hash_rows` with `alt=`.
- Canonical document paths: report, provenance, pipeline design, data README.
- Limitations: data not distributed; SFT evaluation on another branch; no quality claim without a run; public tests are not the instructor-held-out test; the two tests are not independent; analysis is derived and must be regenerated after a data rebuild.
- Caption: this is documentation of the data, not a training result.

- [ ] **Step 4: Run tests and compile**

Run:
```bash
python -m py_compile app_pages/6_riproducibilita_limiti.py
python -m unittest discover -s tests -p 'test_viewer.py' -v
```
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app_pages/6_riproducibilita_limiti.py tests/test_viewer.py
git commit -m "feat(viewer): document reproducibility and limits"
```

---

### Task 8: Documentation links and full verification

**Files:**
- Modify: `docs/data/README.md` (viewer section: six pages, run command, data prerequisites)
- Modify: `docs/superpowers/specs/2026-11-26-viewer-visual-documentation-design.md` (status: implemented)
- Modify: `tests/test_viewer.py` only if a final test is needed
- Verify: all created/modified Python files

**Interfaces:**
- Consumes: all previous tasks.
- Produces: final documentation and verification evidence.

- [ ] **Step 1: Update the docs**

In `docs/data/README.md`, replace the “Dataset viewer” section with a short description of the six pages, the run command, and the requirement that `download` + `build` (and, for full page 3, `analyze`) have been run. Add a link to the design doc.

Change the design doc status line to “implemented” with the implementation date.

- [ ] **Step 2: Run the full CPU test suite and compile check**

Run:
```bash
python -m py_compile viewer.py viewer_data.py viewer_ui.py app_pages/*.py
python -m unittest discover -s tests -p 'test_nl2bash_data.py' -v
python -m unittest discover -s tests -p 'test_viewer.py' -v
```
Expected: all tests PASS; data tests may skip only if local data is absent.

- [ ] **Step 3: Verify the real app with the agent API**

Run:
```bash
streamlit run viewer.py --server.headless=true --server.address=127.0.0.1 --server.port=8765 --server.enableAgentApi=true
```

Use `POST /_stcore/agent/interact` with `{}` first, then drive `Panoramica`, `Le fonti`, `Contaminazione e split`, `Esplora i dati`, `Ricetta e gruppi`, `Riproducibilità e limiti`; assert `status: "ready"`, zero exception elements, and no new warnings/tracebacks in the server log. Stop the server.

- [ ] **Step 4: Verify numbers and no writes**

Check that page metrics/table values match `split_manifest.json` and `analysis.json`; confirm no page modified `data/`, `docs/data/nl2bash/`, or the tokenizer. Check `git status` for only intended files (plus the untracked skill directories).

- [ ] **Step 5: Commit and push**

```bash
git add viewer.py viewer_data.py viewer_ui.py app_pages docs/data/README.md docs/superpowers/specs/2026-11-26-viewer-visual-documentation-design.md tests/test_viewer.py
git commit -m "feat(viewer): turn dataset viewer into visual documentation"
git push origin feature/data
```

---

## Self-Review

**Spec coverage:** The six pages, navigation, shared modules, data-missing path, alignment guardrail, page contents, visual rules, accessibility, performance, and verification map to Tasks 1–8. The design’s “no changes to canonical data” constraint is preserved.

**Step scan:** Each task has a failing test, a minimal implementation step, a passing test, and a commit. Long page bodies are described by required sections and exact data helpers rather than transcribed code; the entrypoint and guardrail have exact signatures.

**Type consistency:** `SplitInfo`, `Alignment`, `check_alignment`, `split_summary_rows`, `overlap_rows`, `curation_rows`, `token_budget_rows`, `filter_rows`, and the `viewer_ui` helpers are defined once in Tasks 1–2 and consumed by exact names in later tasks. Explorer keys are consistently `explore_*`.

**Review Focus coverage:** Missing analysis is covered by Task 1 unit tests and Task 4 page test; missing local data by Task 2 entrypoint test; empty filters/clamping by Task 5; non-ALFA/no-`bash2` by Task 5; long-context behavior remains in the ported explorer and is checked by the page render test.

**Proportion:** The plan specifies interfaces, exact paths, data fields, page sections, tests, and commits; it does not reproduce the full page implementations.
