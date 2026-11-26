# Evaluation ledger (track E, branch feature/eval)

This file records every evaluation attempt, failed ones included. Times are given only when
they were measured.

## 2026-11-26: phase 1, benchmark setup (code written on macOS, runs go on the Linux host)

| # | What | Command | Where | Result |
|---|---|---|---|---|
| 1 | Read icalfa 0.3.6 source | `pip download icalfa==0.3.6` (sdist + wheel) | macOS (scratch) | Wheel sha256 `621590a4…7eeb`, sdist `c81162af…3730`; the wheel and sdist files are byte-identical. Per-file hashes are in `env_info.py` |
| 2 | Pin the dataset revision | `HfApi().dataset_info` | macOS | Latest commit is `a99cb578…6ba` ("Citation update", 2026-02-28). History: `6cbd6af5` "Fixes from 0penEye" (2026-02-28); the previous data commit is `aa717c64…716` (2025-04-06) |
| 3 | Alignment check, HF latest vs icalfa | `python -m eval_nl2bash.check_alignment --out …/alignment.json` | macOS, icalfa from the verified wheel | **NOT ALIGNED**: `nl`=`query` on 297/300 rows (150, 190, 284 differ); `bash`=`gold` on 298/300 (38, 100 differ); best shift = 0. See `results/phase1/alignment_a99cb57.json` |
| 4 | Alignment check, HF `aa717c64` vs icalfa | same, with `--revision aa717c64…` | macOS | **ALIGNED**: nl, bash, bash2 and difficulty match on 300/300 rows. See `results/phase1/alignment_aa717c6.json` |
| 5 | What "Fixes from 0penEye" changed | row-wise diff of the two revisions | macOS | Test rows 38, 100, 150, 190, 284 changed (details below). Train: 40,639 rows in both revisions, 0 rows changed |
| 6 | Scorer unit tests | `python -m unittest eval_nl2bash.tests.test_icalfa_scorer` | macOS, Python 3.11.4, CPU | 14/14 pass (fake icalfa; no Docker) |

The test rows changed after icalfa 0.3.6. icalfa still scores with the old `gold`.

- **38:** `bash` went from `echo 'hello' | base64` to `echo -n 'hello' | base64`. The `nl` is
  unchanged.
- **100:** `bash` went from `awk 'length < 40' …` to `awk 'length < 20' …`. The `nl` ("less
  than 20 characters") is unchanged. icalfa's gold therefore contradicts its own query.
- **150, 190:** the `nl` was reworded from "symbolc link in the …" to a more explicit wording.
  The gold is unchanged.
- **284:** the new `nl` names the output file `textfile1_reverse_sorted.txt`. The gold is
  unchanged.

**Decision (2026-11-26, from the team):** pin `aa717c64` for every phase.

- **Why:** at this revision each prompt is exactly the query that icalfa scores. Train is the
  same in both revisions.
- **Reported as limitations:** the 5 revised rows, and the flawed gold on task 100.
- **Sensitivity:** every summary adds a block on the 295 rows that were not revised.

| # | What | Command | Where | Result |
|---|---|---|---|---|
| 7 | Alignment check at the pinned revision (default) | `python -m eval_nl2bash.check_alignment --out runs/eval_nl2bash/phase1/alignment.json` | macOS | ALIGNED, 300/300 on every field. Test rows sha256 `fba60f51…8510` (now checked in `load_test`) |
| 8 | Unit tests after the change | `python -m unittest eval_nl2bash.tests.test_icalfa_scorer` | macOS, CPU | 15/15 pass |

**Not run yet:** `setup_linux.sh`, Docker image builds, Ollama, and the judge validation
(`validate_benchmark score`). None of these can run on the macOS host: there is no Linux,
Docker is not running, and there is no CUDA.

## 2026-11-26: phase 2, leakage and validation split (macOS, CPU)

| # | What | Command | Result |
|---|---|---|---|
| 9 | Explore train | ad-hoc script (normalized counts) | 40,639 rows. Unique normalized nl: 38,877; unique commands: 40,279. 2,502 rows share their nl with another row and 673 share their command. Junk commands are present (`q`, `?`, `<Space>`, `p`, …, from tldr key bindings) |
| 10 | Test-to-train similarity bands (char 3-gram Jaccard, max over train for each test field) | ad-hoc script | nl: only 3 tasks ≥ 0.9 (case-only duplicates), 1 in [0.8, 0.9), 6 in [0.7, 0.8). bash: 34 ≥ 0.9, 2 in [0.8, 0.9), 8 in [0.7, 0.8) |
| 11 | Inspect **every** pair in [0.7, 0.8) (nl and cmd) | ad-hoc script | nl: true paraphrases are mixed with different tasks. cmd: mostly flag variants. Thresholds chosen: 0.7 / 0.7. Counts per threshold are in `splits/README.md` |
| 12 | First `make_splits` run | `python -m eval_nl2bash.make_splits --out-dir eval_nl2bash/splits` | **Failed**: `KeyError: 'test_index'`. The exclusion dict aliased the test-hit lists, so validation matches leaked into them. Fixed by copying the lists; regression test added (`test_build_keeps_test_and_val_evidence_apart`) |
| 13 | `make_splits` (final) | same | 136 test-leak ids (53 test tasks touched), 1,000 validation ids from 37,594 candidates (seed 1337), and 1,713 more ids that are near duplicates of validation pairs (385/1,000 validation pairs have ≥1). Exclusion total: 1,849. Training: 37,790 rows. ~40 s |
| 14 | Spot-check the validation near duplicates (16 random matches) | ad-hoc script | Template variants, e.g. ".jpg"/".tmp", "0 and 10000"/"1 and 10000". Rule kept |
| 15 | Unit tests | `python -m unittest eval_nl2bash.tests.test_splits eval_nl2bash.tests.test_icalfa_scorer` | 24/24 pass |

Split file hashes (`eval_nl2bash/splits/SHA256SUMS`):

- `val_ids.json`: `9edc2faf548cbf0e0f231b5452a058f297ccc8d5444623317d78cc80433bbef7`
- `train_exclude_ids.json`: `300c27e090944332d9fcb27ba405f8e8f24ce0e250f3f142240d6e04fef9b4ab`
- `leakage_report.json`: `f86b34ed367eb145f160bf4a6ab4941f51b60e410d4d91dc01b5779826507439`

**Deliberate addition to the brief:** rule 4 also excludes near duplicates of the validation
pairs from training, not only exact matches. The rationale is in `splits/README.md`.
**Confirmed by the team on 2026-11-26.** The splits above are frozen.

## 2026-11-26: phases 3–6, code only (macOS, CPU)

`feature/data` is still absent from the remote (re-checked with `git ls-remote`), so no step
here used the real `ChatTemplate`. `git push origin feature/eval` was attempted when asked and
was blocked by the session's permission policy, so nothing was pushed.

| # | What | Command | Result |
|---|---|---|---|
| 16 | Phase 3 tests (mask/shift/loss) | `python -m unittest eval_nl2bash.tests.test_masked_loss` | 6 pass; 1 skipped (real template not importable). Special-token ids match `tokenizer.json` (sha `78025606…`) |
| 17 | Few-shot prompt, attempt 1 | `python -m eval_nl2bash.make_fewshot` | **Rejected**: the picks included tldr placeholders (`setenforce 0\|Permissive`, `clementine --next\|previous`) and `rm -r` |
| 18 | Few-shot prompt, attempt 2 (placeholder and destructive filters) | same | **Rejected**: only niche tldr CLIs (virsh, pixi, glab, mcfly), unlike the test tasks |
| 19 | Few-shot prompt, final (adds the `COMMON_UTILITIES` rule) | same | Train ids 22139, 11006, 22791, 33435, 24613; prompt text sha256 `c50dea72…70db`. All three attempts came before any model output existed |
| 20 | Phase 4 tests | `python -m unittest eval_nl2bash.tests.test_generation` | 9 pass; 2 skipped (real template) |
| 21 | Fetch NL2Bash | full `git clone` stopped (too big); `fetch_nl2bash.sh` shallow fetch of `d6b9f5bd…` | ok, 230 MB, outside the repo (scratch) |
| 22 | bashlint needs `six` | import error | added `six==1.17.0` to `eval_nl2bash/requirements.txt` |
| 23 | Oracle classic metrics | `classic_metrics --predictions …/{gold,alt,rotated}/predictions.jsonl` | gold 1/1/1/1 and alt 1/1/1/1 (EM/syntax/template/string); rotated 0/1/0/0. bashlint parses all 300 `bash` and `bash2`; 51/300 `bash` have no bashlint-known utility. bash 3.2 (macOS); to be repeated with Linux bash |
| 24 | Phase 5/6 tests | `python -m unittest discover -s eval_nl2bash/tests -t .` (with `NL2BASH_ROOT`) | 52 run, 49 pass, 3 skipped (real template). The report tests use fabricated fixtures, which are plumbing only and not results |

**Not run:**

- **Needs a GPU:** generation, masked loss, `val_curve`, and the retention runs.
- **Needs Docker:** icalfa scoring.
- **No numbers yet:** no base or SFT result exists.

## 2026-11-26: `feature/data` available, ChatTemplate checked

`feature/data` is at `abdb70ba6e1d403a108b4003921e7606098dc799`. It is checked out detached and
read-only at `../miniple-data`, with `PYTHONDONTWRITEBYTECODE=1`. The worktree stayed clean;
`data_pipeline/chat.py` has sha256 `86d2de38…8d77`.

| # | What | Result |
|---|---|---|
| 25 | `chat.py` vs the brief | Match: instruction `"Write a bash command for: "`, ids 32759–32763 (asserted by `load_tokenizer`), mask 0 up to and including `<|assistant_start|>` and 1 on command + `<|assistant_end|>`, labels −1 elsewhere. **Differences:** (a) `encode()` does **not** `.strip()` `nl`/`bash`; the pipeline strips at load (`data_pipeline/sources.py`); (b) `render_prompt` does not exist; (c) inputs containing special-token strings raise `ValueError` |
| 26 | Real-template tests, first run | 1 failure: `' wc -l a.txt '` was not stripped (difference (a)). Fixed by stripping at our call sites (`masked_loss.encode_rows`, `prompting.sft_prefix_fallback` / `_render_prompt_ids`), which matches both the brief and the pipeline |
| 27 | Token-count cross-check vs `docs/data/nl2bash/provenance.md` | Our encode of the ALFA test at their revision `a99cb57`: 15,041 input and 6,301 assistant tokens, **identical** to their `test_alfa`. At our pinned `aa717c6`: 15,023 / 6,299 (5 revised rows). No test row has leading/trailing whitespace |
| 28 | All tests with the real template | 52 run: 51 pass, 1 skipped (`render_prompt` absent). The fallback prefix equals the training prefix up to `<|assistant_start|>` on all 300 test rows |

**Open issue: two different split policies.**

- **Theirs:** `feature/data` builds its own splits from NL2Bash official train/dev/test plus ALFA
  train. `dev` is NL2Bash official `dev.json`, 573 rows, decontaminated against both tests. The
  training arms (`train_clean`, `train_curated`, `train_control_matched`, …) are deduplicated and
  decontaminated against `dev`, `test_alfa` and `test_nl2bash`, using prompt 5-gram Jaccard 0.80,
  command 0.90 and a length-ratio guard.
- **Ours:** neither `splits/val_ids.json` nor `splits/train_exclude_ids.json` is used.

The 1,000 ALFA-train validation pairs are therefore very likely inside their training arms.
Their test decontamination is also looser than ours (0.7 / 0.7 on 3-grams). The SFT
checkpoint format is still unknown, because `feature/data` has no trainer.
