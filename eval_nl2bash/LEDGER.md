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

## 2026-11-26: adapted to feature/data's splits (team decision: "adatta")

| # | What | Command | Result |
|---|---|---|---|
| 29 | Read feature/data design + report | `docs/data/nl2bash-data-pipeline.md`, `docs/data/nl2bash/report.md` (feature/data `d85fcc0`; main `8bc55d1` = clean merge of `bf4bda3` + feature/eval `455d551`) | primary test ALFA, secondary NL2Bash, `dev` = NL2Bash dev; arms `train_curated` / `train_control_matched` |
| 30 | `main` check | eval tests in a temporary main worktree | 1 failure without `9ffeb59` (strip); 51/52 with it |
| 31 | Download sources | `prepare_nl2bash_data.py download --raw-dir ~/Documents/miniple-nl2bash-data/raw` | first attempt **failed**: SSL CERTIFICATE_VERIFY_FAILED (python.org macOS has no CA bundle). Retried with `SSL_CERT_FILE=$(python -m certifi)`, verification kept on: 3 source groups verified |
| 32 | Rebuild splits | `prepare_nl2bash_data.py build --out-dir ~/Documents/miniple-nl2bash-data/processed` (worktree left untouched, no bytecode written) | all 9 split SHA256 **identical** to `provenance.md`; ~53 s CPU |
| 33 | Our phase-2 validation vs their training | ad-hoc check | 826/1000 inside `train_clean`, 638 in `train_curated`, 532 in `train_control_matched`: **retired** |
| 34 | Base few-shot vs their pool | ad-hoc check | 3 of 5 frozen examples not in `train_clean`, so they were re-selected |
| 35 | Independent audit | `python -m eval_nl2bash.audit_training_arms --out-dir eval_nl2bash/results/data_audit` | 0 exact matches. Near duplicates (char 3-gram ≥ 0.7) in rows: curated 51 ALFA / 160 NL2Bash / 118 dev; control 52 / 327 / 288. ~63 s |
| 36 | Few-shot re-selection, attempt 1 (train_clean minus audit-flagged rows) | `make_fewshot` | **rejected**: 4/5 were the synthetic "random file" family (`sort -R`), plus escaped backticks |
| 37 | Few-shot, final (adds the `_RANDOM_FAMILY` filter) | `make_fewshot` | `alfa:train:008080`, `nl2bash:train:003849`, `alfa:train:031461`, `alfa:train:027786`, `nl2bash:train:000526`; prompt sha256 `12922223…fcec0`. Still before any model output |
| 38 | Encoding cross-check on all held-out rows (real ChatTemplate) | ad-hoc script | token totals equal feature/data on dev 29,440/11,483, test_nl2bash 31,281/12,373, test_alfa 15,041/6,301; alfa_icalfa 15,023/6,299; supervised targets after shift = assistant tokens; SFT prefix equals the training prefix on every row |
| 39 | NL2Bash oracle classic metrics | `classic_metrics` on gold-as-prediction | EM 1.000, template 1.000; syntax 0.997: golds 188 and 249 are malformed in the data (curly quotes, unescaped `(`), not a bash-version effect; bashlint knows the utility of 605/606 |
| 40 | Tests | `python -m unittest discover -s eval_nl2bash/tests -t .` (real template, real splits, real bashlint) | 58 run: 57 pass, 1 skipped (`render_prompt` absent) |

**Changes made:**

- **Splits:** `val_loss` now takes `--split dev|alfa_icalfa|test_alfa|test_nl2bash`; `val`
  raises an error. `val_curve` uses `dev` and adds the untouched-dev CE.
- **Generation:** `generate_predictions` accepts `--test alfa|nl2bash`. `classic_metrics`
  handles tasks with a single gold.
- **Pipeline:** `run_all.sh` takes the splits dir and also runs NL2Bash and the dev loss.
- **Report:** adds the NL2Bash test, dev CE (full and untouched), and the
  untouched-by-arm ALFA columns.
- **Few-shot:** the prompt is re-frozen from `train_clean`.

## 2026-11-26: phase 1 executed on macOS (team decision: "Qui sul Mac")

Deviation from the planned Linux host. The macOS environment is described in
`README.md` ("Where icalfa was actually run"), and the full record is in
`results/phase1/environment_macos.json`.

| # | What | Command | Result |
|---|---|---|---|
| 41 | Docker Desktop | `open -a Docker` | daemon 29.1.3 `linux/arm64`. The user's unrelated containers were untouched; the scorer removes only the 10 `intercode-bash-N_ic_ctr*` names |
| 42 | Ollama | `brew install ollama`; `ollama serve` (foreground process, no login service); `ollama pull mxbai-embed-large` | Ollama 0.40.18; model digest `468836162de7…83dd8`, 1024-dim, context 512 |
| 43 | icalfa images | `bash_build_docker` ×5 | arm64 images `4f2d26f1…`, `d7a0b710…`, `dadee992…`, `1467c158…`, `96f875c4…`. Build times: 198.7 s (first, apt download), then ~9–17 s each. No image installs `md5deep` (upstream) |
| 44 | Smoke test (5 gold tasks, one per image) | `icalfa_scorer --allow-partial`, tfidf and embed | 5/5 in both modes, 0 errors, ~11.5 s per run |
| 45 | **Judge validation** | `validate_benchmark score --modes tfidf embed`, then `summarize` | 6 × 300 tasks, 20:52–21:37 UTC (~45 min, CPU + Docker). Exit 2 because benchmark errors remain (embed only). Results are in `results/phase1/judge_validation/validation_summary.md` |

Results (accuracy excludes benchmark errors, which are counted separately; 95% bootstrap CI):

| set | embed (primary) | tfidf |
|---|---|---|
| gold = `bash` (sanity) | 299/300 = 0.997 [0.990, 1.000], 0 errors | 299/300 = 0.997, 0 errors |
| alt = `bash2` (recall) | 253/295 = 0.858 [0.817, 0.895], 5 errors; on bash2≠bash: 220/261 = 0.843 | 199/300 = 0.663 [0.610, 0.717]; on bash2≠bash: 166/266 = 0.624 |
| rotated `(i+10) mod 300` (false positives) | 9/295 = 0.031 [0.014, 0.051], 5 errors | 2/300 = 0.007 [0.000, 0.017] |

Findings:

- **Task 104 fails even with the gold command, in both modes.** `openssl enc -aes-256-cbc …`
  uses a random salt, so `out.enc` hashes differ between the two containers. The task cannot be
  solved by design. This is a benchmark property, independent of the host.
- **Every benchmark error is the same Ollama error** ("the input length exceeds the context
  length"), in embed mode only:
  - alt: tasks 91, 155, 200, 231, 254;
  - rotated: tasks 67, 77, 226, 231, 236.

  Cause: icalfa truncates outputs to 1,000 characters, but these outputs are still more than
  512 tokens long. Ollama 0.40's legacy `/api/embeddings` endpoint rejects such input instead
  of truncating it. The error is deterministic, so the retries also failed.
- **The wrapper worked as intended.** Plain icalfa would have scored these tasks 0 silently.
  The errors-as-wrong numbers are in `summary_embed.json`.
- **Open decision:** how to handle embed inputs longer than 512 tokens.

## 2026-11-26: truncating embedding proxy (team decision: "Proxy con troncamento")

| # | What | Command | Result |
|---|---|---|---|
| 46 | Proxy | `ollama_truncate_proxy.py --listen 127.0.0.1:11434 --upstream http://127.0.0.1:11435`; Ollama moved to 11435 | — |
| 47 | Proxy checks (7 short texts plus one long text, against the real Ollama) | ad-hoc script | proxy output equals the legacy endpoint byte for byte; cos(legacy, `/api/embed`) ≥ 1 − 1e-15; max pairwise similarity difference 3.1e-9; the long text gives HTTP 500 on the legacy endpoint and a 1024-dim vector through the proxy |
| 48 | Sensitivity with a long-context embedder (bge-m3) | `ollama pull bge-m3` | **abandoned at the team's request** (the proxy run is enough). Download stopped, partial blobs deleted, override option removed |
| 49 | **Embed re-score through the proxy** (fresh dir `judge_validation_trunc`; predictions byte-identical to the first run; tfidf copied, since it does not depend on Ollama) | `validate_benchmark score --modes embed` | 21:43–22:05 UTC (~22 min), **0 benchmark errors**. 633 embedding calls during the run; 11 truncated (12 in total, including 1 from check #47) |

Final embed numbers, with the proxy (they supersede the embed column of entry 45):

| set | embed |
|---|---|
| gold | 299/300 = 0.997 [0.990, 1.000] |
| alt (bash2) | 258/300 = 0.860 [0.820, 0.897]; on bash2≠bash: 225/266 = 0.846 [0.801, 0.887] |
| rotated (false positives) | 9/300 = 0.030 [0.013, 0.050] |

**The previously errored tasks resolved as follows:**

- alt: 91 → 1, 155 → 1, 200 → 0, 231 → 1, 254 → 1;
- rotated: 67, 77, 226, 231, 236 → 0.

**Run-to-run reproducibility (legacy run vs proxy run).** Over the 885 task scores that were
`ok` in both runs, exactly **1 changed**: alt task 23. Its gold is `uptime` and its prediction
`uptime -p`; `uptime` prints the clock, the uptime and the load, so its embedding similarity
depends on when it runs. Time-dependent outputs are a small source of measurement noise.

The commits from this point on are on `main`. The remote feature branches were deleted after
the merge, and the team asked for commits on `main`. Nothing has been pushed.

## 2026-11-27: checks after feature/sft (training and full evaluation by the data/SFT owner)

`main` was fast-forwarded to `d0cb1b6`. This brought feature/sft: the SFT trainer, final
aligned splits, the full evaluation of the base, curated, control and factorial arms on Linux,
and `docs/sft/report.md`.

| # | What | Command | Result |
|---|---|---|---|
| 50 | Scratch environment recreated (previous scratch was wiped) | venv with datasets 5.0.1, tokenizers 0.23.3, bashlex 0.18, six 1.17.0, icalfa 0.3.6 (integrity OK); `fetch_nl2bash.sh` at `d6b9f5bd` | ok |
| 51 | Rebuild the final splits | `prepare_nl2bash_data.py download` + `build --out-dir ~/Documents/miniple-nl2bash-data/processed_final`. The first build **refused** the stale `a99cb57` `alfa_test.csv` (expected hash `fba60f…`); the download was then re-run correctly | all 9 files match `data_splits.EXPECTED_SHA256` (dev 526, curated 27,899, control 24,777; test_alfa 15,023 / 6,299 tokens, equal to `alfa_icalfa`) |
| 52 | Tests | `python -m unittest discover -s eval_nl2bash/tests -t .` (real template incl. `render_prompt`, final splits, real bashlint) | **62/62 pass, 0 skipped** |
| 53 | Audit on the final arms | `audit_training_arms --out-dir <scratch>`, copied to `results/data_audit/` | byte-identical to feature/sft's (`audit_matches.jsonl` `f4cf9a4c…`, `audit_summary.json` `68042371…`). Union of tasks touched by either arm: ALFA 12, NL2Bash 155, dev 108. 0 exact matches. Replaces the pre-alignment audit (entry 35) |
| 54 | Few-shot provenance vs the final splits | ad-hoc check against the split manifest | 4/5 in final `train_clean`; `alfa:train:027786` is a retired val ID, removed by the final pipeline (`eval_id_val`); none flagged near test or dev. Prompt unchanged (the base run used it). The sentence in `docs/sft/report.md` §VII-A was corrected accordingly |

**Still open:**

- **Model `embed` runs did not use the proxy.** They used the legacy endpoint on Linux, with
  benchmark errors of 3, 7 and 3 (curated, control, base) and 8 and 5 (factorial arms). Fix:
  re-score only those tasks through the proxy on the same host.
- **Judge validated on a different host.** It ran on macOS/arm64; the models were scored on
  Linux/x86_64.

## 2026-11-29: reproducible chat inference (Track E minimum evidence)

| # | What | Command | Result |
|---|---|---|---|
| 55 | `chat_infer.py` | `python -m eval_nl2bash.chat_infer --checkpoint <sft.pt> --nl "…"`, also `--file`, `--interactive`, `--out` | Uses the same SFT prompt (`render_prompt`, cross-checked), greedy decoding, 128 tokens, stop at `<|assistant_end|>`, and the same post-processing as `generate_predictions` (`run_batches` and `postprocess_sft` are reused). CUDA uses KVGenerator; CPU/MPS use a portable no-cache FP32 loop, for demos only. Commands are printed, never executed. Base checkpoints are refused without `--allow-non-sft` |
| 56 | `generate_predictions.run_batches` | — | `max_new_tokens=None` now skips the fixed-length check, for the early-stopping portable path. The CUDA path still checks the length |
| 57 | Tests | `python -m unittest discover -s eval_nl2bash/tests -t .` (real template, final splits, real bashlint) | 67/67 pass, including 5 new chat-inference tests: scripted-model stop handling, prompt hash and method, determinism, refusal of a non-SFT checkpoint, CLI JSONL. MPS backend on the M5 checked on a tiny model; same tokens as CPU |

**Not checked:** a real SFT checkpoint was not run through `chat_infer` here. The checkpoints
are on the training host, and the CUDA path needs a GPU.

## 2026-11-29: commit-hash map after the history rewrite

This ledger cites some pre-rewrite hashes. The old→new map is in
`docs/sft/experiment-ledger.md`, Appendix. Trees are identical.

## 2026-11-29: human calibration tool (no labels yet)

| # | What | Result |
|---|---|---|
| 58 | Rubric frozen | `calibration/RUBRIC.md` written and committed before any label. Labels are 1 / 0 / ?; annotators are blind to model and judge; two independent annotators, then adjudication; predicted commands are never run on the host |
| 59 | `human_calibration.py` | `sample` (stratified by embed × tfidf, proportional with a floor, seed 1337, dedupe of identical task+prediction, benchmark errors excluded); `label` (resumable CLI); `analyze` (weighted agreement, sensitivity, specificity, precision, kappa with stratified-bootstrap CIs; inter-annotator kappa; adjudication list; per-model human estimate; INCOMPLETE flag) |
| 60 | Design change before any labelling | The per-model estimator was first Horvitz-Thompson, which is unbiased but varies with how many of a model's units are sampled. A synthetic test showed it does not reproduce the judge when labels equal the judge. Replaced by a post-stratified estimator, which is exact in that case, with a documented fallback to the all-model stratum mean |
| 61 | Tests | 6 new tests on synthetic runs: allocation, blindness, determinism and freeze, dedupe, perfect-judge and census exactness, adjudication and unsure flow, resumable labelling. Full suite 73/73 pass |
| 62 | Dry run with real file formats | The `alt` and `rotated` judge-validation outputs used as two pseudo-models; `sample` (n = 40), `label` (2 demo labels), `analyze` (INCOMPLETE warning shown). Plumbing check only, not a calibration result |

**Not done at this stage:** real sampling and labelling. The SFT `predictions.jsonl` and `icalfa` score
files are on the training host and have not been received yet. (Completed later; see entries 63 onward.)

## 2026-12-04: Linux results received; calibration sample drawn; main-arm curves

The data/SFT owner pushed `eval_for_simone.tgz` (sha256 `7bb22942…3cee`) and
the historical status report (kept locally, no longer part of the submitted tree).
The archive was unpacked outside the repository.

| # | What | Result |
|---|---|---|
| 63 | Independent recomputation of the Linux proxy `embed` scores (`icalfa_proxy`) | Agrees with the owner's summary: base 6/300, curated 81/300, control 79/299 (task 185 icalfa bug), quality-only 72/300, cap-only 72/300. `judge_backend = ollama-truncate-proxy/1` in every preflight and summary; the predictions match their `.meta.json` hashes |
| 64 | Curated vs control, proxy `embed` | 80 vs 79 on 299 shared tasks, discordant 31/30, exact McNemar p = 1.000 (tie, unchanged) |
| 65 | Legacy-vs-proxy flips among tasks scored ok in both runs | 11 in total: base #291; control #80, #140, #204; quality-only #176, #177, #185, #186, #199, #204; cap-only #204. The causes are time-relative `find` predicates (`-ctime`, `-mtime`, `-atime`), network (`dig`) and destructive commands on `/system`. This is judge run-to-run noise, about 0.7% of paired scores |
| 66 | Judge validation on Linux with the proxy (recomputed) | gold 299/300 for both judges; bash2 255/300 (embed) and 197/300 (tfidf); rotated 10/300 and 2/300; 0 benchmark errors |
| 67 | `chat_infer` reproduction (recomputed from the owner's files) | 221/300 against the report predictions (cold cache); warm-cache `chat_infer` against a fresh `generate_predictions` rerun 300/300, twice. Report against the rerun: **232/300**. Compiled BF16 greedy decoding is not bit-reproducible across kernel-cache states, so reported accuracies are a single draw. Not yet quantified: an icalfa score of the rerun predictions |
| 68 | `human_calibration.sample` options `--embed-subdir` / `--tfidf-subdir` | Added before any label: embed is read from `icalfa_proxy`, tfidf from `icalfa`. Test added |
| 69 | **Calibration sample drawn** | `sample --run curated --run control --n 100 --min-per-stratum 15 --seed 1337 --embed-subdir icalfa_proxy`. Population: 565 units (curated 300 rows, control 299; 1 excluded benchmark error). Strata 422 / 4 / 52 / 87 (embed0-tfidf0 / embed0-tfidf1 / embed1-tfidf0 / embed1-tfidf1); allocation 66 / 4 / 15 / 15. The rubric sha256 `43e31297…` matches the committed file |
| 70 | Commitment of the hidden files | `key.jsonl` sha256 `5affc7622a081651775b78e0ece13a7c0be1ec246259480e39ab23c9e6f6dc51`; `population.jsonl` sha256 `117cdd080fcacb39dea73eea70e97a12172db6014f4865f2a63ec518e94c4775`. Both are kept outside the repo until both annotators finish. The blind `to_label.csv` and `design.json` are in `results/calibration/`. The local file has CRLF line endings (sha256 `08d165d0…137a`); `.gitattributes` stores it with LF (sha256 `8e57e745…e32e`), same content. The committed `design.json` has host paths shortened |
| 71 | Main-arm curves | `plot_sft_curves.py` writes `docs/sft/figures/main_arms_curves.png` and `.csv`: dev CE and training loss against assistant tokens; curated replay of updates 601-620 shaded. Final dev CE 1.0268 / 0.9599, as in the report's Table IX. Palette validated (CVD ΔE 26.6); orange is below 3:1 contrast, so the lines are direct-labelled and the data ships as CSV |

## 2026-12-04: report updated to the proxy re-score

| # | What | Result |
|---|---|---|
| 72 | `proxy_rescore_stats.py` | Reads the Linux runs (legacy embed, proxy embed, tfidf) and reuses `scripts/analyze_factorial.py` (exact McNemar, bootstrap seed 1337, 10,000 resamples). It first recomputes the legacy factorial interaction and stops unless it gets +6.92 pp [−1.04, +14.88] on 289 tasks: reproduced. Output `docs/sft/eval/proxy_rescore.json` |
| 73 | Proxy embed, paired | Curated vs control 80 vs 79 on 299 (p = 1.0); curated vs base 81 vs 6 on 300; control vs base 79 vs 6 on 299 (both p < 1e-17) |
| 74 | Proxy embed, factorial | 299 common tasks (only control #185 missing). Interaction +5.35 pp [−2.34, +13.04], includes zero; TF-IDF on the same 299 tasks +9.36 pp [+3.01, +16.05] |
| 75 | `docs/sft/report.md` | Proxy embed is now the primary judge everywhere it was re-scored (abstract, Tables XI, XIII, XV, XVIII, XX, XXII, conclusion); legacy values kept and labelled. New Figure 1 (main-arm curves; factorial figures renumbered 2-3). VII-F: Linux judge validation (Table XIV-b) and a placeholder for the human calibration. New VII-G: proxy, judge noise (11/1474 flips), generation non-reproducibility (232/300). Tables XXIV-XXV, the ensemble section and the `shorter` selector stay on the legacy endpoint and say so |

**Not done at this stage:** the human-calibration paragraph in VII-F (and limitation 15) waits for both label files. (Completed later in this ledger.)

## 2026-12-07: generation spread of the curated checkpoint; host paths removed from the report

Host: macOS/arm64, Docker Desktop with the arm64 icalfa images, Ollama 0.40.18
(`mxbai-embed-large` 468836162de7) on :11435 behind `ollama_truncate_proxy.py` on :11434,
Python 3.11.4, icalfa 0.3.6.

| # | What | Result |
|---|---|---|
| 76 | Three curated generations from `eval_for_simone.tgz` | report `predictions.jsonl`; `env/generate_predictions_rerun.jsonl`; `curated/chat_infer_check.jsonl` (cold cache, no `index` field: aligned by row, every `nl` checked equal). Pairwise identical predictions 232 / 221 / 260, as in entry 67 |
| 77 | Scored with `icalfa_scorer`, `embed` (proxy) and `tfidf`, one uninterrupted pass each | 0 benchmark errors in all six passes. `embed` 82 / 86 / 86 of 300; `tfidf` 55 / 56 / 54. Spread 1.33 pp and 0.67 pp. Exact McNemar, `embed`: 1/5 (p = 0.219), 2/6 (p = 0.289), 3/3 (p = 1.0). No score change on an identical prediction. The proxy truncated 11 of 1,103 embed requests, 0 upstream errors |
| 78 | Cross-host check | The report predictions score 82/300 here and 81/300 on Linux (`embed`, proxy); only task #111 differs |
| 79 | `generation_variability.py` | Writes `docs/sft/eval/generation_variability.json`; reuses the factorial's McNemar |
| 80 | `docs/sft/report.md` | New Table XIV-c and paragraph in VII-G; one sentence in VII-D (the 80 vs 79 gap is below the 4-task generation spread); limitation 5 updated; command and artifact rows added. The nine `/home/<user>/...` interpreter paths in Appendix B are replaced by `$DATA_PYTHON` / `$PYTHON` |

**Limit:** only the curated arm was regenerated; the other arms' spread is assumed similar, not measured.

## 2026-12-07: both calibration label files in; adjudication pending

| # | What | Result |
|---|---|---|
| 81 | Label files frozen before unblinding | `labels_simone.csv` 100 items (item053 corrected by an appended row, mis-key; last row wins), local sha256 `aa7a16e7…2779`, LF `16e3c593…b749`. `labels_luca.csv` 100 items, received by direct message, local sha256 `ffd138ee…c18d`, LF `bb8349d4…2459`. Neither annotator saw the other's labels or any judge score before finishing. 0 unsure labels |
| 82 | Hidden files checked before use | `key.jsonl` and `population.jsonl` match the sha256 committed in entry 70. (They had been evicted to iCloud; restored with `brctl download` before hashing.) |
| 83 | `analyze` before adjudication | Raw agreement 89/100; inter-annotator Cohen's kappa **0.675**. 11 disagreements: item013, 014, 022, 028, 030, 040, 042, 052, 053, 072, 099 (8 Luca 1 / Simone 0, 3 the other way). Judge metrics are flagged INCOMPLETE until adjudication and are not reported |
| 84 | Adjudication sheet | Blind: request, references, prediction, both labels and notes; no model, no judge outcome. Final labels go to `adjudication.csv` with a one-line reason each |

## 2026-12-07: pre-registration of the seed replication and of IFEval (no result exists yet)

Decided by the team on 2026-12-07: run both. Written before any new checkpoint is trained.

| # | What | Result |
|---|---|---|
| 85 | **Seed replication, design (frozen)** | Arms: curated and control only. New seeds **1338, 1339, 1340, 1341** (with 1337: five per arm). Same splits (dev 526, curated 27,899, control 24,777), launcher, hyperparameters and environment as seed 1337 (report Appendix B); each run uninterrupted, `OUT_DIR=runs/sft_<arm>_s<seed>`; the checkpoint is `best_dev.pt` (lowest dev CE), as before. Each checkpoint is evaluated with the full `run_all.sh sft`, with the truncating proxy running, so `icalfa/` holds proxy `embed`. No seed is added, dropped or replaced after results are seen; a crashed run is restarted from scratch with the same seed and recorded |
| 86 | **Seed replication, analysis (frozen)** | Primary outcome: ALFA `embed` accuracy, benchmark errors excluded, one value per checkpoint. Primary estimate: mean(curated) − mean(control) over the five seeds, Welch 95% t-interval, seed as unit (`seed_summary.py`). Secondary: two-level bootstrap (tasks, then seeds within arm; 2,000 resamples, seed 1337) on tasks `ok` for every checkpoint; the same Welch interval for `tfidf`, exact, template, syntax, ALFA CE, dev CE, the four retention tasks, L2 CE and the four IFEval metrics. Reading rule: if the primary interval includes 0, the report says the arms are not distinguishable at this sample size and gives the interval as the bound on the effect; no claim of a difference otherwise |
| 87 | **IFEval protocol (frozen)** | `ifeval_eval.py`: `google/IFEval` revision `966cd895…8e84`, all 541 prompts / 834 instructions; scoring by lm-evaluation-harness `tasks/ifeval/utils.process_results` at the pinned commit; greedy, `max_gen_toks` 1280; SFT prompt = training chat template; base prompt = `<|bos|>` + raw prompt (zero-shot, as the harness without a chat template). Longest prompt 365 tokens, so prompt + 1280 fits the 2,048 context for every item. Prompt-level and instruction-level accuracy, strict and loose, reported separately. Models: base, and curated and control at all five seeds. Contrasts: each SFT arm (seed 1337) vs base, exact McNemar on prompt level and a prompt-clustered bootstrap on instruction level; curated vs control by the Welch interval of entry 86 |
| 88 | **IFEval trivial floors (computed now, no model involved)** | Empty response: 0/541 prompts, 0/834 instructions (the harness scores an empty answer as failing). Echo of the prompt: prompt-level strict 134/541 = 24.77%, instruction-level strict 300/834 = 35.97%; loose 162/541 = 29.94% and 344/834 = 41.25%. Any model number must be read against the echo floor |
| 89 | Code and tests | `ifeval_eval.py` (`generate`, `score`, `compare`) and `seed_summary.py` (Welch with its own t distribution, two-level bootstrap; reads `embed` from `icalfa_proxy/` when present, refuses a non-proxy `embed`). 13 new tests; suite 87 run, 84 pass, 3 skipped (need NL2Bash checkout / processed splits). Smoke run of `seed_summary` on the seed-1337 pair: curated 0.270, control 0.264, two-level CI [−4.68, +5.35] pp with one seed per arm |

## 2026-12-07: calibration adjudicated and analysed; report updated

| # | What | Result |
|---|---|---|
| 90 | `adjudication.csv` received from the annotators (sha256 `ad3283b2…2649`) | 11 rows, exactly the 11 disagreements of entry 83; labels 1 for item013, 022, 028, 030, 042, 099 and 0 for item014, 040, 052, 053, 072; no notes. Decided jointly on the blind sheet of entry 84 |
| 91 | `human_calibration.analyze`, complete (0 unlabelled, 0 pending, every stratum labelled) | Planned metrics (population-weighted, 95% stratified bootstrap, 2,000 resamples, seed 1337): `embed` agreement 0.839 [0.774, 0.900], sensitivity 0.711 [0.545, 0.900], specificity 0.872 [0.827, 0.917], precision 0.584 [0.409, 0.742], κ 0.539 [0.353, 0.708]; TF-IDF 0.866, 0.568, 0.942, 0.712, κ 0.552 [0.346, 0.748]. Per-model human estimate: curated 0.191, control 0.283 (judges `embed` 0.270 / 0.264, TF-IDF 0.187 / 0.171). **Added after the labels were in (post hoc):** a stratified-bootstrap CI for each model's human estimate and their difference, in `human_contrasts()`: curated [0.110, 0.274], control [0.190, 0.393], control − curated +0.092 [+0.0003, +0.193] |
| 92 | Robustness of the post-hoc difference (not in the tool; scratch computation) | Each annotator's own labels, no adjudication: Luca +0.053 [−0.045, +0.162], Simone +0.027 [−0.069, +0.122]. The adjudicated difference is driven by the embed0-tfidf0 stratum (weight 422/66): human-accepted 3/28 control-only, 0/33 curated-only, 2/5 shared units. Read as no support for a curated advantage, not as a control advantage |
| 93 | Hidden files released | Both annotators finished, so `key.jsonl`, `population.jsonl`, `adjudication.csv` and `calibration.{json,md}` are now in `results/calibration/`; key and population sha256 equal entry 70. Re-running `analyze` on the repo folder gives byte-identical `calibration.{json,md}` |
| 94 | `docs/sft/report.md` | VII-F: placeholder replaced by the calibration method, Table XIV-d (judges vs humans) and Table XIV-e (per-model human estimate), with the post-hoc caveats of entries 91-92. One sentence each in the abstract and the conclusion; limitation 15 rewritten; command and artifact rows added |
| 95 | Tests | `python -m unittest discover -s eval_nl2bash/tests -t .`: 87 run, OK, 3 skipped |

## 2026-12-07: stale statements fixed

| # | What | Result |
|---|---|---|
| 96 | Full test suite with no skips | `NL2BASH_ROOT=<fetch_nl2bash.sh checkout at d6b9f5bd…> MINIPLE_NL2BASH_DATA=<processed_final> python -m unittest discover -s eval_nl2bash/tests -t .`: 87 run, OK, 0 skipped. Report limitation 12 and the README status line said 62; now 87 |
| 97 | README calibration status | Was "sample drawn, key outside the repo" (2026-12-04); now "complete", with the file list, the reproduce command and the post-hoc note of entry 91 |

## 2026-12-08: five-seed replication and IFEval results

The data/SFT owner committed `seeds_ifeval.tgz` to the repository root (commit 8237b12). The
archive was unpacked outside the repository, and every number below was recomputed here from
its raw files. The owner's own summary was used only as a cross-check.

| # | What | Result |
|---|---|---|
| 98 | **IFEval scoring made deterministic** | Re-scoring the same responses gave different counts. Curated seed 1337 scored 58/59/59 prompts strict over three runs, and 9 of 11 checkpoints differed by 1–2 items from the owner's scoring. Causes in the pinned harness: `langdetect` is unseeded, which affects the `change_case:*` and `language:response_language` checks. `build_description` also draws a random parameter for invalid document values; `letter_frequency` does this for a non-ASCII letter. Fix in `ifeval_eval.score_rows`: `langdetect.DetectorFactory.seed = 0`, and `random.seed(key)` before each document. The checking rules are unchanged. After the fix, three re-scores are byte-identical. New test `test_scoring_is_deterministic`, built on real responses whose detected language changes between unseeded calls; it fails on the old code. The echo floor moves from 134 to 135 prompts (24.95%) and from 300 to 301 instructions (36.09%), superseding entry 88. Loose: 161/541 and 342/834 |
| 99 | Archive checks | sha256 `6a5c4514…13d9` matches the owner's message; 426 files, no `.pt`. The seed-1337 curated/control `predictions.jsonl` and `scores_*.jsonl` are byte-identical to the 2026-12-03 Linux files (entry 63). All eight new `icalfa/summary_embed.json` files record `judge_backend = ollama-truncate-proxy/1`, with 0 `embed` benchmark errors |
| 100 | Training runs | The eight `run_config.json` files differ only in `seed` and `out_dir`, plus split-derived fields and the commit hash. `curated_s1338` ran at 0e806e2, the others at 0691f71; the two differ in docs only. Hyperparameters match report Table VIII: micro-batch 8 × 4, LR 1e-4 / 2e-4, warmup 50, BF16, max length 2,048. Each `metrics.jsonl` ends with `event=complete` and one epoch (872 / 775 updates). Control seed 1338 was interrupted at about update 90 and restarted from scratch; the owner says the metadata is kept in `runs/interrupted/` on the host, not in the archive. Active training time 0.782 GPU-h for the eight runs |
| 101 | **Primary seed analysis (entry 86)** | `embed`: curated 25.20% (SD 1.30), control 23.95% (SD 2.49). Welch curated − control **+1.25 pp [−1.82, +4.32]**, df 6.0, p = 0.358. Two-level bootstrap on 299 common tasks: +1.07 pp [−3.01, +5.15]. Identical to the owner's numbers. Reading rule: not distinguishable. Seed 1337 was the best (curated) and second-best (control) seed |
| 102 | Secondary seed outcomes (Welch, unadjusted) | TF-IDF +0.32 pp [−2.86, +3.51]; exact, template and syntax all include 0. Control is reliably better on ALFA CE (+0.0380 [+0.0264, +0.0496]), dev CE (+0.0755 [+0.0674, +0.0836]), L2 CE (+0.1201 [+0.0929, +0.1473]) and HellaSwag (−0.47 pp [−0.69, −0.25]). PIQA and ARC include 0 |
| 103 | **IFEval (entry 87), deterministic re-score** | Prompt-level strict: base 73/541 = 13.49%; curated mean 13.01% (SD 1.71); control 13.31% (SD 0.43). Instruction-level strict: 23.74%, 24.56%, 24.48%. All are below the echo floor. Pre-registered contrasts: curated s1337 vs base 58 vs 73, McNemar 42/57, p = 0.159, instruction-level −1.4 pp [−5.1, +2.3]; control s1337 vs base 76 vs 73, 53/50, p = 0.844, +1.0 pp [−2.8, +4.8]. Curated vs control over seeds (Welch): prompt strict −0.30 pp [−2.39, +1.80], instruction strict +0.07 pp [−1.92, +2.07]. **Not pre-registered**, reported as a caution: seed 1337 alone gives curated vs control 58 vs 76, p = 0.011, a difference that does not hold across seeds. Descriptive: SFT answers are single-line for 540–541 of 541 prompts; base hits the 1,280-token limit on 481/541. At seed 1337, curated passes 27/28 "fewer than N sentences" and 2/58 "at least N" length instructions |
| 104 | Report, README and outputs | New report Sections VII-H (Tables XIV-f, XIV-g) and VII-I (Table XIV-h). Updated: abstract, evidence status, VII-D, Table XV, IX-D, the deviations paragraph, limitations 1, 2, 12, 14 and 15, conclusion, commands and artifacts. Outputs: `docs/sft/eval/seed_summary.json`, computed with the re-scored IFEval files substituted; `results/ifeval/{base,curated_s*,control_s*}.json`; the floors; `results/ifeval/compare/`. Tests: 88 run, OK, 0 skipped (with `NL2BASH_ROOT` and `MINIPLE_NL2BASH_DATA`) |

## 2026-12-08: full read-through of the report; correction to entry 100

| # | What | Result |
|---|---|---|
| 105 | **Correction to entry 100: training kernels differ from seed 1337** | Entry 100 compared the eight new `run_config.json` files with each other and with the hyperparameters of Table VIII, but not with the backend row. All eight resolved `attn=auto`/`loss_backend=auto` to **FlashAttention 2.8.3.post1 + Liger**, while the seed-1337 runs used SDPA + chunked CE (`result_curated.json`: "No torch.compile; SDPA attention; chunked loss backend"). This breaks the "same environment" clause of entry 85. Both arms are affected equally, so each seed's arm comparison is under one backend; seed and backend are confounded only for 1337. **Sensitivity check, not pre-registered** (Welch on the four FlashAttention seeds): `embed` +1.42 pp [−2.18, +5.01], p = 0.33; TF-IDF 0.00 [−3.48, +3.48]; dev CE +0.0777 [+0.0683, +0.0870]; ALFA CE +0.0380 [+0.0240, +0.0520]; L2 CE +0.1215 [+0.0881, +0.1550]; HellaSwag −0.53 pp [−0.78, −0.27]; IFEval prompt strict +0.46 pp [−1.59, +2.52]. Same conclusions. Per seed, curated − control has the same sign at all five seeds for dev CE, ALFA CE, L2 CE and HellaSwag |
| 106 | Read-through fixes in `docs/sft/report.md` | Header date and code state; contributions 7–8 (calibration, seeds, IFEval). VI-D: worse dev CE at every seed. Table XIV control PIQA 63.76 → 63.77, matching Table XXI and the exact 0.637650. Retention paragraph, IX-A and IX-B: which seed-1337 differences hold across five seeds. New VII-H deviation paragraph; the "optimistic by 1–2.5 pp" sentence no longer attributes the gap to seed variation alone. Table XV note and factorial caveat: seed SD vs single-component contrasts. IX-C: 289 → 299 (proxy) for the primary interaction. Limitation 1 (backend), limitation 12 (date). Table XVI seed and backend rows. Seed launcher command. Cost: total at least 4.17 GPU-h. Conclusion: missing "and", and the seed caveat on the static metrics. Seed-1337 values in Tables XI and XIV re-checked against `seed_summary.json`: all match |

## 2026-12-16: spec review follow-ups (near duplicates, IFEval prompt, result records)

A review of the work against the Track E text raised four points. Three are handled here; the fourth (a dedicated pre-registered prompt set with rubric) was judged covered by the frozen ALFA test and its `icalfa` scoring protocol, and no new artefact was made for it.

| # | What | Result |
|---|---|---|
| 107 | **Near-duplicate removal made explicit** | No data or split changed. Report II-C, III-F and limitation 7 now state that the word-token thresholds (prompt 0.80, command 0.90) are the declared definition of near duplicate for the training pool; that near-duplicate removal is applied against the held-out data, while inside the training pool only exact normalized duplicate pairs are removed (`data_pipeline.decontaminate.deduplicate_exact_pairs`); and that the stricter character-3gram audit's residual neighbours were kept and measured. The audit-clean `embed` (proxy) result is now quoted in III-F: curated 76/288 = 26.39%, control 74/287 = 25.78%, base 6/288 = 2.08% |
| 108 | **IFEval prompt prefix disclosed** | `ifeval_eval.py` gives SFT checkpoints the training chat template, so every IFEval prompt starts with `Write a bash command for: ` (frozen in entry 87; unchanged). Report abstract, VII-I, limitation 2 and the conclusion now say so, and no longer attribute the Bash-style answers to the fine-tuning alone: fine-tuning and prefix are confounded, and no run without the prefix was made. `docs/sft/eval/README.md` and report VII-I document the prompt for both model kinds. No IFEval number changed |
| 109 | **Result records brought up to date** | New `update_result_records.py` copies the proxy re-score (`metrics.icalfa.embed_proxy`, primary; the legacy `embed` block is kept with `superseded_by`), the seed replication, the seed-1337 IFEval scores with base and echo floor, and the human calibration into `docs/sft/eval/result_{curated,control}.json`, reading every number from the committed artefacts. Out-of-date limitations (single seed, legacy endpoint, no human evaluation) are rewritten and the IFEval-prefix limitation is added; all other fields are unchanged. `--check` reports stale records; `tests/test_result_records.py` (3 tests) fails if the records drift from the artefacts. `python -m unittest discover -s eval_nl2bash/tests -t .` on the macOS host: 91 run, OK, 30 skipped (torch/tokenizers/lm_eval/data checkout not installed on this host) |
