# eval_nl2bash: NL→Bash evaluation for MiniPLE track E

This is the evaluation pipeline for the SFT of `baselines/50b/final_l3_mix.pt` on
[NL2SH-ALFA](https://huggingface.co/datasets/westenfelder/NL2SH-ALFA)
(Westenfelder et al., NAACL 2025, arXiv:2502.06858). It has three stages, and
files connect them:

1. **Generation** (GPU): checkpoint → `predictions.jsonl` (`generate_predictions.py`).
2. **Offline scoring** (CPU + Docker): `predictions.jsonl` → per-example scores
   (`icalfa_scorer.py`, `classic_metrics.py`).
3. **Report**: metrics → tables and plots (`report.py`).

## Status (2026-11-26)

| phase | code | CPU tests | run on real models |
|---|---|---|---|
| 1 benchmark + judge validation | done | pass | **not run**: needs Linux + Docker + Ollama |
| 2 leakage + validation split | done | pass | **done**; splits frozen |
| 3 masked loss | done | pass; real-template test available when `torch` is installed | **not run**: needs a checkpoint |
| 4 generation | done | pass; both real-template tests available when `tokenizers`/`datasets` are installed | **not run**: needs CUDA and a checkpoint |
| 5 classic metrics | done | pass, with the real bashlint | oracle sanity check only (below) |
| 6 retention + report | done | pass, on fabricated fixtures | **not run** |

`ChatTemplate.render_prompt(nl)` is now present in `data_pipeline.chat`. The evaluation
still cross-checks it against the fallback prefix (`encode(nl, "x")` truncated after 32762)
on every prompt; the tests cover all 300 test prompts when the local ALFA data is available.

## Full run on the Linux / 3090 host

```bash
# data_pipeline.chat is in this checkout after the feature/data merge.
export PYTHONPATH="$PWD"
bash eval_nl2bash/fetch_nl2bash.sh ../nl2bash_ext
python scripts/download_checkpoints.py --checkpoint 50b
python -m unittest discover -s eval_nl2bash/tests -t .
bash eval_nl2bash/run_all.sh base baselines/50b/final_l3_mix.pt runs/eval_nl2bash/base ../nl2bash_ext
bash eval_nl2bash/run_all.sh sft <sft_checkpoint.pt> runs/eval_nl2bash/sft ../nl2bash_ext
python -m eval_nl2bash.report --base-dir runs/eval_nl2bash/base --sft-dir runs/eval_nl2bash/sft \
    --judge-validation runs/eval_nl2bash/phase1/judge_validation --out-dir runs/eval_nl2bash/report
```

- The unit tests must report **0 skipped** before any reported run. The skipped tests are the
  ones that exercise the real `ChatTemplate`.
- `run_all.sh` skips any step whose output already exists.
- The GPU steps are generation, the masked loss, the full 4-task suite and the L2 CE. Their
  duration has not been measured. Ask before any GPU job that may exceed 30 minutes.
- Checkpoint selection: run `python -m eval_nl2bash.val_curve --checkpoint-dir <sft run dir>
  --out-dir <dir>`. It uses **validation only**.

`LEDGER.md` records every attempt, including failed ones.

## Phase 2: leakage and validation split

`leakage.py` (exact and near-duplicate matching) and `make_splits.py` produce the frozen files
in `splits/`. The rules, thresholds and numbers are in [`splits/README.md`](splits/README.md).
The training set is all train ids minus `splits/val_ids.json` minus
`splits/train_exclude_ids.json`, at the pinned dataset revision. The SFT data
pipeline (`prepare_nl2bash_data.py`) additionally removes every NL2Bash/ALFA row
that is an exact or character-3gram near duplicate of those val+exclude rows.

```bash
python -m eval_nl2bash.make_splits --out-dir eval_nl2bash/splits
python -m unittest eval_nl2bash.tests.test_splits -v
```

## Phase 3: masked loss

`masked_loss.py` builds sequences **only** with `tmpl.encode`. It applies the SFT loader's
shift (`x = ids[:-1]`, `y = labels[1:]`), computes full-vocabulary logits, and calls
`F.cross_entropy(..., ignore_index=-1)` explicitly. The loss is a token-weighted mean over the
split, in nats.

- `val_loss.py --checkpoint C --split val|test` writes CE, perplexity, supervised tokens,
  non-padding input tokens and per-example (sum, count) pairs for the bootstrap CIs.
- `val_curve.py` produces the validation curve over a checkpoint directory.
- Tests (`tests/test_masked_loss.py`) cover:
  - the mask/label contract;
  - the shift: the first target is the first command token, the last target is 32763, and no
    prompt token is ever a target;
  - equality with a hand-computed `F.cross_entropy` on a padded batch;
  - a token-weighted mean, not a mean of per-example means;
  - invariance to batch size and padding;
  - the special-token ids against `tokenizer.json`.

## Phase 4: generation

`generate_predictions.py` runs greedy decoding with `KVGenerator`, `max_new_tokens=128`, for
both models.

- **Batching.** `KVGenerator` needs equal-length prompts, so prompts are grouped by token
  length. Each chunk is padded to the batch size with copies of a prompt, and those copies are
  discarded.
- **SFT prompt.** The prefix comes from `prompting.sft_prompt_ids`. Generation stops at
  `<|assistant_end|>`.
- **Base prompt.** The base model gets the frozen 5-shot plain-text prompt in
  `prompts/base_fewshot.json` (created by `make_fewshot.py`; examples come from the training set
  only). Generation stops at the end of the line or at `<|bos|>`.
- **Output.** The JSONL rows have the fields `index, nl, bash, bash2, difficulty, prediction,
  raw_output, no_stop, multiline, stop_reason, model, checkpoint_sha256, prompt_hash, decoding`.
  A `.meta.json` file records the timings, the peak memory and the prompt provenance.

## Phase 5: classic metrics

`classic_metrics.py` computes three metrics:

- **Exact match**, against `bash` or `bash2`, after whitespace normalization.
- **Syntax validity**, with `bash --norc --noprofile -n` on stdin and an empty environment.
  This parses the command and never executes it, as a test checks.
- **Template accuracy**, with NL2Bash `bashlint` via `bashlint_adapter.py`:
  `tree_dist.one_match(..., ignore_arg_value=True)`, with the `collections` shim. NL2Bash
  (GPL-3.0) is fetched at commit `d6b9f5bd…` **outside** the repository with
  `fetch_nl2bash.sh`. None of its code is copied here.

bashlint's grammar knows 124 utilities; 51 of the 300 gold `bash` commands use none of them.
On those tasks the template comparison degenerates, so the summary also reports the covered
subset.

**Oracle sanity check**, run on macOS with bash 3.2: gold-as-prediction scores 1.000 on every
metric; bash2-as-prediction scores 1.000 (bash2 is itself a gold for exact match and template);
rotated predictions score EM 0.000 and template 0.000, with syntax 1.000.

## Phase 6: retention and report

- **Retention.** `run_all.sh` runs `scripts/evaluate.py` (all 4 tasks, no `--limit`) and
  `scripts/evaluate_loss.py` (batch 20) on each model. If the SFT checkpoint lacks the keys
  those scripts read, `make_eval_checkpoint.py` repackages it without touching the weights.
- **Report.** `report.py` builds:
  - the base-vs-SFT table, overall, by difficulty and without the revised rows, with bootstrap
    CIs;
  - exact McNemar tests on both icalfa judges;
  - the no_stop / multiline / empty counts;
  - the automatic error categories with examples;
  - the judge-validation table from phase 1;
  - `result_eval.json`, the evaluation fields of `templates/result.json`.

## Phase 1: the InterCode-ALFA benchmark

### Benchmark facts this code relies on

These were read from the icalfa 0.3.6 source.

- `icalfa.submit_command(index, command, eval_mode, eval_param)` returns 1 only when the reward
  is exactly 1.0. The reward is 0.01 plus three parts of 0.33 each:
  - the `git status` filesystem diff;
  - md5 hashes of the files that both commands changed;
  - output equality, or command identity, or a positive judge.
- The gold command is `gold` in `assets/datasets/nl2bash_fs_{1..5}.json`, which is HF `bash`.
  `gold2`/`bash2` is never used for scoring.
- Commands run as `/bin/bash -c "<cmd>"` (`/bin/sh` for image 5), with no escaping of `"`.
  This applies equally to the gold command and to the model command. It is part of the
  benchmark and we do not alter it.
- The model command gets a 10 s SIGALRM timeout. The gold command and the Ollama request have
  no timeout.
- When anything raises, icalfa prints `Benchmark Error: …`, deletes **all** `intercode*`
  containers and returns 0. On its own, an infrastructure failure looks like a wrong answer.
- Between tasks, state is reset only with `git reset --hard; git clean -fd` from `/`. Changes
  outside the tracked tree (and ignored paths) can persist.
- Container names are fixed (`intercode-bash-N_ic_ctr`, `…_ic_ctr_eval`), so evaluations must
  never run concurrently on one Docker daemon. The containers have network access and run as
  root.
- The images are built from `ubuntu:noble-20240429` with an unpinned `apt-get install`. Image
  contents therefore depend on the build date. We record image ids and creation times, and the
  cache is keyed on the image id.

### Dataset revision

The pinned revision is **`aa717c642bea32c8eca775d9a29108f405c90716`** (2025-04-06), set in
`nl2sh_data.py`.

**Why this revision.** Its test split is identical to the task data icalfa 0.3.6 scores
against: `nl`=`query`, `bash`=`gold`, `bash2`=`gold2` and difficulty match on all 300 rows. As a
result, every prompt we give the model is exactly the query icalfa evaluates.

**What the later revision changed.** The later commit `6cbd6af5` ("Fixes from 0penEye",
2026-02-28) revised test rows 38, 100, 150, 190 and 284 (details in `LEDGER.md`). The train
split was not changed. On that revision the alignment check fails (297/300 rows).

**Known flaw in task 100.** The query asks for lines "less than 20 characters", but icalfa's
gold uses 40. This is a known flaw of the benchmark, which we do not patch.

**Sensitivity result.** Every summary therefore also reports a sensitivity result on the 295
rows that were not revised (`excluding_revised_rows`).

**Integrity check.** `load_test()` checks a content hash of the 300 rows at the pinned revision.

### What the wrapper adds, without changing the scoring

`icalfa_scorer.py` calls the unmodified `submit_command`, one task at a time, in a child process
(`icalfa_worker.py`). On top of that:

- **Error vs wrong answer.** It captures icalfa's stdout. A `Benchmark Error:` line, a crash, or
  a watchdog kill (default `--task-timeout 300` s) is recorded as `benchmark_error` in
  `errors_<mode>.jsonl`. These are never recorded as a wrong answer.
- **Retries.** An errored task is retried up to `--max-attempts` (default 2) per invocation,
  after the containers are recreated.
- **Two accuracies.** The summary reports accuracy *excluding errors*, plus accuracy
  *errors-as-wrong*, which is what plain icalfa would return. It also reports the number of
  errors.
- **Resumable cache.** `cache_<mode>.jsonl` is append-only. Its key is (index, sha256 of the
  prediction, mode, eval_param, icalfa version, Docker image id). Re-running the same command
  resumes the run. Entries that are `ok` are reused; errored entries are retried.
- **Fresh containers per run.** At the start of every invocation the ten icalfa containers are
  deleted, and icalfa recreates them from the images. Images are built before the loop, using
  icalfa's own `bash_build_docker`.
- **Integrity check.** A preflight step checks that every installed icalfa file matches release
  0.3.6 (hashes in `env_info.py`, taken from the PyPI wheel/sdist). It checks that
  `index_to_img` matches our split table and that Docker is reachable. In `embed` mode it also
  checks that Ollama serves `mxbai-embed-large` on icalfa's legacy `/api/embeddings` endpoint.
- **One run at a time.** A lock file (`/tmp/icalfa_scorer.lock`, or `$ICALFA_SCORER_LOCK`)
  refuses a second concurrent scorer.

Judges:

- **Primary:** `embed`, with `eval_param=0.75`: cosine similarity of mxbai-embed-large
  embeddings (via Ollama) of the first 1,000 characters of each output, which must be > 0.75.
- **Secondary:** `tfidf`: the original InterCode method. It awards a fractional p3, so it gives
  1 only when the TF-IDF similarity rounds to 1.00.
- **Not used:** `openai` (needs a key) and `ollama` with llama3.1:70b (does not fit on one 3090).

### Policy decisions to disclose in the report

The scoring function is identical to icalfa's. These operational choices are ours:

1. Benchmark errors are retried and reported separately, instead of being silently scored 0.
2. Containers are recreated at the start of each scorer invocation. A resumed run therefore
   starts its remaining tasks from fresh containers, while an uninterrupted run carries
   non-git state across all tasks. For final numbers, prefer a single uninterrupted run.
3. A 300 s watchdog per task. icalfa itself would hang forever on a gold command or Ollama
   request that never returns.

### Commands (Linux evaluation host, repository root)

Docker and Ollama are installed by the operator. Docker must work without sudo. For Ollama,
follow the official instructions at https://ollama.com/download, then run `ollama serve`.

```bash
bash eval_nl2bash/setup_linux.sh runs/eval_nl2bash/env
python -m eval_nl2bash.check_alignment --out runs/eval_nl2bash/phase1/alignment.json
python -m eval_nl2bash.validate_benchmark build --out-dir runs/eval_nl2bash/phase1/judge_validation
python -m eval_nl2bash.validate_benchmark score --out-dir runs/eval_nl2bash/phase1/judge_validation --modes tfidf embed
python -m eval_nl2bash.validate_benchmark summarize --out-dir runs/eval_nl2bash/phase1/judge_validation
```

`score` runs six sequential 300-task passes (3 sets × 2 modes). It can be interrupted and
re-run: the cache resumes it. Scoring a model's predictions:

```bash
python -m eval_nl2bash.icalfa_scorer --predictions runs/<run>/predictions.jsonl --mode embed --out-dir runs/<run>/icalfa
```

### Judge validation (no human labels)

| set | prediction | measures |
|---|---|---|
| `gold` | `bash` | sanity check: expect ≈100% |
| `alt` | `bash2` | how often a *different* correct command is accepted (judge recall) |
| `rotated` | `bash[(i+10) mod 300]` | false positives: a correct command for another task, as with the paper's rotated pairs |

Results for each mode and difficulty go in `validation_summary.md`.

At the pinned revision, `bash2 == bash` on 34/300 rows. Those rows say nothing about recall,
so the `alt` result is also reported on the 266 rows where `bash2 != bash`.

In the `rotated` set, no prediction equals its own task's `bash` (0/300).

### Tests (CPU only, no Docker)

```bash
python -m unittest eval_nl2bash.tests.test_icalfa_scorer -v
```

The tests use a fake `icalfa` package to exercise the real worker protocol: stdout capture,
error classification, the watchdog, and passing the command string through byte for byte. They
also cover retry, the cache, resume and cache invalidation.
