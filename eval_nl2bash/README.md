# eval_nl2bash: NL→Bash evaluation for MiniPLE track E

This is the evaluation pipeline for the SFT of `baselines/50b/final_l3_mix.pt` on
[NL2SH-ALFA](https://huggingface.co/datasets/westenfelder/NL2SH-ALFA)
(Westenfelder et al., NAACL 2025, arXiv:2502.06858). It has three stages, and
files connect them:

1. **Generation** (GPU): checkpoint → `predictions.jsonl`. *(phase 4, not written yet)*
2. **Offline scoring** (CPU + Docker): `predictions.jsonl` → per-example scores and metrics.
3. **Report**: metrics → tables and plots. *(phase 6, not written yet)*

`LEDGER.md` records every attempt, including failed ones.

## Phase 2: leakage and validation split

`leakage.py` (exact and near-duplicate matching) and `make_splits.py` produce the frozen files
in `splits/`. The rules, thresholds and numbers are in [`splits/README.md`](splits/README.md).
The training set is all train ids minus `splits/val_ids.json` minus
`splits/train_exclude_ids.json`, at the pinned dataset revision.

```bash
python -m eval_nl2bash.make_splits --out-dir eval_nl2bash/splits
python -m unittest eval_nl2bash.tests.test_splits -v
```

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
