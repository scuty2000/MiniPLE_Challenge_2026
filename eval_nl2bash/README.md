# eval_nl2bash: NL→Bash evaluation for MiniPLE track E

This is the evaluation pipeline for the SFT of `baselines/50b/final_l3_mix.pt` on
[NL2SH-ALFA](https://huggingface.co/datasets/westenfelder/NL2SH-ALFA)
(Westenfelder et al., NAACL 2025, arXiv:2502.06858). It has three stages, and
files connect them:

1. **Generation** (GPU): checkpoint → `predictions.jsonl` (`generate_predictions.py`).
2. **Offline scoring** (CPU + Docker): `predictions.jsonl` → per-example scores
   (`icalfa_scorer.py`, `classic_metrics.py`).
3. **Report**: metrics → tables and plots (`report.py`).

## Data: feature/data splits are authoritative

The evaluation reads the frozen splits built by `feature/data` (`prepare_nl2bash_data.py`;
design and numbers in `docs/data/nl2bash-data-pipeline.md` and `docs/data/nl2bash/report.md`).
`data_splits.py` hash-checks every file against the SHA256 published in
`docs/data/nl2bash/provenance.md`. The final (feature/sft-aligned) 9 files were rebuilt here
byte-for-byte on 2026-11-27.

| use | split | rows |
|---|---|---:|
| model selection (dev loss, `val_curve.py`) | `dev`: NL2Bash official dev, decontaminated vs both tests | 526 |
| **primary test**: icalfa, classic metrics, masked CE | `test_alfa`: the 300 ALFA tasks exactly as icalfa 0.3.6 scores them (NL2SH-ALFA `aa717c6`) | 300 |
| cross-check only | `alfa_icalfa`: NL2SH-ALFA loaded directly from HF at `aa717c6` | 300 |
| **secondary test**: classic metrics, masked CE | `test_nl2bash`: NL2Bash official test | 606 |

Our own phase-2 validation (`splits/val_ids.json`) is **retired**. The SFT data pipeline
excludes its 1,000 IDs plus the 1,849 `train_exclude_ids` rows, and additionally removes exact
or character-3gram near duplicates of those rows from every training arm. The files stay in
the repository only as a record.

**Independent audit (`audit_training_arms.py`).** The audit re-checks feature/data's training
pool against all held-out sets with this branch's stricter matcher (char 3-gram Jaccard ≥ 0.7).

- **Exact matches:** none in any arm.
- **Near duplicates:** final splits; rerun on 2026-11-27. The result is byte-identical to
  feature/sft's `docs/sft/eval/audit-clean.json`: audit-file SHA256 `f4cf9a4c…66e5f6` and
  `68042371…913445`.

  | arm | ALFA test | NL2Bash test | dev |
  |---|---:|---:|---:|
  | `train_curated` | 5 rows (5 tasks) | 117 rows (103 tasks) | 92 rows (73 items) |
  | `train_control_matched` | 13 rows (11 tasks) | 188 rows (142 tasks) | 166 rows (100 items) |
  | either arm (union) | 12 tasks | 155 tasks | 108 items |

  The 12 ALFA tasks are 60, 112, 127, 174, 211, 236, 249, 254, 256, 264, 265 and 280. Many are
  template variants and some are different tasks with similar wording. The results are in
  `results/data_audit/`; the earlier audit of the pre-alignment arms is superseded, and its
  history is in `LEDGER.md`.
- **How the evaluation uses it:** the report adds columns on the test tasks that the SFT
  model's own arm does not near-duplicate (`--audit-dir`, `--arm`). It also reports dev CE on
  the dev items that no arm near-duplicates, because the control arm has about twice as many
  dev neighbours as the curated arm. The splits are not modified; removal is the data owner's
  decision.

## Status (2026-11-27)

| phase | code | CPU tests | run on real models |
|---|---|---|---|
| 1 benchmark + judge validation | done | pass | **done** on macOS/arm64 with the truncating proxy |
| 2 splits | adapted to feature/data's final splits; audit rerun | pass | **done** |
| 3 masked loss | done; real `ChatTemplate` checked | pass | **done** by feature/sft on Linux (base, curated, control, factorial arms) |
| 4 generation (ALFA + NL2Bash) | done | pass | **done** by feature/sft on Linux |
| 5 classic metrics | done | pass, with the real bashlint | **done** by feature/sft on Linux |
| 6 retention + report | done | pass | **done** by feature/sft; see `docs/sft/report.md` |

All 88 tests pass with the real template, the final splits and the real bashlint; none are
skipped (2026-12-07). The run sets `NL2BASH_ROOT` to the checkout made by `fetch_nl2bash.sh`
and `MINIPLE_NL2BASH_DATA` to the processed splits. Without these two variables, the 3 tests
that need them are skipped.

**Open evaluation items:**

- **Proxy not used for model scoring.** The model `embed` runs on Linux used the legacy Ollama
  endpoint without the truncating proxy, giving 3, 7 and 3 benchmark errors (curated, control,
  base) and 8 and 5 for the factorial arms. The fix is to re-score only those tasks through the
  proxy on the same host.
- **Judge validated on a different host.** The judge validation ran on macOS/arm64 while the
  models were scored on Linux/x86_64. Repeat it there, with the proxy, for a same-host
  calibration.

- **Template checks.** With the real `ChatTemplate`, our encoding reproduces the current
  feature/sft manifest token counts on `dev`, `test_nl2bash` and `test_alfa`. The SFT prefix
  equals the training prefix on every held-out row.
- `ChatTemplate.render_prompt(nl)` exists, so the real-template tests are enabled. The SFT
  checkpoint format is `miniple_sft_checkpoint_v1`.

## Full run on the Linux / 3090 host

From `main`, which contains `data_pipeline/`, so no extra worktree is needed:

```bash
pip install -r requirements-data.txt -r eval_nl2bash/requirements.txt
python prepare_nl2bash_data.py download --raw-dir data/nl2bash/raw
python prepare_nl2bash_data.py build --raw-dir data/nl2bash/raw --out-dir data/nl2bash/processed
# data_pipeline.chat is in this checkout after the feature/data merge.
export PYTHONPATH="$PWD"
bash eval_nl2bash/fetch_nl2bash.sh ../nl2bash_ext
python scripts/download_checkpoints.py --checkpoint 50b
MINIPLE_NL2BASH_DATA=data/nl2bash/processed NL2BASH_ROOT=../nl2bash_ext \
    python -m unittest discover -s eval_nl2bash/tests -t .
bash eval_nl2bash/run_all.sh base baselines/50b/final_l3_mix.pt runs/eval_nl2bash/base ../nl2bash_ext data/nl2bash/processed
bash eval_nl2bash/run_all.sh sft <sft_checkpoint.pt> runs/eval_nl2bash/sft ../nl2bash_ext data/nl2bash/processed
python -m eval_nl2bash.report --base-dir runs/eval_nl2bash/base --sft-dir runs/eval_nl2bash/sft \
    --judge-validation runs/eval_nl2bash/phase1/judge_validation_trunc \
    --audit-dir eval_nl2bash/results/data_audit --arm <train_curated|train_control_matched> \
    --out-dir runs/eval_nl2bash/report
```

- **Tests before a reported run.** The unit tests must report at most one skip, the
  `render_prompt` equality test, which runs as soon as `render_prompt` exists. On macOS's
  python.org build, downloads need `SSL_CERT_FILE=$(python -m certifi)`.
- **Resuming.** `run_all.sh` skips any step whose output already exists.
- **GPU steps.** These are generation (ALFA + NL2Bash), the masked losses, the full 4-task
  suite and the L2 CE. Their duration has not been measured. Ask before any GPU job that may
  exceed 30 minutes.
- **Checkpoint selection.** Run `python -m eval_nl2bash.val_curve --checkpoint-dir <sft run dir>
  --out-dir <dir> --audit-dir eval_nl2bash/results/data_audit`. It uses **`dev` only**.

`LEDGER.md` records every attempt, including failed ones.

## Phase 2 (historical): our own leakage split, retired

`leakage.py` (exact and near-duplicate matching) is still used by the audit. `make_splits.py`
produced `splits/`; see [`splits/README.md`](splits/README.md). These files are no longer
used for any decision. The SFT data pipeline applies the same val+exclude barrier and also
removes every NL2Bash/ALFA row that is an exact or character-3gram near duplicate of those
rows, so they do not enter any training arm.

## Phase 3: masked loss

`masked_loss.py` builds sequences **only** with `tmpl.encode`. It applies the SFT loader's
shift (`x = ids[:-1]`, `y = labels[1:]`), computes full-vocabulary logits, and calls
`F.cross_entropy(..., ignore_index=-1)` explicitly. The loss is a token-weighted mean over the
split, in nats.

- `val_loss.py --checkpoint C --split dev|alfa_icalfa|test_alfa|test_nl2bash` writes CE, perplexity, supervised tokens,
  non-padding input tokens and per-example (sum, count) pairs for the bootstrap CIs.
- `val_curve.py` produces the dev curve over a checkpoint directory.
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
both models. It runs on the primary ALFA test with `--test alfa` (icalfa-aligned) and on the
secondary NL2Bash test with `--test nl2bash`.

- **Batching.** `KVGenerator` needs equal-length prompts, so prompts are grouped by token
  length. Each chunk is padded to the batch size with copies of a prompt, and those copies are
  discarded.
- **SFT prompt.** The prefix comes from `prompting.sft_prompt_ids`. Generation stops at
  `<|assistant_end|>`.
- **Base prompt.** The base model gets the frozen 5-shot plain-text prompt in
  `prompts/base_fewshot.json`. It was created by `make_fewshot.py` on 2026-11-26 from
  feature/data's pre-alignment `train_clean`, never from a row the audit flags near a test or
  dev item. Generation stops at the end of the line or at `<|bos|>`.

  Provenance check against the final splits (2026-11-27):
  - 4 of the 5 examples are in the final `train_clean`.
  - The fifth, `alfa:train:027786`, is a retired phase-2 validation ID. The final pipeline
    removes it from training (`eval_id_val`).
  - The final audit flags none of the 5 as near any test or dev item.
  - The prompt is unchanged, because the base model was evaluated with it.
- **Output.** The JSONL rows have the fields `index, nl, bash, bash2, difficulty, prediction,
  raw_output, no_stop, multiline, stop_reason, model, checkpoint_sha256, prompt_hash, decoding`.
  A `.meta.json` file records the timings, the peak memory and the prompt provenance.

## Chat inference (reproducible, Track E minimum evidence)

`chat_infer.py` answers free-form requests with an SFT checkpoint. It uses the same prompt,
decoding and post-processing as `generate_predictions.py --model-kind sft`:

- **Prompt:** the prefix comes from `ChatTemplate.render_prompt`, cross-checked against the
  truncated `encode`.
- **Decoding:** greedy, 128 new tokens.
- **Post-processing:** generation stops at `<|assistant_end|>`, and the prediction is the
  decoded text before it, `.strip()`.
- **Safety:** the command is printed, **never executed**.

```bash
python -m eval_nl2bash.chat_infer --checkpoint runs/sft_curated_full/best_dev.pt \
    --nl "list all files in the current directory"
python -m eval_nl2bash.chat_infer --checkpoint runs/sft_curated_full/best_dev.pt --interactive
python -m eval_nl2bash.chat_infer --checkpoint runs/sft_curated_full/best_dev.pt \
    --file prompts.txt --out answers.jsonl --json
```

**Backends:**

- **CUDA:** uses `KVGenerator` (BF16, FlashAttention, KV cache), which is the evaluation path.
  With `--batch-size 32` it reproduces `generate_predictions` for the same requests.
- **CPU/MPS:** used on machines without CUDA, for example the Mac. It runs a portable greedy
  loop without KV cache (full forward per token, SDPA, FP32). It is meant for demos: FP32 vs
  BF16 numerics can change a greedy choice in rare cases, so it is not for reported numbers.

**Output.** Each JSON row records the checkpoint SHA256, the prompt hash, the prompt method,
the decoding settings and the backend. Base checkpoints are refused unless `--allow-non-sft`
is given, because the base model never saw the chat template.

## Human calibration of the judges (Track E requirement)

Track E asks that any external model judge be calibrated with human examples. The `embed`
judge uses `mxbai-embed-large`. `human_calibration.py` together with
[`calibration/RUBRIC.md`](calibration/RUBRIC.md) implements a blind, stratified protocol. Both
were frozen before any label was collected.

1. **`sample`.** Takes the SFT runs' `predictions.jsonl` and `icalfa/scores_{embed,tfidf}.jsonl`.
   - Rows with a benchmark error in either judge are excluded and counted.
   - Identical (task, prediction) pairs are labelled once.
   - The units are stratified by the two judge decisions (embed × tfidf), with proportional
     allocation and a floor per stratum, using seed 1337.
   - It writes a blind `to_label.csv` (request, references and prediction only, in random
     order) and a hidden `key.jsonl`.
2. **`label`.** Each annotator labels independently: 1 correct, 0 incorrect, ? unsure. The
   session can be interrupted and resumed, and no judge or model information is shown.
3. **`analyze`.** Reports, for each judge against the humans:
   - weighted agreement, sensitivity, specificity, precision and Cohen's kappa, with
     stratified-bootstrap 95% CIs;
   - inter-annotator kappa;
   - the items to adjudicate (`adjudication.csv`);
   - a post-stratified human estimate of each model's accuracy, next to each judge's accuracy.

   The output is flagged **INCOMPLETE** until every item is decided.

```bash
python -m eval_nl2bash.human_calibration sample --run curated=runs/eval_nl2bash/curated \
    --run control=runs/eval_nl2bash/control --n 100 --out-dir runs/eval_nl2bash/calibration
python -m eval_nl2bash.human_calibration label --dir runs/eval_nl2bash/calibration --annotator simone
python -m eval_nl2bash.human_calibration label --dir runs/eval_nl2bash/calibration --annotator luca
python -m eval_nl2bash.human_calibration analyze --dir runs/eval_nl2bash/calibration
```

**Order.** Re-score the `embed` benchmark errors through the proxy **before** running
`sample`: the strata and the exclusions depend on the final scores.

**Status (2026-12-07): complete.** 100 units from curated and control, with `embed` scores from
the proxy run. Both annotators labelled independently, raw agreement 89/100 and Cohen's
kappa 0.675. The 11 disagreements were adjudicated blind in `adjudication.csv`.
`results/calibration/` holds everything:

- the blind `to_label.csv` and `design.json`;
- `labels_luca.csv` and `labels_simone.csv`;
- `adjudication.csv`;
- `key.jsonl` and `population.jsonl`. These stayed outside the repo until labelling ended, and
  their SHA256 values match `LEDGER.md` entry 70;
- the analysis, `calibration.{json,md}`.

The results are in report Section VII-F (Tables XIV-d, XIV-e) and in LEDGER entries 90–93. To
reproduce the analysis byte for byte:

```bash
python -m eval_nl2bash.human_calibration analyze --dir eval_nl2bash/results/calibration
```

`analyze` also writes a stratified-bootstrap CI for each model's human estimate and for their
difference. This output was added after the labels were in (LEDGER entry 91), so it is a
descriptive, post-hoc output.

## IFEval (verifiable instruction following, Track E requirement)

`ifeval_eval.py` runs IFEval (`google/IFEval` pinned revision, 541 prompts, 834 instructions)
with the scoring code of the pinned lm-evaluation-harness. The protocol is in the module
docstring and in LEDGER entry 87. Extra packages: `langdetect`, `immutabledict`, `nltk`
(the harness downloads the `punkt_tab` tokenizer on first use).

```bash
python -m eval_nl2bash.ifeval_eval generate --checkpoint <ckpt> --model-kind <base|sft> --out <dir>/ifeval/responses.jsonl
python -m eval_nl2bash.ifeval_eval score --responses <dir>/ifeval/responses.jsonl --out <dir>/ifeval/summary.json
python -m eval_nl2bash.ifeval_eval score --baseline echo --out eval_nl2bash/results/ifeval/baseline_echo.json
python -m eval_nl2bash.ifeval_eval compare --a <dirA>/ifeval/responses.jsonl --b <dirB>/ifeval/responses.jsonl --out <cmp>.json
```

With `--model-kind sft` every IFEval prompt is wrapped in the training chat template, including
its fixed prefix `Write a bash command for: ` (`prompting.sft_prompt_ids`). This was chosen in the
frozen protocol because it is the only format the SFT models were trained on. The SFT scores
therefore measure instruction following under the NL->Bash prompt; they do not separate the effect
of fine-tuning from that of the prefix. With `--model-kind base` the prompt is `<|bos|>` + the
raw IFEval prompt.

Generation needs CUDA (KVGenerator, BF16); `--limit` allows a CPU/MPS smoke test only.
Read every number against the trivial floors in `results/ifeval/`. An empty answer scores 0.
An echo of the prompt scores 24.95% prompt-level strict and 36.09% instruction-level strict.

Scoring is deterministic: `score_rows` seeds `langdetect` and Python's `random` (per document),
which the harness leaves unseeded (LEDGER entry 98).

**Results (2026-12-08).** Eleven checkpoints were scored, in `results/ifeval/`. Base: 13.49%
prompt-level strict. Curated: 13.01%, and control: 13.31%, both means of five seeds. All are below
the echo floor. See report Section VII-I.

## Seed replication

Curated and control are retrained with seeds 1338-1341 (design and analysis frozen in LEDGER
entries 85-86) and each checkpoint is evaluated with `run_all.sh`. `seed_summary.py` collects
the per-checkpoint metrics and gives the curated-minus-control Welch interval over seeds and a
two-level (task and seed) bootstrap:

```bash
python -m eval_nl2bash.seed_summary --run curated:1337=<dir> --run curated:1338=<dir> ... \
    --run control:1337=<dir> ... --out docs/sft/eval/seed_summary.json
```

**Results (2026-12-08).** On `embed`, curated is 25.20% and control is 23.95% (means of five seeds).
The difference is +1.25 pp, Welch 95% CI [−1.82, +4.32], so the arms are not distinguishable.
The four new seeds trained with FlashAttention + Liger, while seed 1337 used SDPA + chunked CE. This
is a deviation from the frozen plan; the result is the same on the four new seeds alone (LEDGER
entry 105). The raw outputs are in `seeds_ifeval.tgz` at the repository root. See report Section VII-H and
LEDGER entries 98–105.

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

### Where icalfa was actually run (deviation)

The judge validation ran on the team's **macOS / Apple Silicon** laptop on 2026-11-26, not on
the planned Linux host.

**Environment:**

- **Containers:** Docker Desktop 29.1.3, `linux/arm64`. The five icalfa images were built
  natively for arm64 from their unchanged Dockerfiles (`ubuntu:noble-20240429`,
  `alpine:3.20.0`, unpinned `apt`/`apk`). Image ids are in
  `runs/eval_nl2bash/env/environment.json` and in every scorer `preflight_*.json`.
- **Embeddings:** Ollama 0.40.18 from Homebrew, run as `ollama serve` (no login service), with
  `mxbai-embed-large` digest `468836162de7…83dd8` (1024-dimensional). icalfa's legacy
  `/api/embeddings` endpoint works on this version.
- **Python:** 3.11.4, icalfa 0.3.6, with files byte-identical to the release.

**Consequence.** The scoring code is unchanged, but command outputs come from arm64 builds of
the same distributions. Numbers from the Linux/amd64 host may differ slightly, so report the
host with every icalfa number.

**Missing `md5deep`.** No icalfa image installs `md5deep`, which icalfa uses to hash changed
*directories*. Both containers then return the same "not found" text, so directory changes
compare equal. This is upstream behaviour and is left unchanged.

**macOS commands:**

```bash
open -a Docker
brew install ollama
OLLAMA_HOST=127.0.0.1:11435 ollama serve &                 # real Ollama, moved off 11434
OLLAMA_HOST=127.0.0.1:11435 ollama pull mxbai-embed-large
python -m eval_nl2bash.ollama_truncate_proxy --listen 127.0.0.1:11434 \
    --upstream http://127.0.0.1:11435 --log runs/eval_nl2bash/env/proxy_events.jsonl &
python -m eval_nl2bash.validate_benchmark score --out-dir runs/eval_nl2bash/phase1/judge_validation_trunc --modes tfidf embed
```

### Embedding inputs longer than 512 tokens (truncating proxy, team decision)

- **Problem.** icalfa embeds the first 1,000 characters of each output, but `mxbai-embed-large`
  has a 512-token context. Ollama 0.40 **rejects** longer inputs on icalfa's legacy
  `/api/embeddings` endpoint ("input length exceeds the context length").
- **Fix.** `ollama_truncate_proxy.py` listens on the address icalfa hard-codes (`localhost:11434`)
  and forwards every request unchanged. Only when Ollama returns that context-length error does
  it call `/api/embed` with `truncate: true`, Ollama's documented truncation to the model
  context, and return that embedding.
- **Checks.**
  - Inputs that fit get a **byte-identical** embedding.
  - `/api/embed` and the legacy endpoint agree in direction: cosine ≥ 1 − 1e-15, pairwise
    similarity differences ≤ 3e-9.
  - The proxy counts every truncation (`GET /proxy/info`) and the scorer records it as
    `judge_backend`.
  - The cache key includes the backend, so results from the two backends never mix.
- **Scope.** This is an environment deviation; icalfa's scoring code is unchanged. Use the same
  setup on the Linux host for every reported `embed` number.

### Judge validation (no human labels)

| set | prediction | measures |
|---|---|---|
| `gold` | `bash` | sanity check: expect ≈100% |
| `alt` | `bash2` | how often a *different* correct command is accepted (judge recall) |
| `rotated` | `bash[(i+10) mod 300]` | false positives: a correct command for another task, as with the paper's rotated pairs |

Results for each mode and difficulty go in `validation_summary.md`.

**Measured on macOS/arm64, 2026-11-26.** Full tables, by difficulty, are in
`results/phase1/judge_validation/validation_summary.md`.

Embed was scored through the truncating proxy (below), with 0 benchmark errors; tfidf does
not use Ollama.

| set | embed (primary) | tfidf |
|---|---|---|
| gold (sanity) | 0.997 (299/300) | 0.997 (299/300) |
| bash2 (recall) | 0.860 (258/300); 0.846 on bash2≠bash | 0.663 (199/300); 0.624 on bash2≠bash |
| rotated (false positives) | 0.030 (9/300) | 0.007 (2/300) |

- **Results.** Full tables are in `results/phase1/judge_validation_trunc/` (embed) and
  `results/phase1/judge_validation/` (tfidf, and the first embed run without the proxy).
- **Task 104 cannot be solved.** `openssl enc` uses a random salt, so even the gold command
  fails.
- **Run-to-run noise.** Between two embed runs, 1 of 885 task scores changed (`uptime`, whose
  output depends on the time).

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
