# Experiment proposal: Track E

> **Retroactive document.** This proposal was written on 2026-11-29, after all runs had
> finished. It was not filed before the final run, as `docs/DELIVERABLES.md` asks. It is not a
> preregistration and must not be read as one.
>
> **Planned items.** Each item records what the team fixed before training, with the commit
> that holds the contemporaneous record. Those records are:
> - `docs/data/nl2bash-data-pipeline.md`, committed 2026-11-26 16:13 +0100;
> - the evaluation plan from 2026-11-26 16:47 +0100 (historical record; summarized in `docs/sft/report.md` and `docs/sft/eval/README.md`);
> - the aligned splits, 2026-11-26 20:05 +0100;
> - the SFT trainer, 2026-11-26 20:51 +0100.
>
> **Decisions taken later** are labelled **post hoc**.
>
> **Sources for the numbers.** Every number comes from `docs/sft/experiment-ledger.md`,
> `docs/sft/report.md` or `docs/sft/eval/*.json`.

- **Team / authors:** Luca Scutigliani (data pipeline, SFT training, report); Simone
  (evaluation pipeline, judge validation).
- **Primary track:** E. Instruction-tune the supplied 50B base model.
- **One-sentence research question:** At a fixed number of unmasked assistant tokens, does a
  curated NL2Bash/InterCode-ALFA training set produce a better NL→Bash assistant than a random
  sample of the same clean pool?
  - *Planned:* data design doc, 2026-11-26 16:13.
- **Hypothesis and mechanism:**
  - *Hypothesis.* The curated recipe beats a token-matched random sample of the same strictly
    cleaned pool. The curated recipe is syntax-valid (`bashlex`), has no placeholders, is
    length-filtered, utility-capped (≤ 2,000 rows per leading utility) and deduplicated.
  - *Mechanism.* Less dominance of `find` and fewer malformed or template-like commands, not
    simply more unique examples.
  - *Known bundle confound.* The treatment changes four filters at once, so the test is of the
    bundle, not of a single filter.
  - *Planned:* data design doc.
- **Primary metric and exact success criterion:**
  - *Primary metric.* InterCode-ALFA functional accuracy from `icalfa` 0.3.6 (unmodified
    `submit_command`) on the 300 test tasks. The `embed` judge (`mxbai-embed-large`, cosine
    > 0.75) is primary; `tfidf` is secondary.
  - *Also reported.* Held-out assistant-token CE on `dev`, then exact match, syntax and template
    accuracy, the NL2Bash test, and retention on the four benchmarks plus the frozen L2 CE.
  - *Planned:* data design doc ("Primary check") and evaluation plan (judge choice, exact paired
    McNemar test, bootstrap CIs).
  - *Success criterion.* Curated is better than control on ALFA functional accuracy beyond
    noise, under an exact two-sided McNemar test on the tasks both arms scored, and the gain is
    not confined to NL2Bash or to loss, and does not come with a material retention drop.
  - *Falsifiers (planned).* Curated is not better on ALFA beyond noise; any gain appears only on
    NL2Bash or only in loss; retention drops materially; or the gain disappears when length and
    utility mix are controlled.
  - *Post hoc.* The written plan did not fix a numeric α. The report applies unadjusted
    p < 0.05 with a Bonferroni correction over 8 paired tests. No numeric threshold for a
    "material" retention drop was fixed in advance.
- **Control and treatment:**
  - *Treatment:* `train_curated`. *Control:* `train_control_matched`, a random sample of
    `train_clean` (seed 1337) matched on unmasked assistant tokens.
  - *Held fixed:* the base checkpoint, frozen tokenizer, chat template, assistant-only loss
    mask, optimizer, schedule, seed and evaluation protocol. Only the training rows change.
  - *Planned:* data design doc ("Smallest useful change").
- **Parameters, total / trainable / active / auxiliary:** 146,496,016 total, and full fine-tuning
  makes all of them trainable and active. There are no adapters and no auxiliary heads; sinks
  and PLE are counted in the total. The deployed model is the same model.
  - *Expected peak VRAM:* not estimated before the runs.
  - *Measured peak:* curated 4.55 / 4.91 GiB allocated/reserved, control 6.80 / 7.25 GiB.
- **Starting checkpoint and inherited budget:** `baselines/50b/final_l3_mix.pt`, SHA256
  `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`. It inherits 49,999,872,000
  pretraining tokens. Weights only: a fresh optimizer and schedule, with no pretraining optimizer
  or loader state.
- **Data sources/revisions, tokenizer, splits, mixture, planned repeat exposure:**
  - *Sources.*
    - NL2Bash official splits (`nl2bash.zip`, SHA256 `1f84e2b2…`) and the raw corpus at
      `TellinaTool/nl2bash@d6b9f5bd`.
    - NL2SH-ALFA train/test at `aa717c64` for the test (byte-identical to icalfa 0.3.6 tasks);
      the train CSV is byte-identical across revisions.
  - *Tokenizer.* Frozen tokenizer SHA256 `78025606…104272`.
  - *Template.* `<|bos|><|user_start|>Write a bash command for: {NL}<|user_end|><|assistant_start|>{BASH}<|assistant_end|>`,
    with loss only on command tokens and `<|assistant_end|>`.
  - *Splits.*
    - `dev`: NL2Bash dev, 526 rows, for model selection.
    - `test_alfa`: 300 rows, primary test.
    - `test_nl2bash`: 606 rows, secondary test.
    - `train_curated`: 27,899 rows. `train_control_matched`: 24,777 rows.
    - Final split hashes are in `eval_nl2bash/data_splits.py`.
  - *Decontamination.* Exact and lexical near-duplicate removal against `dev` and both tests,
    plus removal of the evaluation branch's retired validation and exclusion IDs.
  - *Repeat exposure.* One epoch, no planned repeats.
  - *When it was fixed.* The split policy is in the planned design doc. The final splits were
    aligned before the trainer existed (2026-11-26 20:05).
- **Training token budget, evaluation grid, learning-rate schedule:**
  - *Budget.* The design doc says the budget would be "chosen after the descriptive analysis,
    not in advance". It was fixed before training at **489,884** assistant tokens (curated) and
    **489,875** (control). The earlier pre-alignment value was 528,201 (`docs/data/nl2bash/report.md` at `abdb70b`, 2026-11-26 17:44).
  - *Eval grid.* `dev` every 100 updates plus the final update.
  - *Optimizer.* Micro-batch 8 × accumulation 4; AdamW LR 1e-4 for embeddings and norms; Muon
    LR 2e-4 for hidden matrices; weight decay 0.1 on the Muon group only; 50 warmup updates,
    then linear decay; gradient clipping 1.0; BF16 autocast with FP32 master weights.
- **GPU model/allocation, estimated per-run and total GPU-hours:**
  - *Hardware.* One RTX 3090 (24 GiB).
  - *Estimate.* No GPU-hour estimate was recorded in advance.
  - *Measured.*
    - Training: 0.1553 GPU-h for the main project (pilot, curated, control).
    - Main project including evaluation: 1.2845 GPU-h, a wall-clock upper bound.
    - Including the post-hoc factorial: 2.6032 GPU-h.
    - Seed replication: 0.782 GPU-h active training for the eight additional runs; IFEval generation: 0.782 h for the eleven checkpoints (recorded separately in the ledger).
- **Pilot, correctness check, and ablation:**
  - *Pilot (planned, then run).* 30 curated updates, used to check mask, shift, loss, optimizer
    and evaluation plumbing.
  - *Correctness checks.*
    - `tests/test_sft.py`: mask, shift, token-weighted accumulation and resume.
    - `eval_nl2bash/tests`: masked loss against a hand-computed CE, prompt-prefix equality
      across all held-out rows, and the scorer protocol.
    - Judge validation: gold, `bash2` and rotated predictions.
  - *Ablation.* The plan made it conditional: "if the pilot is promising and budget remains,
    ablate one filter at a time (especially removing the utility cap)". It was actually run
    **post hoc**, after the main result, as a 2×2 factorial of quality filters × utility cap.
    Individual syntax, placeholder and length filters were not isolated.
- **Stopping conditions and target-checkpoint saving:**
  - *Stopping.* Exactly one epoch at the fixed assistant-token budget.
  - *Saving.* `best_dev.pt` is saved at the lowest `dev` CE and `last.pt` at the end. In both
    arms the best checkpoint is the final one (curated step 872, control step 775).
  - *Restart.* The curated run was restarted once, with 20 updates replayed and counted.
- **Final evaluation / untouched test plan:**
  - *Scope.* Base, curated and control are each evaluated once on the ALFA test (icalfa embed
    and tfidf, classic metrics, masked CE), the NL2Bash test, and retention (4 benchmarks
    without `--limit`, plus the frozen L2 CE). Later additions were the Linux truncating-proxy
    re-score (primary `embed`), five-seed replication, IFEval, and blind human calibration
    (see `docs/sft/report.md`).
  - *Decoding.* Greedy, 128 new tokens, with the same stop rules for all models. The base model
    gets a frozen 5-shot plain prompt; the SFT models get the training chat prefix.
  - *Test use.* No model-selection decision uses a test split.
  - *Caveat.* Both tests are public development benchmarks, not an instructor-held-out test.
- **Primary references and code revisions:**
  - *References.*
    - NL2Bash (Lin et al., LREC 2018, arXiv:1802.08979).
    - InterCode (Yang et al., NeurIPS 2023, arXiv:2306.14898).
    - NL2SH-ALFA (Westenfelder et al., "LLM-Supported Natural Language to Bash Translation",
      NAACL 2025, arXiv:2502.06858).
    - `icalfa` 0.3.6. Full list: `docs/sft/report.md`, References.
  - *Code revisions on current `main`.*
    - Training: `3159f8a8`, a dirty worktree per the ledger; recorded at run time as `32c4fa02`.
    - Evaluation: `99d49664`, recorded as `ca2e31c9`.
    - Data pipeline: `38daa4a8`, recorded as `c5e69ef6`.
    - On 2026-11-27 the commit messages were rewritten and the trees left identical. The full
      old→new map is in `docs/sft/experiment-ledger.md`, Appendix.
- **Known risks or uncertainties:**
  - *Recorded in the plan:*
    - the bundle confound;
    - the utility cap removing many `find` rows;
    - unequal row counts at equal token budget;
    - lexical-only near-duplicate detection;
    - the ALFA and NL2Bash tests not being independent;
    - unverified ALFA train labels;
    - no possible decontamination of the base model's pretraining data.
  - *Arose during execution:*
    - main arms replicated with five seeds per arm (factorial and ensemble are single-seed/post hoc);
    - `embed` judge errors on the legacy 512-token Ollama endpoint (3/7/3 main, 8/5 factorial);
      the Linux truncating-proxy re-score is primary and leaves only control task 185;
    - judge validation initially on macOS/arm64, later recomputed on Linux with the proxy;
    - icalfa task 104 unsolvable;
    - icalfa task 100 gold inconsistent with its query;
    - blind human calibration covers 100 curated/control ALFA units only (`embed` κ 0.54,
      TF-IDF κ 0.55);
    - IFEval uses the training prompt prefix `Write a bash command for: `, so prefix and
      fine-tuning are confounded.

## Experiment ledger

Full entries with commands, hashes and timings are in `docs/sft/experiment-ledger.md`.

| Run | Change / hypothesis | Seed | Tokens (input / assistant) | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| pilot (T0) | 30 curated updates; plumbing check | 1337 | 40,855 / 16,963 | 0.0146 | complete; dev CE 2.2109 at step 30 | proceed to full epoch |
| control (T2) | random token-matched sample of `train_clean` | 1337 | 1,173,869 / 489,875 | 0.0614 train (0.48 incl. eval) | complete; dev CE 0.9600; ALFA proxy embed 79/299, tfidf 51/299 | full evaluation |
| candidate (T1) | curated bundle | 1337 | 1,213,895 / 500,953 executed (incl. 20 replayed updates) | 0.0793 train (0.4368 incl. eval) | complete; dev CE 1.0268 (worse than control); ALFA proxy embed 81/300 (paired 80 vs 79 on 299, p = 1.0), tfidf 56/300 (p = 0.636) | not supported as a functional improvement |
| ablation, post hoc (T3) | quality filters only | 1337 | 1,182,896 / 489,857 | 0.1572 train* | complete; see `docs/sft/factorial/` | mechanism evidence, not a net win |
| ablation, post hoc (T4) | utility cap only | 1337 | 1,174,530 / 489,873 | 0.1599 train* | complete; see `docs/sft/factorial/` | mechanism evidence, not a net win |

\* The factorial training times include slow shared-disk checkpoint writes; they are not a speed
measurement.

ALFA values above are the primary Linux truncating-proxy `embed` re-score; the earlier legacy-endpoint
numbers are kept in the report as historical. The main arms were replicated with seeds 1337–1341;
per-seed values, IFEval, and the blind human calibration are in `docs/sft/report.md` and
`docs/sft/eval/`.
