# Track E evaluation records

This directory contains the machine-readable final records for the two SFT arms.
The narrative report is [`../report.md`](../report.md); the experiment ledger is
[`../experiment-ledger.md`](../experiment-ledger.md).

| File | Contents |
|---|---|
| `result_curated.json` | Complete `templates/result.json` record for `train_curated` (872 unique updates; 892 executed with the documented 20-update replay) |
| `result_control.json` | Complete `templates/result.json` record for `train_control_matched` (775 updates) |
| `audit-clean.json` | Persisted near-duplicate audit: excluded indices, token counts, and base/curated/control CE on the audit-clean ALFA and dev subsets |
| `proxy_rescore.json` | Linux truncating-proxy re-score of all five models, with paired tests and factorial contrasts (primary `embed` analysis) |
| `seed_summary.json` | Per-run values, arm means/SDs, Welch intervals, and two-level bootstrap for the five-seed replication |
| `generation_variability.json` | Three curated-checkpoint generations scored by both judges (run-to-run generation spread) |
| `../report.md` | IEEE-style report with method, results, ablations, limitations, and references |
| `../experiment-ledger.md` | Run ledger with configs, commands, hashes, costs, and decisions |

The post-hoc follow-ups are in [`../factorial/`](../factorial/) (2x2 cap × quality
factorial) and [`../ensemble/`](../ensemble/) (exploratory complementarity and
label-free candidate selection; legacy-endpoint embed scores only).

The raw evaluation outputs are under `runs/eval_nl2bash/{base,curated,control}/`
and the combined per-arm reports under `runs/eval_nl2bash/report_{curated,control}/`.
`runs/` is git-ignored; the numbers needed by a reviewer are reproduced in the
report, the two JSON records, and the seed/IFEval/calibration artefacts.

## Final evaluation snapshot

All three checkpoints were evaluated on the same frozen splits with the same
code revision (`ca2e31c9f54a71a400346aff2e9726f3cf269e17`). The primary `embed`
numbers are the Linux truncating-proxy re-score; the legacy endpoint is shown
for historical comparison.

| Metric | Base 50B | Curated SFT | Control SFT |
|---|---:|---:|---:|
| ALFA exact | 0/300 | 19/300 = 6.33% | 16/300 = 5.33% |
| ALFA template | 0/300 | 32/300 = 10.67% | 24/300 = 8.00% |
| ALFA syntax | 293/300 | 293/300 | 289/300 |
| ALFA masked CE (nats) | 3.968780 | 0.940659 | 0.902637 |
| ALFA `icalfa` TF-IDF | 1/300 = 0.33% | 56/300 = 18.67% | 51/300 = 17.00% (51/299 excluding task 185) |
| **ALFA `icalfa` `embed` (proxy, primary; excluding errors)** | **6/300 = 2.00%** | **81/300 = 27.00%** | **79/299 = 26.42%** |
| ALFA `icalfa` `embed` proxy benchmark errors | 0 | 0 | 1 (task 185, `icalfa` bug) |
| ALFA `icalfa` `embed` (legacy endpoint, historical) | 5/297 = 1.68% | 80/297 = 26.94% | 78/293 = 26.62% |
| NL2Bash exact | 0/606 | 29/606 = 4.79% | 39/606 = 6.44% |
| NL2Bash template | 1/606 = 0.17% | 68/606 = 11.22% | 86/606 = 14.19% |
| NL2Bash masked CE | 4.096367 | 1.002272 | 0.926279 |
| HellaSwag `acc_norm` | 0.390659 | 0.356901 | 0.359391 |
| PIQA `acc` | 0.675190 | 0.634385 | 0.637650 |
| ARC-Easy `acc` | 0.583754 | 0.493687 | 0.514310 |
| ARC-Challenge `acc_norm` | 0.279010 | 0.265358 | 0.279010 |
| Frozen L2 CE | 2.799646 | 3.734406 | 3.619885 |

On the audit-clean ALFA subset (12 tasks near-duplicated by either arm removed;
288 tasks, 6,027 supervised tokens), masked CE is base 3.964926, curated
0.946319, and control 0.910700. With the proxy, audit-clean `embed` is curated
76/288 = 26.39%, control 74/287 = 25.78%, and base 6/288 = 2.08%. On audit-clean
dev (108 items removed; 418 items, 8,751 tokens), masked CE is base 4.059043,
curated 1.090941, and control 1.025530. The control's likelihood advantage
therefore survives the independent lexical audit, but this is not a
functional-accuracy claim.

The primary curated-vs-control functional comparison is the proxy `embed`
judge: curated solves 80 and control 79 of the 299 tasks both arms scored
successfully (31/30 discordant, exact McNemar p = 1.0). The earlier legacy
endpoint gave 78 vs 78 on 292 shared tasks (30/30 discordant, p = 1.0). The
TF-IDF judge is 55 vs 51 on 299 shared tasks (p = 0.636). The only unadjusted
p < 0.05 is NL2Bash template, where control is better (86 vs 68, p = 0.0153); it
does not survive Bonferroni correction over the eight paired tests in the report.
The curation bundle is therefore **not supported** as a functional improvement
at this budget; control is better on assistant likelihood and retains slightly
better.

## Five-seed replication, IFEval, and human calibration

- **Five seeds per main arm.** The pre-registered replication adds seeds
  1338–1341. On the primary `embed` judge, curated mean 25.20% vs control 23.95%,
  difference **+1.25 pp**, Welch 95% CI [−1.82, +4.32]; TF-IDF difference
  +0.32 pp [−2.86, +3.51]. Control keeps reliably lower dev, ALFA, and L2 CE.
  Seed 1337 was one of the best seeds for both arms, so single-seed numbers above
  are optimistic relative to the five-seed means. Per-run values and intervals
  are in `seed_summary.json`.
- **IFEval (541 prompts, 834 instructions).** Prompt-level strict accuracy is
  13.0% curated, 13.3% control, 13.5% base, below the 25.0% echo of the prompt;
  instruction-level strict accuracy is 24.6% curated, 24.5% control, 23.7% base.
  SFT checkpoints receive the training chat template, whose fixed prefix is
  `Write a bash command for: `; prefix and fine-tuning are confounded, and
  neither arm beats the base model.
- **Human calibration (100 stratified curated/control ALFA predictions).** Two
  blind annotators agree on 89/100 units (κ 0.675). Both judges agree only
  moderately with the human labels (Cohen's κ 0.54 for `embed`, 0.55 for
  TF-IDF; `embed` precision 58%). Human-estimated accuracy is 19.1% [11.0, 27.4]
  curated vs 28.3% [19.0, 39.3] control; this difference is post hoc and its
  interval reaches zero. The base and factorial arms were not sampled.

## Completeness and known errors

- **Primary proxy `embed`.** The Linux truncating-proxy re-score removes all
  legacy 512-token Ollama errors. Valid denominators: curated 300, control 299
  (task 185, an `icalfa` `list index out of range` bug), base 300, quality-only
  300, cap-only 300. Errored tasks are disclosed and never imputed; errors-as-wrong
  values are also recorded.
- **Legacy endpoint (historical).** All five models were first run on the legacy
  Ollama endpoint, which rejects outputs longer than the embedding context:
  curated 3, control 7, base 3, quality-only 8, cap-only 5 benchmark errors. The
  legacy numbers (e.g. curated 80/297, control 78/293) are kept in the report and
  records as historical, not primary.
- **Generation variability.** BF16 generation is not bitwise stable: across
  three greedy generations of the same curated checkpoint and prompts, the three
  pairs share 232, 221, and 260 of 300 predictions (68/79/40 changed). ALFA
  accuracy spans 82–86/300 (`embed`, proxy) and 54–56/300 (`tfidf`); only the
  curated arm was measured. Exact/TF-IDF counts therefore carry generation
  noise; the paired tests use same-run outputs.
- **Code revisions.** The main evaluation branch is `ca2e31c`; training ran at
  `32c4fa0` with the SFT worktree dirty; the post-hoc factorial used `3154295`.
  Code hashes are recorded in the ledger and in `run_config.json`. The small
  host-path normalization and record-text alignment in this documentation pass
  did not change any evaluation result.

## Reproduction commands

```bash
# SFT_ENV_BIN is the bin/ directory of the sft-cuda virtual environment.
PATH="$SFT_ENV_BIN:$PATH" PYTHONPATH="$PWD" \
MINIPLE_NL2BASH_DATA="$PWD/data/nl2bash/processed" \
NL2BASH_ROOT="$PWD/../nl2bash_ext" \
HF_HOME=/tmp/opencode/hf-cache HF_DATASETS_CACHE=/tmp/opencode/hf-cache/datasets \
bash eval_nl2bash/run_all.sh sft \
  runs/sft_curated_full/best_dev.pt runs/eval_nl2bash/curated \
  "$PWD/../nl2bash_ext" "$PWD/data/nl2bash/processed"

PATH="$SFT_ENV_BIN:$PATH" PYTHONPATH="$PWD" \
MINIPLE_NL2BASH_DATA="$PWD/data/nl2bash/processed" \
NL2BASH_ROOT="$PWD/../nl2bash_ext" \
HF_HOME=/tmp/opencode/hf-cache HF_DATASETS_CACHE=/tmp/opencode/hf-cache/datasets \
bash eval_nl2bash/run_all.sh sft \
  runs/sft_control_full/best_dev.pt runs/eval_nl2bash/control \
  "$PWD/../nl2bash_ext" "$PWD/data/nl2bash/processed"

PATH="$SFT_ENV_BIN:$PATH" PYTHONPATH="$PWD" \
MINIPLE_NL2BASH_DATA="$PWD/data/nl2bash/processed" \
NL2BASH_ROOT="$PWD/../nl2bash_ext" \
HF_HOME=/tmp/opencode/hf-cache HF_DATASETS_CACHE=/tmp/opencode/hf-cache/datasets \
bash eval_nl2bash/run_all.sh base \
  baselines/50b/final_l3_mix.pt runs/eval_nl2bash/base \
  "$PWD/../nl2bash_ext" "$PWD/data/nl2bash/processed"
```

The primary proxy re-score and statistics are described in report Section XI-B;
the legacy embed runs can be reproduced with the same scores and `icalfa_scorer`
commands. The combined per-arm reports are in
`runs/eval_nl2bash/report_{curated,control}/`; rerun `scripts/evaluate.py` (batch
16 for all retention runs), `scripts/evaluate_loss.py --batch-size 20`, and the
proxy/seed/IFEval/calibration scripts from the report for the remaining tables.
