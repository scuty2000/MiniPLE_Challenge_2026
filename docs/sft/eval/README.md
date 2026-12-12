# Track E evaluation records

This directory contains the machine-readable final records for the two SFT arms.
The narrative report is [`../report.md`](../report.md); the experiment ledger is
[`../experiment-ledger.md`](../experiment-ledger.md).

> **Proxy-primary update (12 Dec 2026).** The report's primary ALFA `embed`
> comparison uses the truncating 512-token proxy: curated **81/300 = 27.00%**,
> control **79/299 = 26.42%**, paired **80 vs 79** on 299 tasks (McNemar
> p = 1.0). The table below retains the legacy endpoint (80/297, 78/293;
> 78 vs 78) as the recorded earlier run; the two backends must not be mixed.
> The `result_*.json` files now carry a `review_update_2026_12_12` section
> with the proxy numbers and the corrected limitations (five seeds,
> generation variability, human calibration, retention batch). See
> [`../review/track_e_review_2026-12-12.md`](../../review/track_e_review_2026-12-12.md).

| File | Contents |
|---|---|
| `result_curated.json` | Complete `templates/result.json` record for `train_curated` (872 unique updates; 892 executed with the documented 20-update replay) |
| `result_control.json` | Complete `templates/result.json` record for `train_control_matched` (775 updates) |
| `audit-clean.json` | Persisted near-duplicate audit: excluded indices, token counts, and base/curated/control CE on the audit-clean ALFA and dev subsets |

The post-hoc follow-ups are in [`../factorial/`](../factorial/) (2x2 cap × quality
factorial) and [`../ensemble/`](../ensemble/) (complementarity and label-free
candidate selection).
| `../report.md` | IEEE-style report with method, results, ablations, limitations, and references |
| `../experiment-ledger.md` | Run ledger with configs, commands, hashes, costs, and decisions |

The raw evaluation outputs are under `runs/eval_nl2bash/{base,curated,control}/`
and the combined per-arm reports under `runs/eval_nl2bash/report_{curated,control}/`.
`runs/` is git-ignored; the numbers needed by a reviewer are reproduced in the
report and in the two JSON records.

## Final evaluation snapshot

All three checkpoints were evaluated on the same frozen splits with the same
code revision (`ca2e31c9f54a71a400346aff2e9726f3cf269e17`):

| Metric | Base 50B | Curated SFT | Control SFT |
|---|---:|---:|---:|
| ALFA exact | 0/300 | 19/300 = 6.33% | 16/300 = 5.33% |
| ALFA template | 0/300 | 32/300 = 10.67% | 24/300 = 8.00% |
| ALFA syntax | 293/300 | 293/300 | 289/300 |
| ALFA masked CE (nats) | 3.968780 | 0.940659 | 0.902637 |
| ALFA `icalfa` TF-IDF | 1/300 = 0.33% | 56/300 = 18.67% | 51/300 = 17.00% (51/299 excluding one error) |
| ALFA `icalfa` embed | 5/297 = 1.68% | 80/297 = 26.94% | 78/293 = 26.62% |
| NL2Bash exact | 0/606 | 29/606 = 4.79% | 39/606 = 6.44% |
| NL2Bash template | 1/606 = 0.17% | 68/606 = 11.22% | 86/606 = 14.19% |
| NL2Bash masked CE | 4.096367 | 1.002272 | 0.926279 |
| HellaSwag `acc_norm` | 0.390659 | 0.356901 | 0.359391 |
| PIQA `acc` | 0.675190 | 0.634385 | 0.637650 |
| ARC-Easy `acc` | 0.583754 | 0.493687 | 0.514310 |
| ARC-Challenge `acc_norm` | 0.279010 | 0.265358 | 0.279010 |
| Frozen L2 CE | 2.799646 | 3.734406 | 3.619885 |

On the audit-clean ALFA subset (12 tasks near-duplicated by either arm
removed; 288 tasks, 6,027 supervised tokens), masked CE is base 3.964926,
curated 0.946319, and control 0.910700. On audit-clean dev (108 items removed;
418 items, 8,751 tokens), it is base 4.059043, curated 1.090941, and control
1.025530. The control's likelihood advantage therefore survives the independent
lexical audit, but this is not a functional-accuracy claim.

The primary curated-vs-control functional comparison is the `embed` judge:
78 vs 78 on the 292 tasks both arms scored successfully (30/30 discordant,
exact McNemar p = 1.0). The TF-IDF judge is 55 vs 51 on 299 shared tasks
(p = 0.636). The only unadjusted p < 0.05 is NL2Bash template, where control is
better (86 vs 68, p = 0.0153); it does not survive Bonferroni correction over
the eight paired tests in the report. The curation bundle is therefore **not
supported** as a functional improvement at this budget; control is better on
assistant likelihood and retains slightly better.

## Completeness and known errors

- `icalfa` embed attempted all 300 tasks per checkpoint. Valid scores:
  curated 297/300, control 293/300, base 297/300. The remaining tasks are
  recorded benchmark errors, not silently scored: six 512-token legacy-Ollama
  limit errors per affected model, plus control task 185 (`list index out of
  range`, icalfa 0.3.6). Errors-as-wrong values are also reported.
- The legacy Ollama endpoint was used for all three embed runs; the truncating
  proxy was not used. This is disclosed in the report and is why the primary
  denominator is 297/293 rather than 300.
- BF16 generation is not bitwise stable: the three-run generation-variability
  record is 68/79/40 changed ALFA predictions
  (`generation_variability.json`), not 44/300. Exact and TF-IDF counts
  therefore carry generation noise; the paired tests use the same-run outputs.
- The evaluation branch is `ca2e31c`; training ran at `32c4fa0` with the SFT
  worktree dirty. Training and evaluation code hashes are recorded in the
  ledger and in `run_config.json`.

## Reproduction commands

```bash
PATH=/home/scutigliani/.venvs/sft-cuda/bin:$PATH PYTHONPATH="$PWD" \
MINIPLE_NL2BASH_DATA="$PWD/data/nl2bash/processed" \
NL2BASH_ROOT="$PWD/../nl2bash_ext" \
HF_HOME=/tmp/opencode/hf-cache HF_DATASETS_CACHE=/tmp/opencode/hf-cache/datasets \
bash eval_nl2bash/run_all.sh sft \
  runs/sft_curated_full/best_dev.pt runs/eval_nl2bash/curated \
  "$PWD/../nl2bash_ext" "$PWD/data/nl2bash/processed"

PATH=/home/scutigliani/.venvs/sft-cuda/bin:$PATH PYTHONPATH="$PWD" \
MINIPLE_NL2BASH_DATA="$PWD/data/nl2bash/processed" \
NL2BASH_ROOT="$PWD/../nl2bash_ext" \
HF_HOME=/tmp/opencode/hf-cache HF_DATASETS_CACHE=/tmp/opencode/hf-cache/datasets \
bash eval_nl2bash/run_all.sh sft \
  runs/sft_control_full/best_dev.pt runs/eval_nl2bash/control \
  "$PWD/../nl2bash_ext" "$PWD/data/nl2bash/processed"

PATH=/home/scutigliani/.venvs/sft-cuda/bin:$PATH PYTHONPATH="$PWD" \
MINIPLE_NL2BASH_DATA="$PWD/data/nl2bash/processed" \
NL2BASH_ROOT="$PWD/../nl2bash_ext" \
HF_HOME=/tmp/opencode/hf-cache HF_DATASETS_CACHE=/tmp/opencode/hf-cache/datasets \
bash eval_nl2bash/run_all.sh base \
  baselines/50b/final_l3_mix.pt runs/eval_nl2bash/base \
  "$PWD/../nl2bash_ext" "$PWD/data/nl2bash/processed"
```

Curated embed was rerun after Ollama became available, reusing its predictions:

```bash
python -m eval_nl2bash.icalfa_scorer \
  --predictions runs/eval_nl2bash/curated/predictions.jsonl \
  --mode embed --out-dir runs/eval_nl2bash/curated/icalfa
```
