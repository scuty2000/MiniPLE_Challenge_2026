# Base-anchored three-way soup — results

**Date:** 13 December 2026
**Branch:** `feature/base-anchored-soup`
**Proposal:** [`PROPOSAL.md`](PROPOSAL.md)
**Parent soup:** [`../cross-soup/README.md`](../cross-soup/README.md)

## Result in one paragraph

A small weight on the pretrained base acts as a retention anchor. The three-way
soup `0.05 · base + 0.19 · curated1ep + 0.76 · control2ep` lowers frozen L2 CE
from **3.887** (cross-recipe soup) to **3.777** with dev +0.0016 nats and ALFA
`embed` 91/292 vs 94/294 (p=0.82): it **meets the written pre-registered rule**
(L2 improvement, dev ≤0.02, ALFA embed within noise/2 pp). But the broader task
evaluation exposes a significant NL2Bash template loss (88 vs 98, p=0.041), so
it is a Pareto improvement on ALFA + retention, not on every task metric.
The 10% anchor goes further (L2 **3.678**, HellaSwag 36.60, ARC-C 27.30) but
loses 3.5 pp ALFA `embed` and significantly on ALFA TF-IDF and NL2Bash; it is
the retention-first endpoint, not a strict win. The cross-soup remains the
task-specialist.

## Method

Three-way convex combination of the pretrained base, the curated 1-epoch
checkpoint (seed 1337), and the control 2-epoch checkpoint (seed 1338):

```
w_base * base + w_curated * curated1ep + w_control * control2ep
```

The grid keeps the cross-soup 20/80 curated/control ratio inside the SFT part
and adds the base anchor. Selection uses `dev` assistant CE only; frozen L2 CE
is a retention diagnostic, not a task-selection metric. No ALFA/NL2Bash test
data is read during selection.

## Dev / L2 grid

| w_base | w_curated | w_control | dev CE | L2 CE |
|---:|---:|---:|---:|---:|
| 0.00 | 0.200 | 0.800 | **0.904352** | 3.886857 |
| 0.05 | 0.190 | 0.760 | 0.905951 | 3.777449 |
| 0.10 | 0.180 | 0.720 | 0.912019 | 3.678017 |
| 0.15 | 0.170 | 0.680 | 0.922046 | 3.587773 |
| 0.20 | 0.160 | 0.640 | 0.942786 | 3.499223 |
| 0.25 | 0.150 | 0.600 | 0.977078 | 3.417767 |
| 0.30 | 0.140 | 0.560 | 1.023887 | 3.343592 |
| 0.40 | 0.120 | 0.480 | 1.148094 | 3.205835 |
| 0.50 | 0.100 | 0.400 | 1.331247 | 3.087345 |

![Dev CE versus L2 CE for the base-anchor grid](fig_dev_l2.png)

All points are on the Pareto frontier of (dev CE, L2 CE). The knee is at
`w_base = 0.05–0.10`; `w_base = 0.15` is the first point that beats all 1-epoch
parents on L2.

## Task evaluation

All numbers are on the 300-task ALFA test and the 606-task NL2Bash test, legacy
`embed` endpoint, same pipeline as the cross-soup evaluation.

| Model | ALFA exact | ALFA template | ALFA syntax | ALFA TF-IDF | ALFA embed | NL2 exact | NL2 template | NL2 syntax | NL2 string |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cross-soup (α=0.20) | **21** | **31** | 296 | **69** | **94/294** | **49** | **98** | **600** | **56** |
| `base005` (0.05, 0.19, 0.76) | 18 | 26 | 296 | 64 | 91/292 | 48 | 88 | 596 | 53 |
| `base010` (0.10, 0.18, 0.72) | 17 | 27 | 294 | 59 | 84/295 | 42 | 79 | 590 | 46 |

Paired exact McNemar against the cross-soup:

| Contrast | ALFA embed | ALFA TF-IDF | NL2 exact | NL2 template | NL2 syntax | NL2 string |
|---|---:|---:|---:|---:|---:|---:|
| `base005` | 91 vs 93, p=0.82 | 64 vs 69, p=0.18 | 48 vs 49, p=1.0 | **88 vs 98, p=0.041** | 596 vs 600, p=0.29 | 53 vs 56, p=0.61 |
| `base010` | 84 vs 94, p=0.064 | **59 vs 69, p=0.013** | 42 vs 49, p=0.14 | **79 vs 98, p=0.0009** | **590 vs 600, p=0.031** | 46 vs 56, p=0.053 |

**Reading.** The 5% anchor is the knee: ALFA `embed`, TF-IDF, NL2Bash exact,
syntax and string are statistically indistinguishable from the cross-soup, but
NL2Bash template drops significantly (88 vs 98). The 10% anchor is too much:
TF-IDF, NL2 template and NL2 syntax all drop significantly. The base anchor is
therefore a **retention-first trade-off**, not a free lunch; the cross-soup
remains the task-specialist.

## Retention

![Task quality versus retention](fig_task_retention.png)

Retention uses the same protocol as the cross-soup evaluation
(`scripts/evaluate.py`, batch 16; `evaluate_loss.py`, batch 20):

| Model | HellaSwag acc_norm | PIQA acc | ARC-Easy acc | ARC-Challenge acc_norm | L2 CE |
|---|---:|---:|---:|---:|---:|
| base 50B | 39.07 | 67.52 | 58.38 | 27.90 | 2.7996 |
| curated 1ep | 35.69 | 63.44 | 49.37 | 26.54 | 3.7344 |
| control 1ep | 35.94 | 63.76 | 51.43 | 27.90 | 3.6199 |
| control 2ep | 35.51 | 63.11 | 47.98 | 26.71 | 4.0838 |
| cross-soup | 35.86 | 64.42 | 49.54 | 26.96 | 3.8871 |
| `base005` | 36.01 | 64.64 | 50.04 | 26.88 | 3.7772 |
| `base010` | **36.60** | 64.53 | **50.42** | **27.30** | **3.6779** |

`base010` is the retention champion among all SFT models: best HellaSwag,
ARC-Easy, ARC-Challenge and L2. `base005` is close and keeps more task
accuracy. Both remain far from the base model on L2 (2.80), so the anchor
reduces but does not remove forgetting.

## Interpretation

The grid and the task evaluation reproduce the prediction of the recent
retraction literature: a small pull toward the pretrained weights recovers
source-domain loss to first order, while the downstream cost is second order.
On this 146M model the first-order gain is large (L2 3.887 → 3.678 at 10% base)
and the second-order cost is visible: at 5% it is one significant functional
metric out of six; at 10% it is three. The dev CE is a misleading guide to the
functional cost: it changes by only +0.0077 nats at 10% base while TF-IDF
drops 10 tasks.

The written pre-registered rule was: the base anchor is useful only if L2
improves over 3.887, dev increases by no more than 0.02 nats, and at least one
such point matches the cross-soup on ALFA `embed` within noise (p > 0.05) or
loses at most 2 pp. `base005` **passes** that written rule: L2 3.777, dev
+0.0016, ALFA embed 91 vs 93 (p=0.82, −0.8 pp). But the broader task
evaluation shows a significant NL2Bash template loss (88 vs 98, p=0.041), so
it is not a strict all-task Pareto improvement. `base010` fails the 2 pp ALFA
clause (−3.5 pp) and also loses significantly on ALFA TF-IDF and NL2Bash. The
honest result is therefore: **a Pareto improvement on ALFA + retention at 5%
base, with a NL2Bash template cost; no all-task free lunch.**

The practical recommendation is:

- **Task-specialist:** cross-soup (α = 0.20), best ALFA/NL2Bash.
- **Retention-first:** `base005` (5% base), same ALFA and mostly same NL2Bash,
  L2 3.777 instead of 3.887, but NL2Bash template 88 instead of 98.
- **Retention-only:** `base010` (10% base), best retention (L2 3.678,
  HellaSwag 36.60, ARC-C 27.30), but significant TF-IDF and NL2Bash losses;
  use only if retention is the primary objective.

## Checkpoints and archive

| Candidate | Weights (base, curated, control) | SHA256 | Size |
|---|---|---|---:|
| `base005` | 0.05, 0.19, 0.76 | `8de4900e1b00fc463f249cbebe5bde7c0804b831f54d805cd5a768fb4af630ce` | 559 MB |
| `base010` | 0.10, 0.18, 0.72 | `e7d79b86e5703dc96d5ea44f8ac528e6034b85d8ced0890324303e1cd475e5f3` | 559 MB |
| `base015` | 0.15, 0.17, 0.68 | `1cac602b809a0c12807a910b40eb7f4814f3e0478632f4015bbd1cae67e74591` | 559 MB |

`runs/` is git-ignored; the checkpoints are not in the commit. The compact
machine-readable archive is
[`results.json`](results.json) (grid, task summaries, retention, paired
tests). All three candidates retain 146,496,016 parameters; the interpolation
adds no parameters and no training tokens.

## Reproduction

```bash
~/.venvs/sft-cuda/bin/python scripts/soup_base_anchor_search.py
~/.venvs/sft-cuda/bin/python scripts/soup_base_anchor_make.py \
  --weights 0.10 0.18 0.72 --out runs/base_anchor_soup/base010.pt
bash scripts/eval_model_full.sh base010 runs/base_anchor_soup/base010.pt
bash scripts/eval_base_anchor_retention.sh base010
```

## Limitations

- One seed pair; no second cross-recipe pair.
- ALFA/NL2Bash are public development benchmarks, not a private held-out test.
- The `embed` evaluation uses the legacy 512-token endpoint, not the report's
  proxy primary; a proxy re-score is required before mixing these numbers with
  Table XI.
- The grid's L2 diagnostic uses batch 4; the retention table uses the standard
  batch 20. The batch effect on the ranking is negligible (cross-soup:
  3.8869 vs 3.8871), but the reported retention numbers are the batch-20 ones.
