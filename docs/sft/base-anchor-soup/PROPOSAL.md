# Base-anchored three-way soup — proposal and pre-registration

**Date:** 13 December 2026
**Branch:** `feature/base-anchored-soup` (from `feature/sft-multiepoch` @ `7fce8ff`)
**Status:** complete; results and decision in [`README.md`](README.md).

## Question

Does a small weight on the pretrained base recover retention while keeping the
cross-recipe soup's ALFA/NL2Bash accuracy?

The cross-recipe soup (curated 1ep × control 2ep seed 1338, α = 0.20) is the
best task model so far: ALFA embed 94/294 = 31.97%, TF-IDF 69/300 = 23.00%,
NL2Bash exact 49/606 = 8.09%. Its weakness is retention: frozen L2 CE 3.887,
worse than the curated 1ep (3.734) and the control 1ep (3.620).

Recent work on forgetting (Liang & Yang, arXiv:2612.03595) shows that globally
retracting the fine-tuned update toward the pretrained weights reduces
pretraining loss to first order, with only second-order task cost. WiSE-FT
(Wortsman et al., 2022) and BaM (Alexandrov et al., 2024) make the same
prediction in weight space: a small interpolation with the base can recover
source-domain behavior at little target cost. This experiment tests that
prediction on the Track E checkpoints.

## Method

Three-way convex combination:

```
w_base * base + w_curated * curated_1ep_s1337 + w_control * control_2ep_s1338
w_base + w_curated + w_control = 1
```

Grid:

- `w_base ∈ {0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50}` with the
  cross-soup 20/80 curated/control ratio inside the SFT part;
- sensitivity ratios 0.10/0.30/0.40 at `w_base = 0.10, 0.20`.

Each grid point is evaluated on `dev` assistant CE and on the frozen L2 CE
(128 × 2048 targets). **Selection uses dev CE only**; L2 is a retention
diagnostic, not a task-selection metric. No ALFA/NL2Bash test data is read
during selection.

## Pre-registered reading rule

The base anchor is useful only if:

1. a point improves L2 CE over the cross-soup (3.887) **and** increases dev CE
   by no more than 0.02 nats; and
2. at least one such point matches the cross-soup on ALFA `embed` within noise
   (paired McNemar p > 0.05) or loses at most 2 pp.

If every point with better L2 loses more than 2 pp ALFA embed, the honest
result is a trade-off, not a win. If a point improves L2 and matches the task
metrics, it is a strict Pareto improvement and becomes the recommended model.

## Grid result (dev and L2 only)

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

The curve is monotone: every 0.05 of base weight buys about 0.10 nats of L2
recovery at a growing dev cost. The knee candidates are `w_base = 0.05` and
`w_base = 0.10`; `w_base = 0.15` is the first point whose L2 beats all 1-epoch
parents (3.588 vs 3.620/3.734/4.084) while its dev CE (0.922) is still better
than the control 2ep parent (0.923).

## Candidate evaluations (completed)

Full ALFA + NL2Bash + retention evaluations were run for:

- `base005` = (0.05, 0.19, 0.76): L2 **3.777**, dev 0.905951, ALFA embed
  91/292 vs 94/294 (p=0.82), TF-IDF 64 vs 69 (p=0.18), NL2Bash exact 48 vs 49
  (p=1.0), template **88 vs 98 (p=0.041)**, syntax 596 vs 600 (p=0.29). It
  meets the written ALFA+retention rule, but not an all-task criterion.
- `base010` = (0.10, 0.18, 0.72): L2 **3.678**, dev 0.912019, ALFA embed
  84/295 vs 94/294 (p=0.064, −3.5 pp), TF-IDF **59 vs 69 (p=0.013)**, NL2Bash
  template **79 vs 98 (p=0.0009)**, syntax **590 vs 600 (p=0.031)**. It is the
  retention champion, not a task-preserving win.
- `base015` = (0.15, 0.17, 0.68): grid-only; L2 3.588, dev 0.922046. Not
  task-evaluated because 0.10 already lost too much task accuracy.

Decision: cross-soup remains the task-specialist; `base005` is the
retention-first knee; `base010` is the retention-only endpoint.

## Cost

- Grid: ~3 minutes on one RTX 3090 (15 points × dev + L2).
- Full task evaluation: ~25 minutes per candidate (legacy backend).
- Retention: ~3 minutes per candidate.
- No new training tokens; no new data.

## Limitations

- One seed pair; no second cross-recipe pair.
- ALFA/NL2Bash are public development benchmarks, not a private held-out test.
- The legacy `embed` endpoint is not the report's proxy primary; a proxy
  re-score is required before mixing these numbers with Table XI.
- The base checkpoint is a pretraining checkpoint; interpolating it can change
  the token distribution in ways that dev/L2 do not fully capture.
