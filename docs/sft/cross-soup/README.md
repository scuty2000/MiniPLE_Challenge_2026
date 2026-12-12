# Cross-recipe model soup — Track E follow-up

**Date:** 12 December 2026
**Branch:** `feature/sft-multiepoch` (experiment added on top of `47a2ed0`)
**Proposal:** [`PROPOSAL.md`](PROPOSAL.md)
**Purpose:** test whether a weight-space average of the two complementary SFT
checkpoints — curated 1-epoch (best ALFA) and control 2-epoch seed 1338 (best
NL2Bash) — gives one model that is better than both on both benchmarks.

## Result in one paragraph

The dev-selected soup (α = 0.20 curated / 0.80 control 2ep) has **dev CE
0.9044**, lower than both parents (0.9233 and 1.0261). It is the best model on
every reported ALFA and NL2Bash metric: ALFA `embed` 94/294 = 31.97% (curated
29.39%, control 2ep 25.94%), ALFA TF-IDF 69/300 = 23.00% (19.00%, 18.33%),
ALFA exact 7.00% (6.00%, 5.00%), and NL2Bash exact 8.09% (5.12%, 6.93%) and
template 16.17% (11.55%, 15.18%). It significantly beats the control 2ep on
ALFA `embed` (+6.0 pp, p = 0.0021) and TF-IDF (+4.7 pp, p = 0.0066), and the
curated 1ep on NL2Bash exact (+2.97 pp, p = 0.0021) and template (+4.62 pp,
p = 0.0002). The ALFA `embed` gain over the curated 1ep is +2.6 pp but not
significant at 300 tasks (p = 0.47). No new training tokens were used; the
experiment costs < 1 GPU-hour including evaluation. This is a model-soup
variance-reduction result (Wortsman et al., 2022), not a new architecture.

## Method

- Parents: `runs/sft_curated_full/best_dev.pt` (curated 1-epoch, seed 1337)
  and `runs/sft_control_2ep_mb16_s1338/best_dev.pt` (control 2-epoch, seed
  1338). Both start from `baselines/50b/final_l3_mix.pt`.
- Weight average `α · curated + (1−α) · control2ep`, α in
  {0, 0.1, …, 1.0}; α selected **only on `dev` assistant CE**.
- The selected soup is `runs/soup_cross_curated1_control2ep_s1338.pt`
  (SHA256 `64897a85…62621b7`); parameters remain 146,496,016.
- Evaluation uses the same legacy 512-token `icalfa` backend as the
  2026-12-12 final re-evaluations, so it is comparable to the parent numbers
  in `docs/sft/multiepoch-report.md`, not to the proxy-primary table in
  `docs/sft/report.md`.

## Dev selection

![Dev assistant CE vs interpolation weight](fig_alpha.png)

| α (curated) | Dev CE |
|---:|---:|
| 0.0 (control 2ep) | 0.923275 |
| 0.1 | 0.910647 |
| **0.2** | **0.904352** |
| 0.3 | 0.905650 |
| 0.4 | 0.912791 |
| 0.5 | 0.922364 |
| 0.6 | 0.939479 |
| 0.7 | 0.955692 |
| 0.8 | 0.975893 |
| 0.9 | 1.000353 |
| 1.0 (curated 1ep) | 1.026109 |

The curve is convex with a minimum below both parents: no loss barrier between
the two fine-tuned checkpoints.

## ALFA (300 tasks, legacy backend)

| Model | Exact | Template | Syntax | TF-IDF | Embed |
|---|---:|---:|---:|---:|---:|
| curated 1ep | 18/300 = 6.00% | 30/300 = 10.00% | 293/300 = 97.67% | 57/300 = 19.00% | 87/296 = 29.39% |
| control 2ep s1338 | 15/300 = 5.00% | 27/300 = 9.00% | 293/300 = 97.67% | 55/300 = 18.33% | 76/293 = 25.94% |
| **soup α=0.20** | **21/300 = 7.00%** | **31/300 = 10.33%** | **296/300 = 98.67%** | **69/300 = 23.00%** | **94/294 = 31.97%** |

Paired exact McNemar (all tasks scored `ok` by both models):

| Contrast | Metric | Soup | Parent | Discordant | p |
|---|---|---:|---:|---:|---:|
| soup vs curated 1ep | embed | 93/293 | 86/293 | 31/38 | 0.470 |
| soup vs control 2ep | embed | 94/293 | 76/293 | 7/25 | **0.0021** |
| soup vs curated 1ep | TF-IDF | 69/300 | 57/300 | 20/32 | 0.126 |
| soup vs control 2ep | TF-IDF | 69/300 | 55/300 | 5/19 | **0.0066** |
| soup vs curated 1ep | exact | 21/300 | 18/300 | 10/7 | 0.629 |
| soup vs control 2ep | exact | 21/300 | 15/300 | 7/1 | 0.070 |

## NL2Bash (606 tasks)

| Model | Exact | Template | Syntax | String |
|---|---:|---:|---:|---:|
| curated 1ep | 31/606 = 5.12% | 70/606 = 11.55% | 596/606 = 98.35% | 36/606 = 5.94% |
| control 2ep s1338 | 42/606 = 6.93% | 92/606 = 15.18% | 597/606 = 98.51% | 53/606 = 8.75% |
| **soup α=0.20** | **49/606 = 8.09%** | **98/606 = 16.17%** | **600/606 = 99.01%** | **56/606 = 9.24%** |

Paired exact McNemar:

| Contrast | Metric | Soup | Parent | Discordant | p |
|---|---|---:|---:|---:|---:|
| soup vs curated 1ep | exact | 49/606 | 31/606 | 25/7 | **0.0021** |
| soup vs curated 1ep | template | 98/606 | 70/606 | 42/14 | **0.0002** |
| soup vs control 2ep | exact | 49/606 | 42/606 | 11/4 | 0.119 |
| soup vs control 2ep | template | 98/606 | 92/606 | 17/11 | 0.345 |

## Retention and limitations

Measured with the same protocol as `eval_nl2bash/run_all.sh`
(`scripts/evaluate.py` batch 16; `evaluate_loss.py` batch 20):

| Model | HellaSwag acc_norm | PIQA acc | ARC-Easy acc | ARC-Challenge acc_norm | L2 CE |
|---|---:|---:|---:|---:|---:|
| base 50B | 39.07 | 67.52 | 58.38 | 27.90 | 2.7996 |
| curated 1ep | 35.69 | 63.44 | 49.37 | 26.54 | 3.7344 |
| control 1ep | 35.94 | 63.76 | 51.43 | 27.90 | 3.6199 |
| control 2ep s1338 | 35.51 | 63.11 | 47.98 | 26.71 | 4.0838 |
| **soup α=0.20** | **35.86** | **64.42** | 49.54 | 26.96 | 3.8871 |

The soup recovers most of the 2-epoch parent's forgetting (L2 3.887 vs 4.084)
and has the best SFT PIQA, but it is still worse than the curated 1-epoch
parent on L2 CE (3.734). The task gains are therefore a trade-off, not a free
lunch.

Limitations: the soup is selected on `dev` (NL2Bash), so the selection favours
the control 2ep; ALFA and NL2Bash are public development benchmarks; the
legacy `embed` backend has benchmark errors and is not the report's proxy
primary; only one seed pair was averaged; this is a Track E follow-up, not a
Tier-1 benchmark claim.

## References

- Wortsman, M., Ilharco, G., Gadre, S. Y., Roelofs, R., Gontijo-Lopes, R.,
  Morcos, A. S., Namkoong, H., Farhadi, A., Carmon, Y., Kornblith, S., &
  Schmidt, L. (2022). *Model Soups: Averaging Weights of Multiple Fine-tuned
  Models Improves Accuracy without Increasing Inference Time.* ICML.
- Frankle, J., Dziugaite, G. K., Roy, D. M., & Carbin, M. (2020). *Linear Mode
  Connectivity and the Lottery Ticket Hypothesis.* ICML.

## Reproduction

```bash
~/.venvs/sft-cuda/bin/python scripts/soup_cross_search.py
bash scripts/eval_cross_soup.sh
bash scripts/eval_cross_retention.sh
```

Key artifacts:

- `runs/soup_cross_search.json` — dev grid and selected α.
- `runs/soup_cross_curated1_control2ep_s1338.pt` — selected soup checkpoint.
- `runs/eval_cross_soup/` — ALFA/NL2Bash predictions, classic, TF-IDF, embed.
- `runs/eval_cross_retention/` — retention/L2 for the soup and the 2-epoch
  parent.
- `scripts/compare_icalfa.py` — paired tests; output
  `runs/eval_cross_soup/paired_icalfa.json`.
- `docs/sft/cross-soup/results.json` — compact machine-readable archive of
  the dev grid, ALFA/NL2Bash summaries, retention, and paired tests.

`runs/` is git-ignored: the 586 MB soup checkpoint and the parent checkpoints
are not in the commit. `results.json` preserves the measurements; the soup can
be regenerated from the two parent checkpoints with the script.
