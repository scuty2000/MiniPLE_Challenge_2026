# Post-hoc 2x2 factorial results

> **Backend note (12 Dec 2026).** The ALFA `embed` column uses the legacy
> Ollama endpoint. The report's primary comparison is the truncating proxy
> re-score: curated 81/300 = 27.00%, control 79/299 = 26.42% (paired 80 vs 79,
> p = 1.0); see `docs/sft/eval/README.md` and
> `docs/review/track_e_review_2026-12-12.md`. The factorial interaction
> estimates in the report are based on the proxy re-score.

Common valid ALFA tasks across all four arms: **289** (0..299).

| Arm | Quality | Cap | Rows | Assistant tokens | ALFA embed | ALFA TF-IDF | Exact | Template | Syntax | ALFA CE | NL2Bash CE | L2 CE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| control | 0 | 0 | 24,777 | 489,875 | 26.62% | 17.06% | 5.33% | 8.00% | 96.33% | 0.9026 | 0.9263 | 3.6199 |
| cap_only | 0 | 1 | 26,877 | 489,873 | 24.07% | 12.67% | 4.67% | 8.33% | 99.33% | 0.9336 | 1.0132 | 3.6946 |
| quality_only | 1 | 0 | 25,620 | 489,857 | 22.60% | 13.33% | 5.33% | 9.33% | 99.00% | 0.8874 | 0.9259 | 3.7005 |
| curated | 1 | 1 | 27,899 | 489,884 | 26.94% | 18.67% | 6.33% | 10.67% | 97.67% | 0.9407 | 1.0023 | 3.7344 |

## Factorial contrasts

| Contrast | Embed Δ (pp) | Embed p | CE Δ (nats) [95% CI] |
|---|---:|---:|---:|
| quality_only_vs_control | -4.15 | 0.155 | -0.0163 [-0.0315, -0.0015] |
| curated_vs_cap_only | +2.77 | 0.3961 | +0.0087 [-0.0068, +0.0238] |
| cap_only_vs_control | -2.77 | 0.403 | +0.0302 [+0.0088, +0.0516] |
| curated_vs_quality_only | +4.15 | 0.155 | +0.0552 [+0.0331, +0.0779] |

Embed interaction (curated - cap_only) - (quality_only - control): +6.92 pp [-1.04, +14.88].
TF-IDF interaction: +9.69 pp [+3.11, +16.61].
Exact interaction: +1.04 pp [-2.08, +4.15].
Template interaction: +0.35 pp [-3.46, +4.15].
CE interaction: +0.0250 nats [+0.0046, +0.0459].

## Utility mechanism

| Arm | find prediction rate | find-gold accuracy | non-find-gold accuracy | mean utility Jaccard |
|---|---:|---:|---:|---:|
| control | 38.75% | 40.91% | 18.44% | 0.5404 |
| cap_only | 30.45% | 26.36% | 22.91% | 0.5419 |
| quality_only | 34.26% | 28.18% | 19.55% | 0.5360 |
| curated | 24.91% | 27.27% | 26.82% | 0.5349 |

## Audit-clean ALFA

Removing the 12 tasks near-duplicated by either main arm leaves **278** tasks.

| Arm | Embed accuracy | ALFA CE |
|---|---:|---:|
| control | 26.62% | 0.9126 |
| cap_only | 23.38% | 0.9408 |
| quality_only | 22.30% | 0.9008 |
| curated | 26.26% | 0.9501 |

![interaction](interaction.png)

![dev curves](dev_curves.png)

This is a post-hoc analysis. It isolates the utility cap from the rest of the curation bundle but still confounds filters with example count, command length, and utility mix. Component TF-IDF p-values in this summary use the common 289-task set; the report's Table F4 uses the pair-specific 299/300 pairs for component contrasts and the common set for the interaction CI.
