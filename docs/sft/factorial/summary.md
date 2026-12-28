# Post-hoc 2x2 factorial results

Common valid ALFA tasks across all four arms: **299** with the proxy re-score (all arms except control task 185) and **289** with the legacy endpoint (0..299).

## Primary results (proxy embed; report Table XX)

| Arm | Quality | Cap | Rows | Assistant tokens | ALFA embed (proxy) | ALFA embed (legacy) | ALFA TF-IDF | Exact | Template | Syntax | ALFA CE | NL2Bash CE | L2 CE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control | 0 | 0 | 24,777 | 489,875 | 26.42% (79/299) | 26.62% | 17.06% | 5.33% | 8.00% | 96.33% | 0.9026 | 0.9263 | 3.6199 |
| cap_only | 0 | 1 | 26,877 | 489,873 | 24.00% (72/300) | 24.07% | 12.67% | 4.67% | 8.33% | 99.33% | 0.9336 | 1.0132 | 3.6946 |
| quality_only | 1 | 0 | 25,620 | 489,857 | 24.00% (72/300) | 22.60% | 13.33% | 5.33% | 9.33% | 99.00% | 0.8874 | 0.9259 | 3.7005 |
| curated | 1 | 1 | 27,899 | 489,884 | 27.00% (81/300) | 26.94% | 18.67% | 6.33% | 10.67% | 97.67% | 0.9407 | 1.0023 | 3.7344 |

The proxy embed has no benchmark errors except control task 185 (`icalfa` bug); the legacy column is historical.

## Factorial contrasts (primary proxy embed)

| Contrast | Embed Δ (pp) | Embed p | CE Δ (nats) [95% CI] |
|---|---|---|---|
| quality_only_vs_control | -2.68 | 0.3581 | -0.0163 [-0.0315, -0.0015] |
| curated_vs_cap_only | +2.68 | 0.3961 | +0.0087 [-0.0068, +0.0238] |
| cap_only_vs_control | -2.34 | 0.4767 | +0.0302 [+0.0088, +0.0516] |
| curated_vs_quality_only | +3.01 | 0.3057 | +0.0552 [+0.0331, +0.0779] |

Proxy embed interaction on 299 common tasks: **+5.35 pp [-2.34, +13.04]**.
Legacy-endpoint embed contrasts on 289 common tasks: quality_only_vs_control -4.15 (p=0.155), curated_vs_cap_only +2.77 (p=0.396), cap_only_vs_control -2.77 (p=0.403), curated_vs_quality_only +4.15 (p=0.155); legacy interaction **+6.92 pp [-1.04, +14.88]**.
TF-IDF interaction: **+9.69 pp [+3.11, +16.61]** on the 289 common tasks; on the 299-task set used for the proxy embed analysis it is +9.36 pp [+3.01, +16.05].
Exact interaction: +1.04 pp [-2.08, +4.15].
Template interaction: +0.35 pp [-3.46, +4.15].
CE interaction: +0.0250 nats [+0.0046, +0.0459].

## Utility mechanism (legacy-endpoint embed, n = 289)

| Arm | find prediction rate | find-gold accuracy | non-find-gold accuracy | mean utility Jaccard |
|---|---|---|---|---|
| control | 38.75% | 40.91% | 18.44% | 0.5404 |
| cap_only | 30.45% | 26.36% | 22.91% | 0.5419 |
| quality_only | 34.26% | 28.18% | 19.55% | 0.5360 |
| curated | 24.91% | 27.27% | 26.82% | 0.5349 |

## Audit-clean ALFA

Primary proxy embed on the audit-clean subset (12 tasks near-duplicated by either main arm removed; control has 287 valid tasks because task 185 is an error): control 25.78% (74/287), cap_only 22.92% (66/288), quality_only 23.26% (67/288), curated 26.39% (76/288).

Legacy-endpoint embed on the 278-task audit-clean subset (report Table XXV):

| Arm | Legacy embed accuracy | ALFA CE |
|---|---|---|
| control | 26.62% | 0.9126 |
| cap_only | 23.38% | 0.9408 |
| quality_only | 22.30% | 0.9008 |
| curated | 26.26% | 0.9501 |

![interaction](interaction.png)

![dev curves](dev_curves.png)

This is a post-hoc analysis. It isolates the utility cap from the rest of the curation bundle but still confounds filters with example count, command length, and utility mix.
