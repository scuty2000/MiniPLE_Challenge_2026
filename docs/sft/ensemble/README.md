# Cross-model candidate selection (post-hoc)

**Status:** exploratory, label-free inference-time experiment. No new training
and no test labels are used to select a candidate. The main curated-vs-control
result remains the primary comparison.

## Motivation

This exploratory analysis uses only the **legacy-endpoint** ALFA `icalfa` `embed`
scores; the selector predictions were not re-scored through the truncating
proxy. The primary report result is the proxy tie (curated 80 vs control 79 on
299 shared tasks, p = 1.0; full scores 81/300 vs 79/299). On the legacy endpoint
the two SFT arms tie 78/78 on 292 shared tasks, but they are not failing on the
same tasks. On the 292 tasks valid for both, 48 are solved by both, 30 only by
curated, and 30 only by control. An oracle that could choose the better
candidate per task would score **108/292 = 36.99%**, versus 26.94% for curated
and 26.62% for control (legacy values). That 10-point headroom is a
complementarity signal, not a deployable result.

The same complementarity appears in the static metrics and TF-IDF:

| Metric | Curated | Control | Oracle union | Oracle headroom |
|---|---:|---:|---:|---:|
| ALFA `icalfa` embed (legacy endpoint, 292 shared) | 78 | 78 | 108 | +30 |
| ALFA `icalfa` TF-IDF (299 shared) | 55 | 51 | 73 | +18 |
| ALFA exact (300) | 19 | 16 | 25 | +6 |
| ALFA template (300) | 32 | 24 | 39 | +7 |
| ALFA syntax (300) | 293 | 289 | 296 | +3 |

The oracle numbers use the held-out labels only for this diagnostic and are
never presented as model scores.

## Experiment

For each ALFA task, the curated and control models each produced one greedy
candidate. We score both candidates under both SFT models with the same
assistant-only masked CE used in training, then apply four **label-free**
selectors:

| Selector | Rule |
|---|---|
| `self` | choose the curated candidate under the curated model or the control candidate under the control model, whichever has lower CE |
| `cross_mean` | choose the candidate with lower mean CE under the two models |
| `curated` | score both candidates with the curated model and choose the lower-CE one |
| `control` | score both candidates with the control model and choose the lower-CE one |
| `shorter` | choose the shorter candidate (a simple length prior) |

The selected command is then scored by the ordinary classic metrics and, for
the best selector, by the unmodified `icalfa` `embed`/TF-IDF judges. Selection
never reads `bash`, `bash2`, difficulty, or judge output.

## Classic-metric result

The label-free selectors were evaluated with the normal classic metrics. The
exploratory legacy-endpoint `icalfa` embed result for the best classic selector
(`shorter`) is reported below; these scores are not the primary proxy result.

| Selector | Exact | Template | Syntax | Selected curated/control |
|---|---:|---:|---:|---:|
| Curated alone | 19 | 32 | 293 | 300 / 0 |
| Control alone | 16 | 24 | 289 | 0 / 300 |
| `self` | 17 | 27 | 290 | 149 / 151 |
| `cross_mean` | 15 | 23 | 290 | 147 / 153 |
| curated-model judge | 17 | 30 | 290 | 234 / 66 |
| control-model judge | 15 | 22 | 289 | 85 / 215 |
| `shorter` | **21** | **32** | **296** | 203 / 97 |
| Oracle union (not deployable) | 25 | 39 | 296 | n/a |

The confidence selectors do **not** recover the oracle headroom: each model
strongly prefers its own candidate (curated-model mean CE 0.426 on curated
candidates vs 0.570 on control candidates; control-model 0.629 vs 0.429), so
the selectors mostly reproduce a coin flip. A simple length prior (`shorter`)
recovers 2 exact matches and 3 syntax-valid commands over curated, but not
template accuracy; the paired discordant counts are 1/3 (exact, p = 0.625),
3/3 (template, p = 1.0), and 0/3 (syntax, p = 0.25), so none is significant. This is a
negative result for label-free confidence selection, not evidence that the
oracle headroom is usable.

## Functional result

The `shorter` selector was scored by both unmodified `icalfa` judges on the
legacy endpoint (not re-scored through the proxy). Embed:
**82/294 = 27.89%** (6 benchmark errors) versus curated 80/297 = 26.94% and
control 78/293 = 26.62% (all legacy-endpoint values); paired +3 on 294 shared tasks (10/7 discordant, exact
McNemar p = 0.6291) against curated, and +3 on 292 shared (24/21, p = 0.7660)
against control. TF-IDF: **55/299 = 18.39%** (1 benchmark error) versus
curated 56/300 = 18.67% and control 51/299 = 17.06%; on 299 shared tasks it is
55 vs 55 against curated (7/7, p = 1.0) and 55 vs 51 against control (16/12,
p = 0.5716). None of the classic or functional differences is significant. The length prior therefore recovers only a small
point-estimate gain, not the 10-point oracle headroom, and it is not a
deployable ensemble result. A learned selector or execution-aware reranking
would require test-time feedback that is unavailable here.

## Interpretation rule

- A selector that improves exact/template or `icalfa` accuracy over both arms
  is an exploratory ensemble win; report the gain and its paired uncertainty.
- A selector that does not improve is a negative result: the oracle headroom is
  real but not accessible with this simple confidence rule. The oracle number
  is not reported as a model score.
- Any selected-command result is a post-hoc configuration, not a replacement
  for the pre-specified curated-vs-control comparison.
