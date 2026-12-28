# Post-hoc factorial ablation: utility cap vs quality filters

**Status:** planned and launched after the main curated-vs-control result was
known. This is an explicitly **post-hoc** follow-up, not a preregistered
confirmation. The main report's conclusion is unchanged unless the new arms
provide a statistically credible mechanism.

## Question

The main experiment compares the full curated recipe (quality filters + a
per-utility cap) with a token-matched random sample of the same clean pool.
It cannot say whether the observed differences come from the **utility cap**
(which removes 6,966 eligible `find` rows) or from the **quality filters**
(syntax, placeholder, multiline, prompt/command length). This 2x2 factorial
separates the two.

## Design

All arms use the same frozen `train_clean` pool (35,661 rows, already
decontaminated against dev, ALFA test, and NL2Bash test), the same tokenizer
and chat template, seed 1337, and a target of **489,884 unmasked assistant
tokens** (the curated budget; the existing control is 489,875, a 9-token
sampler residual).

| Arm | Quality filters | Utility cap | Construction |
|---|---|---|---|
| Control (`train_control_matched`, existing) | no | no | random stable-order sample of `train_clean` to 489,875 assistant tokens |
| Cap-only (`train_cap_only`, new) | no | yes | per-utility cap 2,000 on `train_clean`, then stable-order sample to 489,884 |
| Quality-only (`train_quality_only`, new) | yes | no | syntax/placeholder/multiline/121-char command/211-char prompt filters, then stable-order sample to 489,884 |
| Curated (`train_curated`, existing) | yes | yes | the main recipe; 489,884 assistant tokens |

Quality filters are exactly those used by the main pipeline: no newline in the
command, no `{{...}}` placeholder, command ≤ 121 characters, prompt ≤ 211
characters, and `bashlex` syntax-valid. The cap keeps the first 2,000 rows per
utility in stable hash order, matching `data_pipeline/splits.py`.

The split builder reproduces `train_curated` from `train_clean` and refuses to
write the new splits if the reproduced curated IDs/hash do not match the
existing frozen split.

## Training outcome (measured)

| Arm | Rows | Non-padding input tokens | Assistant tokens | Updates | Final dev CE | Active train time |
|---|---:|---:|---:|---:|---:|---:|
| Control (existing) | 24,777 | 1,173,869 | 489,875 | 775 | **0.95990** | 221.0 s |
| Quality-only | 25,620 | 1,182,896 | 489,857 | 801 | **0.95971** | 565.8 s |
| Cap-only | 26,877 | 1,174,530 | 489,873 | 840 | **1.03403** | 575.5 s |
| Curated (existing) | 27,899 | 1,186,730 | 489,884 | 872 | **1.02683** | 285.3 s |

The dev-CE pattern is already a clean 2x2: the two no-cap arms are at
0.9597-0.9599, the two cap arms at 1.0268-1.0340. The cap main effect is about
+0.07 nats; the quality-filter main effect is about zero. The new arms' active
times include unusually slow checkpoint writes on the shared disk and are not a
speed comparison.

## Functional result

The full tables are in [`summary.md`](summary.md); the machine-readable record
is [`results.json`](results.json). Headline values:

Main results use the **proxy re-score** (primary `embed` judge; report Table XX);
the legacy-endpoint values are kept in `summary.md` and report Table XX as a
historical comparison.

| Arm | ALFA embed (proxy, primary) | ALFA TF-IDF | ALFA exact | ALFA CE | NL2Bash template | L2 CE |
|---|---:|---:|---:|---:|---:|---:|
| Control | 26.42% (79/299) | 17.06% (51/299) | 16 | 0.9026 | 86/606 | 3.6199 |
| Cap-only | 24.00% (72/300) | 12.67% (38/300) | 14 | 0.9336 | 62/606 | 3.6946 |
| Quality-only | 24.00% (72/300) | 13.33% (40/300) | 16 | **0.8874** | **89/606** | 3.7005 |
| Curated | **27.00% (81/300)** | **18.67% (56/300)** | **19** | 0.9407 | 68/606 | 3.7344 |

Proxy embed has one error, control task 185 (`icalfa` bug); all other arms have
zero errors. TF-IDF is 300 except control (299, the same task-185 error). Both
components alone are below control on the primary proxy `embed` judge
(quality-only −2.68 pp, p = 0.358; cap-only −2.34 pp, p = 0.477); the combination
is best but not significantly above control. The primary proxy interaction is
**+5.35 pp** on 299 common tasks (95% CI [−2.34, +13.04]); the legacy-endpoint
interaction on 289 tasks is +6.92 pp [−1.04, +14.88]. The TF-IDF interaction is
**+9.69 pp** [+3.11, +16.61]. On NL2Bash, quality-only is the strongest arm
(template 89/606 vs curated 68/606, p = 0.0075; cap-only 62/606 vs control
86/606, p = 0.0007). The cap is therefore not globally beneficial: it trades
NL2Bash and likelihood for ALFA functional behavior. There is no single
globally best arm. The primary embed interaction is not significant; the TF-IDF
and CE interactions are. Treat this as a one-seed post-hoc mechanism, not a
superiority claim.

## Training and evaluation

Same SFT recipe as the main arms: `train_sft.py`, one epoch, micro-batch 8 ×
gradient accumulation 4, max sequence length 2,048, LR 1e-4 / Muon 2e-4,
warmup 50, seed 1337, BF16, fresh optimizer, assistant-only shifted loss.
Outputs: `runs/sft_cap_only_full/` and `runs/sft_quality_only_full/`.

Evaluation: the same `eval_nl2bash/run_all.sh` pipeline as the main arms:
ALFA generation, `icalfa` TF-IDF and `embed` (initial legacy Ollama endpoint,
then the Linux truncating-proxy re-score used as the primary result; legacy
values and errors are reported separately), exact/template/syntax, masked CE,
NL2Bash, retention, and frozen L2 CE. No test data is used for training or model
selection.

Infrastructure note: the first quality-only evaluation attempt hit stale
Docker container names left by an earlier stopped evaluation and produced 31
task errors before it was stopped. That directory is preserved as
`runs/eval_nl2bash/quality_only_dockerfail`; after removing the stale
`intercode-*` containers, the clean rerun produced no such errors. The model
predictions were unchanged. The first cap-only attempt was interrupted by a
transient ENOSPC on the shared host after 96 valid embed cache entries; the
cache was repaired and the run resumed, completing `rc=0` at 02:55:38 UTC.
No score was imputed.

## Analysis plan

- Primary: ALFA `icalfa` `embed` accuracy on the tasks valid for the compared
  arms, with exact McNemar tests against curated and control.
- Secondary: TF-IDF, exact/template/syntax, masked CE, NL2Bash, retention,
  L2 CE.
- Factorial view: estimate the quality main effect (quality-only vs control;
  curated vs cap-only), the cap main effect (cap-only vs control; curated vs
  quality-only), and the interaction.
- Because this is post-hoc and the 300-task test has limited power, no
  multiplicity-adjusted superiority claim will be made from a single p < 0.05.
  Negative and null results are reported.

## Decision rule

- If one component produces a consistent, significant functional gain over its
  no-component counterpart and the interaction is small, the main report's
  discussion will attribute the effect to that component.
- If both components are null or the interaction dominates, the conclusion
  remains that the bundle effect is not attributable at this budget.
- Any new best model is reported as an exploratory configuration, not as a
  replacement for the pre-specified curated-vs-control comparison.
