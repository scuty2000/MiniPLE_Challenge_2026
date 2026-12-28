# Track E — NL2Bash instruction tuning

This directory contains the completed Track E study of the supplied 50B-token
MiniPLE checkpoint.

- [`report.md`](report.md) — IEEE-style report (method, data, protocol, results,
  ablations, discussion, limitations, reproducibility, references).
- [`experiment-ledger.md`](experiment-ledger.md) — run ledger with configs,
  commands, hashes, token budgets, wall-clock/GPU cost, results, and decisions.
- [`eval/README.md`](eval/README.md) — evaluation snapshot, seed/IFEval/calibration
  summaries, and reproduction commands.
- [`eval/result_curated.json`](eval/result_curated.json) and
  [`eval/result_control.json`](eval/result_control.json) — complete
  `templates/result.json` records for the two SFT arms, including the proxy
  re-score, five-seed replication, IFEval, and human calibration.
- [`factorial/README.md`](factorial/README.md) — post-hoc 2x2 factorial
  (utility cap × quality filters), with splits, audit, results, and figures.
- [`ensemble/README.md`](ensemble/README.md) — exploratory oracle complementarity
  and label-free cross-model candidate selection (legacy-endpoint embed scores).

## Result in one paragraph

Both arms start from `baselines/50b/final_l3_mix.pt` (SHA256 `957249a4…a7898`)
and use full fine-tuning, the frozen tokenizer and chat template, assistant-only
shifted loss, seed 1337, one epoch, and a fresh MuonAdamW optimizer. The curated
arm (`train_curated`, 27,899 examples, 489,884 assistant tokens, 872 unique
updates plus 20 replayed after a restart) reaches **27.00% ALFA `icalfa` `embed`
(proxy re-score, 81/300)**, 18.67% ALFA TF-IDF, and 6.33% ALFA exact match. The
token-matched control (`train_control_matched`, 24,777 examples, 489,875
assistant tokens, 775 updates) reaches **26.42% `embed` (proxy, 79/299; only
task 185, an `icalfa` bug, errors)**, 17.00% TF-IDF, and 5.33% exact. The base
model reaches 2.00% `embed` (proxy, 6/300), 0.33% TF-IDF, and 0% exact.

The primary curated-vs-control paired test is a tie: curated solves 80 and
control 79 of the 299 ALFA tasks both arms scored with the proxy, exact McNemar
p = 1.0. The earlier legacy-endpoint run gave 78 vs 78 on 292 shared tasks
(p = 1.0); those legacy numbers are kept as a historical record. The control has
lower assistant CE on dev, ALFA, NL2Bash, and audit-clean subsets, and retains
slightly better. The only unadjusted p < 0.05 is NL2Bash template match, where
control is better (86 vs 68, p = 0.0153), and it does not survive Bonferroni
correction. The defensible conclusion is a **negative/inconclusive result for
this curation bundle at this budget**, not a claim that data curation is harmful
in general.

The pre-registered five-seed replication confirms the tie: curated − control on
`embed` is **+1.25 pp, 95% CI [−1.82, +4.32]** (curated mean 25.20%, control
23.95%); TF-IDF is +0.32 pp [−2.86, +3.51]. Control keeps reliably lower dev,
ALFA, and L2 cross-entropy across seeds. On IFEval (541 prompts), prompt-level
strict accuracy is 13.0% (curated), 13.3% (control), and 13.5% (base), all below
the 25.0% echo floor; the SFT prompt prefix and fine-tuning are confounded in
this measurement. A blind two-annotator calibration on 100 stratified ALFA
predictions finds moderate agreement between both judges and humans (Cohen's
κ 0.54 for `embed`, 0.55 for TF-IDF); the human-estimated accuracy is 19.1%
curated versus 28.3% control, a post-hoc difference whose interval reaches zero.

A post-hoc 2x2 factorial separates the cap from the remaining quality filters.
On the primary proxy `embed` judge, both components alone are below control
(cap-only 24.00%, quality-only 24.00%, control 26.42%); the combination is best
(curated 27.00%) but not significantly above control. The primary embed
interaction is **+5.35 pp** on 299 common tasks (95% CI [−2.34, +13.04]; legacy
endpoint: +6.92 pp [−1.04, +14.88] on 289 tasks) and the TF-IDF interaction is
+9.69 pp [+3.11, +16.61]. On NL2Bash, quality-only is the strongest arm
(template 89/606 vs curated 68/606, p = 0.0075) and cap-only is significantly
worse than control (62/606 vs 86/606, p = 0.0007). The cap trades NL2Bash/CE for
ALFA functional behaviour; there is no single globally best arm. The factorial
is one-seed and post-hoc, not a superiority claim.

The two main SFT arms are complementary in the exploratory legacy-endpoint
ensemble analysis: an oracle choosing the better ALFA candidate per task would
score 108/292 = 36.99% versus 78/292 for each arm; label-free CE-confidence
selectors do not recover that headroom (best selector 17 exact/30 template vs
curated 19/32). The oracle is a diagnostic, not a model result, and the ensemble
scores were not re-scored through the proxy.

## Evidence status

All planned measurements are complete. The truncating-proxy re-score is the
primary `icalfa` embed result: proxy errors are zero for curated, base,
quality-only and cap-only, and only task 185 (an `icalfa` `list index out of
range` bug) for control. The legacy 512-token Ollama endpoint errors (curated 3,
control 7, base 3, quality-only 8, cap-only 5) are disclosed and kept as a
historical run. The main arms have five seeds each; the factorial and ensemble
analyses are single-seed/post-hoc. Both SFT arms forget on the four retention
benchmarks and frozen L2 CE relative to base; this is reported as a cost of
adaptation. Public-development-benchmark status, residual lexical near
duplicates, the bundled-filter confound, and the IFEval prompt-prefix confound
are disclosed in the report.
