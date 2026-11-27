# Track E — NL2Bash instruction tuning

This directory contains the completed Track E study of the supplied 50B-token
MiniPLE checkpoint.

- [`report.md`](report.md) — IEEE-style report (method, data, protocol, results,
  ablations, discussion, limitations, reproducibility, references).
- [`experiment-ledger.md`](experiment-ledger.md) — run ledger with configs,
  commands, hashes, token budgets, wall-clock/GPU cost, results, and decisions.
- [`eval/README.md`](eval/README.md) — evaluation snapshot and reproduction
  commands.
- [`eval/result_curated.json`](eval/result_curated.json) and
  [`eval/result_control.json`](eval/result_control.json) — complete
  `templates/result.json` records for the two SFT arms.

## Result in one paragraph

Both arms start from `baselines/50b/final_l3_mix.pt` (SHA256 `957249a4…a7898`)
and use full fine-tuning, the frozen tokenizer and chat template, assistant-only
shifted loss, seed 1337, one epoch, and a fresh MuonAdamW optimizer. The curated
arm (`train_curated`, 27,899 examples, 489,884 assistant tokens, 872 unique
updates plus 20 replayed after a restart) reaches 26.94% ALFA `icalfa` embed,
18.67% ALFA TF-IDF, and 6.33% ALFA exact match. The token-matched control (`train_control_matched`, 24,777 examples,
489,875 assistant tokens, 775 updates) reaches 26.62% embed, 17.00% TF-IDF, and
5.33% exact. The base model reaches 1.68% embed, 0.33% TF-IDF, and 0% exact.

The primary curated-vs-control paired test is a tie: 78 vs 78 correct on the 292
ALFA tasks both arms scored, exact McNemar p = 1.0. The control has lower
assistant CE on dev, ALFA, NL2Bash, and audit-clean subsets, and retains slightly
better. The only unadjusted p < 0.05 is NL2Bash template match, where control is
better (86 vs 68, p = 0.0153), and it does not survive Bonferroni correction.
The defensible conclusion is a **negative/inconclusive result for this curation
bundle at this budget**, not a claim that data curation is harmful in general.

## Evidence status

All planned measurements are complete. `icalfa` embed attempted all 300 tasks
per checkpoint and scores 297/297/293 valid tasks for curated/base/control; the
remaining tasks are recorded benchmark errors (six 512-token legacy-Ollama
limits per affected model, plus one icalfa `list index out of range` for control
task 185), not silently scored. Both SFT arms forget on the four retention
benchmarks and frozen L2 CE relative to base; this is reported as a cost of
adaptation. Single seed, public-development-benchmark status, residual lexical
near duplicates, and the bundled-filter confound are disclosed in the report.
