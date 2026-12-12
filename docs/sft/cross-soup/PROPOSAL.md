# Experiment proposal — cross-recipe model soup

- Team / authors: Track E (student project, agent-assisted experiment)
- Primary track: E — instruction tuning
- One-sentence research question: can a weight-space average of the two
  complementary SFT checkpoints (curated 1-epoch = best ALFA, control 2-epoch
  = best NL2Bash) combine their functional strengths in a single model?
- Hypothesis and mechanism: both checkpoints start from the same pretrained
  weights and stay close in weight space after one to two SFT epochs. If they
  lie in the same low-loss basin (linear mode connectivity), a convex
  interpolation selected only on `dev` cross-entropy can retain the curated
  model's ALFA behaviour and the 2-epoch control model's NL2Bash gain, with no
  new training. A high loss barrier at every interpolation would falsify this
  and is itself a useful negative result.
- Primary metric and exact success criterion: ALFA `icalfa` functional score
  (same judge/backend for all models) and NL2Bash exact/template match. Success
  = the soup is at least as good as the better parent on both test benchmarks
  (ALFA embed and NL2Bash exact/template), with paired McNemar reported; a
  Pareto improvement on one benchmark with no loss on the other is reported as
  partial. Dev CE is used only to choose the interpolation weight.
- Control and treatment: controls are the two parent checkpoints, re-scored
  with the same evaluation pipeline. Treatment is the selected soup.
- Parameters: 146,496,016 total parameters (all averaged); no new trainable
  parameters. Expected peak VRAM for dev CE < 12 GiB; generation/eval as in the
  existing pipeline.
- Starting seed / checkpoint:
  - curated 1-epoch seed 1337: `runs/sft_curated_full/best_dev.pt`
  - control 2-epoch seed 1338: `runs/sft_control_2ep_mb16_s1338/best_dev.pt`
  - base: `baselines/50b/final_l3_mix.pt` (SHA256 `957249a4…a7898`)
- Data / tokenizer / splits: unchanged frozen NL2Bash processed splits
  (`dev` only for selection); no training data is re-read or reordered.
  SFT exposure and lineage of each parent are recorded in the existing ledger.
- Training token budget: zero additional training tokens. The soup has no new
  data exposure.
- GPU: one RTX 3090; estimated < 1 GPU-hour including full ALFA/NL2Bash
  evaluation. The dev sweep is a few minutes.
- Pilot / correctness check: verify that alpha=1 and alpha=0 reproduce the
  parents' dev CE; verify integer buffers match and parameter counts are
  unchanged; reject a soup whose dev CE is worse than both parents at every
  alpha (loss barrier).
- Stopping conditions: stop the sweep after the grid; do not evaluate a soup
  with dev CE above the best parent.
- Final evaluation / test plan: only after dev selection, run the existing
  ALFA (classic, TF-IDF, embed) and NL2Bash (classic) evaluation on the soup
  and the two parents with one identical backend. ALFA/NL2Bash are public
  development benchmarks; selection uses `dev` only, and the test scores are
  reported as development-benchmark evidence, not as a private held-out test.
- Primary references: Wortsman et al., "Model Soups" (2022); the existing
  Track E ledger and multi-epoch report.
- Code revisions: base `feature/sft-multiepoch` at `47a2ed0` plus this
  experiment; evaluation code as in `eval_nl2bash/`.
- Known risks: the two parents differ in data recipe and training horizon, so
  the interpolation may not be in one basin; the legacy 512-token Ollama
  endpoint is used for the comparison unless the proxy is started, so the new
  numbers must stay clearly labelled relative to the report's proxy primary.

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| parent A | curated 1-epoch, best ALFA | 1337 | 489,884 assistant | 0 (reuse) | existing | control |
| parent B | control 2-epoch, best NL2Bash | 1338 | 979,750 assistant | 0 (reuse) | existing | control |
| soup α | convex interpolation A/B, α on dev | — | 0 | < 1 | dev 0.9044 (< both parents); ALFA embed 31.97%, TF-IDF 23.00%, NL2Bash exact 8.09%; L2 CE 3.8871 | use as the new Track E model, subject to a proxy re-score and the retention trade-off |
