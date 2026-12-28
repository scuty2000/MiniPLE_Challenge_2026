<p align="center">
  <img src="./assets/readme/hero.svg" width="100%" alt="MiniPLE Track E: data quality vs. quantity in NL-to-Bash fine-tuning. Primary ALFA embed result: curated 27.00% versus control 26.42%, five-seed difference +1.25 pp with 95% CI from -1.82 to +4.32. A real training example shows the natural-language request for the top five CPU-consuming processes and its Bash command.">
</p>

<p align="center">
  <strong>Luca Scutigliani · Simone Mazzi · Alessio Marini</strong><br>
  Sapienza University of Rome · MiniPLE Challenge 2026
</p>

<p align="center">
  <strong>Start here:</strong>
  <a href="docs/sft/report.md">Full report</a> ·
  <a href="docs/sft/eval/README.md">Evaluation records</a> ·
  <a href="docs/sft/experiment-ledger.md">Experiment ledger</a> ·
  <a href="docs/sft/factorial/README.md">Factorial</a> ·
  <a href="docs/sft/ensemble/README.md">Ensemble</a>
</p>

## What this study asks

**Can a curated NL→Bash dataset beat a token-matched random control?** Starting from the supplied 50B-token MiniPLE checkpoint (`146,496,016` parameters), we ran full assistant-only supervised fine-tuning and evaluated the base, curated, and control models on InterCode-ALFA, NL2Bash, retention, IFEval, and a blind human calibration — plus a post-hoc 2×2 factorial and an exploratory cross-model selector.

The headline is a clean, controlled negative result. SFT lifts ALFA `embed` accuracy from **2.00%** (base) to **27.00%** (curated) and **26.42%** (control), but the curated recipe does **not** beat the matched control: the primary paired comparison is a tie (`80` vs `79` on `299` shared tasks, exact McNemar `p = 1.0`), and five seeds per arm give **+1.25 pp** with 95% CI `[−1.82, +4.32]`.

## The result in one table

| Metric | Curated SFT | Control SFT | Base 50B |
| --- | ---: | ---: | ---: |
| ALFA `embed`, proxy (primary) | **81/300 = 27.00%** | **79/299 = 26.42%** | 6/300 = 2.00% |
| ALFA TF-IDF | 56/300 = 18.67% | 51/300 = 17.00% | 1/300 = 0.33% |
| ALFA exact match | 19/300 = 6.33% | 16/300 = 5.33% | 0/300 = 0.00% |
| ALFA masked CE | 0.9407 | 0.9026 | 3.9688 |
| Frozen L2 CE | 3.7344 | 3.6199 | 2.7996 |
| NL2Bash template match | 68/606 = 11.22% | 86/606 = 14.19% | 1/606 = 0.17% |

The primary `embed` row excludes benchmark errors; control has one `icalfa` error (task 185) and no value is imputed. All other ALFA rows use the errors-as-wrong convention. The newer truncating-proxy re-score is the primary `embed` result; the earlier legacy-endpoint run (78 vs 78 on 292 shared tasks) is kept as a historical record. See the [full report](docs/sft/report.md) for confidence intervals and the complete metric definitions.

## Study at a glance

<p align="center">
  <img src="./assets/readme/study-map.svg" width="100%" alt="Study at a glance: base 50B MiniPLE with 146,496,016 parameters; token-matched curated and control SFT arms with 489,884 and 489,875 assistant tokens; evaluation with ALFA embed proxy as primary, TF-IDF, exact match, retention, five seeds, IFEval and human calibration; and follow-up post-hoc factorial and exploratory ensemble analyses.">
</p>

The treatment changes four filters at once — syntax validity, placeholder removal, length limits, and a per-utility cap — so it tests the **curation bundle**, not one isolated filter. Both arms start from `baselines/50b/final_l3_mix.pt`, share the frozen tokenizer, chat template, optimizer, schedule, one epoch, and seed 1337, and differ only in the selected rows: curated has 27,899 examples and 489,884 assistant tokens; the token-matched control has 24,777 examples and 489,875 assistant tokens. The main result is replicated with seeds 1338–1341.

## What the evidence says

- **Functional performance is a tie, not a curated win.** On the primary ALFA `embed` proxy, curated solves 81/300 and control 79/299; on the 299 shared tasks, exact McNemar is `p = 1.0`. Across five seeds, curated averages 25.20% vs 23.95% for control: difference **+1.25 pp**, 95% CI `[−1.82, +4.32]`, `p = 0.358`. TF-IDF is likewise indistinguishable (`+0.32 pp`, CI `[−2.86, +3.51]`), even though curated leads exact match and syntax validity on ALFA.
- **Likelihood and retention favor control.** Control has lower held-out assistant CE on `dev` (0.9599 vs 1.0268), ALFA (0.9026 vs 0.9407), and NL2Bash (0.9263 vs 1.0023); the five-seed dev-CE difference is `+0.0755` nats `[+0.0674, +0.0836]`. The ordering survives the audit-clean subset. Both arms nevertheless forget relative to base: frozen L2 CE rises from **2.7996** (base) to **3.6199** (control) and **3.7344** (curated), with HellaSwag, PIQA, and ARC-Easy also declining.
- **The curation bundle is a trade-off, not a single mechanism.** In the post-hoc 2×2 factorial on the proxy `embed` judge, control is 26.42%, cap-only 24.00%, quality-only 24.00%, and curated 27.00%; the primary interaction is `+5.35 pp` `[−2.34, +13.04]` on 299 common tasks (TF-IDF interaction `+9.69 pp` `[+3.11, +16.61]`). On NL2Bash, quality-only is strongest (template 89/606 vs curated 68/606), while cap-only is worse than control. Factorial arms are one seed and post hoc; this is mechanism evidence, not a globally best recipe.
- **IFEval and human calibration sharpen the limits.** On IFEval (541 prompts, 834 instructions), prompt-level strict accuracy is 13.0% curated, 13.3% control, and 13.5% base — all below the 25.0% echo floor; the SFT training prefix `Write a bash command for: ` is confounded with fine-tuning in this measurement. A blind two-annotator calibration on 100 stratified predictions finds moderate agreement with humans (Cohen's κ 0.54 for `embed`, 0.55 for TF-IDF); human-estimated accuracy is 19.1% curated vs 28.3% control, a post-hoc difference whose interval reaches zero.
- **Complementarity is exploratory only.** On the legacy endpoint, an oracle choosing the better arm per task reaches `108/292 = 36.99%` versus `78/292` for either arm alone, but label-free CE/length selectors do not recover that headroom. These scores were not re-scored through the proxy, and no deployable ensemble win is claimed.

## Key figures

<p align="center">
  <img src="docs/sft/figures/main_arms_curves.png" width="100%" alt="Development assistant cross-entropy and training loss curves for the curated and control SFT arms; control has lower dev CE throughout.">
</p>

<p align="center"><em>Development assistant CE and training loss for the two main arms. Curated is worse on held-out assistant likelihood at every checkpoint and every seed.</em></p>

<p align="center">
  <img src="assets/readme/five-seeds.svg" width="100%" alt="Five-seed ALFA embed proxy accuracy per seed and arm; curated mean 25.20 percent, control mean 23.95 percent, difference +1.25 percentage points with 95% confidence interval from -1.82 to +4.32 crossing zero.">
</p>

<p align="center"><em>Five-seed replication on ALFA <code>embed</code> (proxy): the confidence interval crosses zero.</em></p>

## Explore the evidence

- **[Full report](docs/sft/report.md)** — IEEE-style report with method, data, protocol, results, ablations, discussion, limitations, reproducibility, and references.
- **[Experiment ledger](docs/sft/experiment-ledger.md)** — runs, configs, commands, token accounting, hashes, GPU costs, failed/superseded pilots, and decisions.
- **[Evaluation records](docs/sft/eval/README.md)** — primary snapshot, five-seed/IFEval/calibration summaries, reproduction commands, and per-arm JSON records.
- **[Post-hoc factorial](docs/sft/factorial/README.md)** — 2×2 design, splits, audit, results, figures, and per-arm records.
- **[Exploratory ensemble](docs/sft/ensemble/README.md)** — oracle complementarity and label-free candidate selection (legacy-endpoint `embed` only).
- **[Data pipeline](docs/data/README.md)** — NL2Bash/InterCode-ALFA acquisition, decontamination, splits, token accounting, provenance, and masks.
- **Raw evidence archives** — [`eval_for_simone.tgz`](eval_for_simone.tgz) (Linux proxy evaluation runs) and [`seeds_ifeval.tgz`](seeds_ifeval.tgz) (seed replication and IFEval outputs), referenced by the report.

## Checkpoints and reproducibility

The base checkpoint is downloaded on demand:

```bash
python3 scripts/download_checkpoints.py --checkpoint 50b
```

The two final Track E SFT checkpoints are intended for GitHub Release assets, not Git:

- **Curated SFT** — `runs/sft_curated_full/best_dev.pt` (= `last.pt`) · `586,062,197` bytes<br>
  SHA256 `02f133e3a2136352a4fb71e4b20dbb85274bcc2136d49fc0b2606b9146a85328`
- **Control SFT** — `runs/sft_control_full/best_dev.pt` (= `last.pt`) · `586,062,133` bytes<br>
  SHA256 `9d8325afbc28f6693472db46196e013e1e4a80c74d0240754465990b4483498b`

Both are generation/eval-ready (`miniple_sft_checkpoint_v1`). Check the frozen references on CPU with:

```bash
python3 scripts/check_starter.py
python3 scripts/verify_artifacts.py --checkpoints none
```

Data rebuilding, environment setup, and full training/evaluation commands are documented in [report §XI-B](docs/sft/report.md#xi-reproducibility) and the [experiment ledger](docs/sft/experiment-ledger.md). Load checkpoints only with the repository code; do not load untrusted `.pt` files.

## Scope and honest limitations

- **Public development benchmarks, not a private held-out test.** ALFA and NL2Bash test labels are public; decontamination is lexical (exact and character n-gram), semantic duplicates may remain, and base pretraining contamination is unknown. Audit-clean sensitivity analyses are reported.
- **Uneven replication.** The main arms have five seeds per arm; the factorial and ensemble analyses are single-seed and post-hoc. The ensemble uses legacy-endpoint `embed` scores only.
- **Prompt-format differences.** Base uses a 5-shot plain-text prompt; SFT uses the chat template; IFEval uses the SFT training prefix, so prefix and fine-tuning are confounded.
- **Narrow task scope.** Single-turn English NL→Bash only; results do not establish general instruction following, multi-turn behaviour, or Italian ability.
- **Adaptation costs retention.** Both SFT arms forget relative to base on the four retention benchmarks and frozen L2 CE; the report treats this as a first-class result, not a footnote.

---

<p align="center"><sub>MiniPLE Challenge 2026 · Track E · Sapienza University of Rome — full protocol and audit trail in the <a href="docs/sft/report.md">report</a> and <a href="docs/sft/experiment-ledger.md">ledger</a>.</sub></p>
