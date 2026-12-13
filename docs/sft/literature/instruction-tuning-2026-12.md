# Instruction-tuning literature memo — what is worth borrowing

**Date:** 13 December 2026
**Scope:** recent supervised fine-tuning (SFT), instruction-following evaluation,
parameter-efficient tuning, and weight-space merging. The filter is deliberately
narrow: only work that can change a decision in the Track E project on a 146M
model with a single RTX 3090. Large-model results are hypotheses here, not
evidence.

## Executive summary

1. **The project's main gap is retention, not task fit.** The controlled study
   already shows that SFT learns NL→Bash while forgetting on L2/ARC. The most
   directly applicable recent result is that *shrinking the update toward the
   pretrained weights* reduces forgetting with little task loss, for both full
   fine-tuning and LoRA (Liang & Yang, 2026). This is exactly the mechanism a
   base-anchored soup tests.
2. **Weight-space merging is the cheapest high-value experiment.** Model Soups
   (Wortsman et al., 2022), WiSE-FT (Wortsman et al., 2022), and BaM
   (Alexandrov et al., 2024) all say that averaging fine-tuned weights can
   improve robustness/forgetting without retraining. The project already has a
   cross-recipe soup; adding the base as a third member is a natural, zero-token
   extension.
3. **LoRA is a legitimate Track E ablation, not an automatic win.** LoRA learns
   less and forgets less; at instruction-tuning scale, higher ranks can close
   most of the gap (Biderman et al., 2024). A LoRA arm is worth running only if
   the report needs a "full tuning vs adapters" comparison; it is unlikely to
   beat full FT on ALFA at this data scale.
4. **Data selection is the next data-side lever, but not overnight.** GRAPE
   (Zhang et al., 2025) selects the response that is most probable under the
   target model; it needs multiple candidate responses per instruction, which
   this project does not have. DEITA/LIMA-style quality+diversity selection is
   more applicable but needs a selection model and a new split.
5. **Evaluation should move one step beyond IFEval.** IFBench (Pyatkin et al.,
   2025) shows that models overfit the small set of IFEval constraints and fail
   on unseen output constraints. Adding a small IFBench-style constraint set
   would address the track's "preregistered prompt set with a rubric" item and
   make the instruction-following claim stronger.

## Papers that matter for this project

| Paper | Year / venue | One-line idea | Why it matters here | Action |
|---|---|---|---|---|
| *Model Soups* (Wortsman et al., arXiv:2203.05482) | ICML 2022 | Average weights of multiple fine-tuned models; improves accuracy without inference cost | The cross-recipe soup already follows this; the base-anchored soup extends it | Done / extend |
| *Robust fine-tuning of zero-shot models* (WiSE-FT, Wortsman et al., arXiv:2109.01903) | CVPR 2022 | Interpolate fine-tuned and pretrained weights to recover robustness | Direct template for base-anchored interpolation | Core experiment |
| *Mitigating Catastrophic Forgetting in Language Transfer via Model Merging* (BaM, Alexandrov et al., arXiv:2407.08699) | 2024 | Merge models trained on data slices; lower-magnitude, higher-quality updates reduce forgetting | Explains why a small base anchor can help; suggests branch-and-merge as a follow-up | Cite; follow-up |
| *Not Intruders, but Over-Amplified Directions* (Liang & Yang, arXiv:2612.03595) | Dec 2026 | Globally scaling the update toward pretrained weights reduces forgetting; first-order recovery with second-order task cost | The most direct recent mechanism for the base-anchored grid; predicts a Pareto curve | Core citation |
| *LoRA Learns Less and Forgets Less* (Biderman et al., arXiv:2405.09673) | 2024 | LoRA underperforms full FT in standard ranks but forgets less; high ranks close the IFT gap | The track explicitly lists full tuning vs adapters; this sets expectations | Optional LoRA arm |
| *The Best Instruction-Tuning Data are Those That Fit* (GRAPE, Zhang et al., arXiv:2502.04194) | NeurIPS 2025 | Pick the response most probable under the target model | Data-side idea; needs multiple responses per instruction | Future work |
| *What Makes Good Data for Alignment?* (DEITA, Liu et al., arXiv:2312.15685) | 2023/2024 | Quality + diversity + complexity scoring for SFT data selection | Alternative to the hand-built curation bundle | Future work |
| *LIMA: Less Is More for Alignment* (Zhou et al., arXiv:2305.11206) | NeurIPS 2023 | 1k high-quality examples can align a strong base | Supports the "quality over quantity" framing; not directly transferable to 146M | Cite |
| *Tulu 3* (Lambert et al., arXiv:2411.15124) | 2024 | Open post-training recipe and data mixture | Reference for data provenance and evaluation discipline | Cite |
| *TIES-Merging* (Yadav et al., arXiv:2306.01708) | NeurIPS 2023 | Trim small deltas, elect signs, merge only agreeing signs | Could improve a 3-way merge over plain averaging | Optional ablation |
| *DARE* (Yu et al., arXiv:2311.03099) | ICML 2024 | Drop and rescale delta parameters before merging | Cheap preprocessing for TIES/DARE soup; may help at 146M | Optional |
| *Generalizing Verifiable Instruction Following* (IFBench, Pyatkin et al., arXiv:2507.02833) | NeurIPS 2025 D&B | 58 unseen output constraints expose IFEval overfitting | Adds a stronger instruction-following test and a rubric-like protocol | Recommended |
| *Instruction Tuning for Large Language Models: A Survey* (Zhang et al., arXiv:2308.10792) | 2023 | Broad map of SFT data, objectives, evaluation | Related-work scaffold | Cite |
| *Unveiling the Secret Recipe: A Guide for Supervised Fine-Tuning Small LLMs* (Pareja et al., arXiv:2412.13337) | ICLR 2025 | Empirical SFT configurations for 3B–7B models; larger batch + lower LR | Closest scale reference; supports conservative LR/batch choices | Cite |

## What not to do (for this project, this week)

- **DPO/ORPO/KTO/RLVR.** The project has no preference pairs and no reward model;
  adding one would be a new track, not a Track E ablation.
- **A new tokenizer or architecture.** The frozen tokenizer and the 146M
  parameter band are part of the comparison; changing them invalidates the
  baseline.
- **Large synthetic instruction sets.** They change the data condition and are
  hard to audit overnight; the project's strength is controlled data provenance.
- **TIES/DARE before a plain base-anchored soup.** The plain interpolation is
  the mechanism test; TIES/DARE are refinements to try only if the plain grid
  shows a promising region.

## Recommended experiment (implemented on this branch)

**Question.** Does a small weight on the pretrained base recover retention while
keeping the cross-recipe soup's task accuracy?

**Method.** Three-way convex combination
`w_b · base + w_c · curated1ep + w_k · control2ep`, with `w_b + w_c + w_k = 1`.
Grid: `w_b ∈ {0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50}`, keeping the
cross-soup 20/80 curated/control ratio inside the SFT part; sensitivity ratios
0.10/0.30/0.40 at `w_b = 0.10/0.20`. Selection uses **dev assistant CE only**;
the frozen L2 CE is a retention diagnostic, not a task-selection metric.

**Pre-registered reading rule.** The base anchor is useful only if a point
improves L2 CE over the cross-soup (3.887) without a dev CE increase larger than
0.02 nats; a point that also matches the cross-soup on ALFA/NL2Bash is a strict
Pareto improvement. If every point with better L2 loses more than 2 pp ALFA
embed, the honest conclusion is a trade-off, not a win.

**Why it is academically nice.** It is a direct, small-scale test of the
retraction/forgetting mechanism in Liang & Yang (2026) and WiSE-FT, on a model
where full fine-tuning is cheap and the retention cost is measurable. It uses
no new data and no new training tokens.

## First result (13 December 2026)

The grid and the first task evaluations confirm the retraction prediction with a
measurable functional cost:

- `w_base = 0.05`: L2 **3.777** (vs 3.887 cross-soup), dev **0.90595**;
  ALFA embed 91/292 vs 94/294 (paired p = 0.82), TF-IDF 64/300 vs 69/300
  (p = 0.18), but NL2Bash template **88/606 vs 98/606** (p = 0.041). Retention:
  HellaSwag 36.01, PIQA 64.64, ARC-E 50.04, ARC-C 26.88.
- `w_base = 0.10`: L2 **3.678**, dev 0.91202; TF-IDF **59/300 vs 69/300**
  (p = 0.013), NL2Bash template **79/606 vs 98/606** (p = 0.0009), syntax
  **590 vs 600** (p = 0.031). Retention: HellaSwag 36.60, PIQA 64.53,
  ARC-E 50.42, ARC-C 27.30 — the best retention among SFT models, but a
  significant task cost.
- `w_base = 0.15`: L2 **3.588**, better than every 1-epoch parent, but not
  task-evaluated because the 10% point already loses significantly.

The knee is therefore **5%** for a task-preserving retention gain, not 10%.
`base005` meets the written pre-registered ALFA-embed rule (L2 improvement, dev
≤0.02, ALFA embed within noise/2 pp), but the broader task evaluation exposes a
significant NL2Bash template cost. The result is a retention/task Pareto
trade-off, not a free lunch; it is exactly the kind of small-scale mechanism
test that the 2026 retraction paper predicts. The cross-recipe soup remains the
task-specialist; the 5% anchor is the retention-oriented alternative.

## Follow-ups, in order of value

1. **Proxy re-score of the selected base-anchored soup** (the same truncating
   512-token proxy as the report's primary ALFA number).
2. **Second seed pair** for the cross-recipe soup (e.g. curated s1338 × control
   2ep s1339) to test whether the combination replicates.
3. **LoRA arm** on the same curated split and schedule; compare task/retention
   curves. This directly answers the track's "full tuning vs adapters" option.
4. **IFBench-style constraint set** (20–30 prompts, frozen rubric) to strengthen
   the instruction-following evaluation and satisfy the "preregistered prompt
   set" item.
5. **GRAPE-style response selection** only if multiple responses per instruction
   become available; otherwise it is not identifiable in this dataset.

## References

- Alexandrov, A., Raychev, V., Müller, M. N., Zhang, C., Vechev, M., &
  Toutanova, K. (2024). *Mitigating Catastrophic Forgetting in Language Transfer
  via Model Merging.* arXiv:2407.08699.
- Biderman, D., Portes, J., Gonzalez Ortiz, J., Paul, M., Greengard, P., et al.
  (2024). *LoRA Learns Less and Forgets Less.* arXiv:2405.09673.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L.,
  & Chen, W. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.*
  ICLR 2022. arXiv:2106.09685.
- Lambert, N., Morrison, J., Pyatkin, V., et al. (2024). *Tulu 3: Pushing
  Frontiers in Open Language Model Post-Training.* arXiv:2411.15124.
- Liang, R., & Yang, R. (2026). *Not Intruders, but Over-Amplified Directions:
  Rethinking Forgetting in LoRA and Full Fine-Tuning.* arXiv:2612.03595.
- Liu, W., Zeng, W., He, K., Jiang, Y., & He, J. (2023). *What Makes Good Data
  for Alignment? A Comprehensive Study of Automatic Data Selection in
  Instruction Tuning.* arXiv:2312.15685.
- Pyatkin, V., Malik, S., Graf, V., Ivison, H., Huang, S., Dasigi, P., Lambert,
  N., & Hajishirzi, H. (2025). *Generalizing Verifiable Instruction Following.*
  NeurIPS 2025 Datasets & Benchmarks. arXiv:2507.02833.
- Pareja, A., Nayak, N. S., Wang, H., Killamsetty, K., Sudalairaj, S., Zhao, W.,
  Han, S., Bhandwaldar, A., Xu, G., Xu, K., Han, L., Inglis, L., & Srivastava,
  A. (2025). *Unveiling the Secret Recipe: A Guide for Supervised Fine-Tuning
  Small LLMs.* ICLR 2025. arXiv:2412.13337.
- Wortsman, M., Ilharco, G., Gadre, S. Y., Roelofs, R., Gontijo-Lopes, R.,
  Morcos, A. S., Namkoong, H., Farhadi, A., Carmon, Y., Kornblith, S., &
  Schmidt, L. (2022). *Model Soups: Averaging Weights of Multiple Fine-tuned
  Models Improves Accuracy without Increasing Inference Time.* ICML 2022.
  arXiv:2203.05482.
- Wortsman, M., Ilharco, G., Kim, J. W., Li, M., Kornblith, S., Roelofs, R.,
  Gontijo-Lopes, R., Hajishirzi, H., Farhadi, A., Namkoong, H., & Schmidt, L.
  (2022). *Robust Fine-tuning of Zero-shot Models.* CVPR 2022. arXiv:2109.01903.
- Yadav, P., Tam, D., Choshen, L., Raffel, C., & Bansal, M. (2023).
  *TIES-Merging: Resolving Interference When Merging Models.* NeurIPS 2023.
  arXiv:2306.01708.
- Yu, L., Yu, B., Yu, H., Huang, F., & Li, Y. (2024). *Language Models are
  Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch.*
  ICML 2024. arXiv:2311.03099.
- Zhang, D., Dai, Q., & Peng, H. (2025). *The Best Instruction-Tuning Data are
  Those That Fit.* NeurIPS 2025. arXiv:2502.04194.
- Zhou, C., Liu, P., Xu, P., Iyer, S., Sun, J., Mao, Y., Ma, X., Efrat, A.,
  Yu, P., Yu, L., Zhang, S., Ghosh, G., Lewis, M., Zettlemoyer, L., & Levy, O.
  (2023). *LIMA: Less Is More for Alignment.* NeurIPS 2023. arXiv:2305.11206.
