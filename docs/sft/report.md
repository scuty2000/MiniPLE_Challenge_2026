# Data Quality versus Quantity in Assistant-Only Fine-Tuning of a 146M-Parameter MiniPLE Model for Natural-Language-to-Bash Translation

**Track E project report — MiniPLE challenge**  
**Date:** 27 November 2026; updated 8 December 2026 (human calibration, seed replication, IFEval)  
**Code state:** main curated/control evaluation at `ca2e31c9f54a71a400346aff2e9726f3cf269e17`; post-hoc factorial/ensemble training and evaluation at `3154295` (same training code, dirty working tree); seed-replication training at `0691f718` (seed 1338 curated at `0e806e21`; same training code); IFEval scoring and the seed analysis at `a0e2beb` and later. This report and the ledger are documentation additions on top of those revisions (no existing training or evaluation artefact was modified)

## Abstract

This report studies the Track E question: can supervised fine-tuning (SFT) make the supplied 146,496,016-parameter MiniPLE model follow natural-language-to-Bash instructions, and does a curated data recipe beat a random sample of the same clean pool at a fixed assistant-token budget? Starting from the weights of the supplied 50B-token checkpoint (`baselines/50b/final_l3_mix.pt`, SHA256 `957249a4…a7898`), we trained two full fine-tuning arms with the same tokenizer, chat template, optimizer, schedule, seed (1337), and hardware: a curated arm (27,899 examples, 489,884 assistant tokens) and a token-matched control (24,777 examples, 489,875 assistant tokens). Both arms completed one epoch: 872 unique updates (892 executed, including a documented 20-update restart replay) for curated and 775 updates for control. The control arm achieved lower held-out assistant cross-entropy on `dev` (0.9599 vs 1.0268 nats/token), on the ALFA test (0.9026 vs 0.9407), and on the NL2Bash test (0.9263 vs 1.0023). The curated arm was better on exact match, template match, and syntax validity on the ALFA test, and on the TF-IDF functional judge (56/300 = 18.67% vs 51/300 = 17.00%), but the functional difference is not statistically significant (exact McNemar p = 0.64 on the 299 shared tasks). The primary `embed` comparison, re-scored through a truncating embedding proxy that removes the judge's 512-token errors, is a tie: curated 81/300 = 27.00% versus control 79/299 = 26.42% (exact McNemar p = 1.0 on 299 shared tasks). The base model reaches only 6/300 = 2.00% on the same judge, 1/300 = 0.33% with TF-IDF, and 0/300 exact match, so SFT improves NL→Bash behaviour dramatically even though the two SFT recipes are indistinguishable functionally. A blind two-annotator calibration on 100 stratified predictions finds that both judges agree only moderately with humans (Cohen's κ 0.54 for `embed`, 0.55 for TF-IDF). It also gives no support for a curated advantage: the human-estimated accuracy is 19.1% for curated and 28.3% for control. That difference is post hoc and its interval reaches zero. A pre-registered replication with five seeds per arm confirms the tie: on `embed`, curated − control is +1.25 pp, 95% CI [−1.82, +4.32]. Control keeps a reliably lower dev, ALFA and L2 cross-entropy. On IFEval (541 prompts) neither arm beats the base model. Prompt-level strict accuracy is 13.0% (curated), 13.3% (control) and 13.5% (base), all below the 25.0% scored by an echo of the prompt. The SFT models, prompted with their training prefix "Write a bash command for:", answer almost every prompt with a one-line, command-like answer; the prefix and the fine-tuning are confounded in this measurement. The control arm is better on NL2Bash template match (86/606 vs 68/606, unadjusted p = 0.0153; not significant after correction for eight paired tests). Retention fell in both arms relative to the base model, most strongly on the frozen L2 loss and ARC-Easy. The evidence supports a negative/inconclusive result for the pre-specified curation-bundle contrast: no functional win, no benchmark superiority, and a clear retention cost. A post-hoc 2x2 factorial (quality filters × utility cap) then shows that the bundle is not a single mechanism. Cap-only raises dev/ALFA CE and reduces single-component ALFA function; quality-only matches control dev CE but is functionally weaker on ALFA; the combination recovers ALFA function. The primary embed interaction is +5.35 pp [−2.34, +13.04] (proxy re-score; +6.92 pp [−1.04, +14.88] with the legacy endpoint), while the TF-IDF interaction is +9.69 pp [+3.11, +16.61] and the ALFA CE interaction is +0.0250 nats [+0.0046, +0.0459]. NL2Bash favors quality-only (template 89/606) over curated (68/606). This is mechanism evidence and a trade-off, not a net primary-judge win or a claim that curation is generally harmful.

**Index Terms**—instruction tuning, natural language to Bash, NL2Bash, InterCode-ALFA, data curation, decontamination, small language models, reproducibility.

## I. Introduction

### A. The Track E question

Track E asks whether supervised fine-tuning can make the supplied pretrained MiniPLE model follow instructions reliably, starting from the **model weights** of `baselines/50b/final_l3_mix.pt` rather than from random initialization [1]. The inherited pretraining budget is 49,999,872,000 tokens; the SFT stage is a separate, much smaller adaptation stage and must be accounted for separately. The assignment's frozen tokenizer and frozen 128 × 2048 validation set remain fixed, and the final test splits are not used for model selection.

The specific question in this project is a data-quality question inside Track E:

> At a fixed number of unmasked assistant tokens, does a curated NL2Bash/InterCode-ALFA training set produce a better NL→Bash assistant than a random sample of the same clean pool?

The treatment changes four filters at once: syntax validity, placeholder removal, prompt/command length limits, and a per-utility cap. It is therefore a test of the **bundle**, not of any single filter. The primary check is held-out assistant-token cross-entropy on `dev` and functional/exact accuracy on the public InterCode-ALFA test; the secondary check is the official NL2Bash test and the four retention benchmarks.

### B. Why NL2Bash and InterCode-ALFA

NL2Bash is a long-standing benchmark for translating English requests into Bash commands [2]. Its original evaluation is string/template based, which is a weak proxy for functional correctness: many different commands can solve the same task, and small quoting or flag changes can change behaviour. InterCode [3] recast Bash interaction as an execution environment, and the NL2SH-ALFA dataset [4] provides a manually verified 600-pair test set (300 tasks, two reference commands each) plus a large training split; the pinned CSV used here has 40,639 training rows (the paper reports 40,939 pairs, so we quote the file count used in the experiment). The `icalfa` 0.3.6 benchmark used here scores a predicted command by executing it in a Docker filesystem and comparing the resulting state and output with the gold command. That makes functional accuracy a more meaningful target than exact string match, at the cost of a heavier and noisier evaluation.

The public ALFA test is the primary test because it is executable and because it is the task data scored by `icalfa` 0.3.6. The official NL2Bash test is a secondary external check. Both are **public development benchmarks** with public test labels; neither is an instructor-held-out private test, and the report labels them accordingly. The two tests are **not independent**: 8 NL2Bash-test rows touch the ALFA test (2 ALFA prompts, 4 ALFA commands, and 1 exact pair) as documented in `docs/data/nl2bash/report.md`. Their scores must be reported separately, not pooled as independent samples.

### C. Contributions

1. A frozen, hashed NL2Bash/ALFA data pipeline with exact and near-duplicate decontamination against both tests and against the retired evaluation validation/exclusion split.
2. A Track E SFT trainer that loads only pretrained weights, builds a fresh `MuonAdamW` optimizer, applies an assistant-only shifted loss, and makes gradient accumulation exactly token-weighted.
3. A controlled curated-vs-control comparison at a matched assistant-token budget, with one epoch and no repeated examples except a documented restart replay.
4. A complete evaluation of all three checkpoints (base, curated, control) on ALFA (TF-IDF and `embed` functional judges, exact/template/syntax, masked CE), NL2Bash, and retention, with explicit benchmark-error accounting and paired shared-task tests.
5. A post-hoc 2x2 factorial (quality filters × utility cap) that separates the two components of the curation bundle, with four token-matched arms, common-task paired contrasts, interaction estimates, and a utility-mix mechanism analysis.
6. An exploratory label-free candidate-selection analysis showing that the two main arms are complementary but that simple confidence/length selectors do not recover the oracle headroom.
7. A blind two-annotator human calibration of both functional judges on 100 stratified predictions.
8. A pre-registered five-seed replication of the curated-vs-control comparison and a pre-registered IFEval evaluation of the base and all ten SFT checkpoints, with deterministic IFEval scoring.

### D. Evidence status

This is a **completed training comparison with a complete evaluation**. All three checkpoints (base, curated, control) were evaluated on ALFA, NL2Bash, and retention. The two main arms were later replicated with four more seeds each, using a plan registered in advance (Section VII-H). All eleven checkpoints were also run on IFEval (Section VII-I), and a blind human calibration checks both judges (Section VII-F). The `icalfa` `embed` judge was first run through Ollama's legacy endpoint, which rejects outputs longer than the embedding model's 512-token context: 3, 3 and 7 benchmark errors for curated, base and control, and 8 and 5 for the factorial arms. All five models were then re-scored on the same Linux host through the evaluation branch's truncating proxy (Section VII-G). That re-score leaves a single benchmark error, control task 185, an `icalfa` bug. **The proxy re-score is the primary `embed` result in this report**, and the legacy numbers are kept as a recorded earlier run. TF-IDF attempted all 300 tasks for every model; control has one task-185 benchmark error. Errored tasks are disclosed and never imputed. Every measurement of the reported experiment is present, including the post-hoc 2x2 factorial and the exploratory ensemble/candidate-selection analysis; optional future ablations are listed separately in Section VIII.

## II. Related Work

### A. NL2Bash and execution-based Bash evaluation

NL2Bash [2] introduced a corpus of expert-written English/Bash pairs and semantic-parsing baselines. Its official splits are pair-disjoint but not fully prompt/command-disjoint; the data pipeline used here found 11 raw exact prompt overlaps between train and test, 9 between train and dev, and 13 raw exact command overlaps between dev and test. Those overlaps are removed before training. InterCode [3] provides Docker-backed execution environments for Bash, SQL, and Python; NL2SH-ALFA [4] builds a larger, manually verified NL2SH test set and a functional-equivalence heuristic that combines execution with LLM judgement. The `icalfa` 0.3.6 release implements that benchmark for Bash. We use its unmodified `submit_command` scoring function and only wrap it for error accounting, retries, and resumability.

### B. Instruction tuning and full fine-tuning

Instruction tuning trains a pretrained language model on instruction/response pairs, usually with a response-only loss [5], [6]. The original InstructGPT work [5] and FLAN [6] established that a relatively small instruction corpus can change model behaviour substantially, but also that data mixture, formatting, and evaluation protocol dominate conclusions. Adapter methods reduce trainable parameters, but Track E permits full fine-tuning and the assignment's parameter band applies to the complete model. We therefore fine-tune all 146,496,016 parameters, which makes retention/forgetting a first-class outcome rather than an afterthought.

### C. Decontamination and data quality

Exact and near-duplicate leakage inflates benchmark scores and makes small differences uninterpretable. The data pipeline uses normalized exact matching plus lexical near-duplicate matching (word-token Jaccard for prompts and commands, with character n-grams as a secondary check), following the evaluation branch's matcher rather than redefining it. The thresholds (prompt 0.80, command 0.90) are a declared design choice, and they define what "near duplicate" means for the training pool. Near-duplicate removal is applied between the training pool and the held-out data (`dev`, both tests, and the retired evaluation validation/exclusion split). Within the training pool, only exact normalized duplicate pairs are removed; no near-duplicate or semantic deduplication is applied among training rows. Lexical matching cannot detect semantic paraphrases, and it can miss transformed copies; this is a limitation, not a guarantee. We also report a stricter independent audit using character 3-gram Jaccard ≥ 0.7 on both fields, and we show results with audit-flagged test tasks removed. The related literature on deduplication [7] motivates the conservative removal, but the present experiment does not isolate deduplication from the other curation filters.

## III. Data

### A. Sources and provenance

The raw third-party data are not committed. Every source is pinned by URL/revision and SHA256; the pipeline records the actual byte size and hash in its manifest. The sources used are summarised in Table I.

**Table I. Data sources and provenance.**

| Source | Revision / URL | Bytes | SHA256 | License / role |
|---|---|---:|---|---|
| NL2Bash official splits (`nl2bash.zip`) | `https://www.dropbox.com/s/wy7uahzbir7lrq1/nl2bash.zip?dl=1` | 278,469 | `1f84e2b29d51811555d2a65dd42651e60588789db3854db5d4992f83dd409a40` | data MIT; code GPL-3.0; primary NL2Bash train/dev/test |
| NL2Bash raw `all.nl` | `TellinaTool/nl2bash@d6b9f5bdff45621d190134e31ab63b7bf7002190` | 1,032,340 | `1db0c529c350b463919624550b8f5882a97c42ad5051c7d49fbc496bc4e8b770` | data MIT; code GPL-3.0; provenance only |
| NL2Bash raw `all.cm` | same revision | 575,091 | `3a72eaced7fa14a0938354cefc42b2dcafb2d47297102f1279086e18c3abe57e` | data MIT; code GPL-3.0; provenance only |
| NL2SH-ALFA `train.csv` | `westenfelder/NL2SH-ALFA@aa717c642bea32c8eca775d9a29108f405c90716` | 4,913,406 | `f45ada6ba1f0f78c26a5859e827b27c12f17dd1fb131c783dd43ebc580a3afc0` | MIT; training rows |
| NL2SH-ALFA `test.csv` | same revision | 49,434 | `69bb88d7d4b5f6c19dcbfe3cc56f7ce00f314d6759882e97ee4b637d1357df40` | MIT; frozen ALFA test |
| Frozen tokenizer | `baselines/validation/tokenizer.json` | — | `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272` | assignment asset |

The ALFA revision `aa717c64` is deliberately older than the latest dataset revision. Its test split is byte-for-byte the 300-task data scored by `icalfa` 0.3.6: `nl = query`, `bash = gold`, `bash2 = gold2`, and difficulty match on all 300 rows. The later revisions `a99cb578` and `6cbd6af5` revise five test rows; on those revisions the alignment check fails (297/300 rows), while `train.csv` is byte-identical. The generated `test_alfa` content hash is checked against the evaluation's expected 300-row hash `fba60f519455c8c5bd7a54294618360f531ba5c0e537f0e0a19207d7fe0f8510`. The source loaders trim leading/trailing whitespace; this changes 16 ALFA-train NL fields and 13 ALFA-train command fields, but no NL2Bash rows and no ALFA-test or NL2Bash-test rows at the pinned revision.

### B. Tokenizer and chat template

The frozen tokenizer has a 32,768-token vocabulary and the special tokens in Table II. `data_pipeline.chat.ChatTemplate` enforces these ids at load time and checks a byte-level round trip.

**Table II. Chat-template contract.**

| Element | Token / text | Id | Loss mask |
|---|---|---:|---:|
| BOS | `<|bos|>` | 32759 | 0 |
| User start | `<|user_start|>` | 32760 | 0 |
| Instruction | `Write a bash command for: ` | — | 0 |
| NL prompt | dataset `nl` | — | 0 |
| User end | `<|user_end|>` | 32761 | 0 |
| Assistant start | `<|assistant_start|>` | 32762 | 0 |
| Command | dataset `bash` | — | 1 |
| Assistant end | `<|assistant_end|>` | 32763 | 1 |

The canonical rendering is:

```text
<|bos|><|user_start|>Write a bash command for: {NL}<|user_end|>
<|assistant_start|>{BASH}<|assistant_end|>
```

The trainer shifts once: `x = input_ids[:-1]`, `y = labels[1:]`, `mask = loss_mask[1:]`. Prompt and padding labels are `-1`; command tokens and `<|assistant_end|>` are supervised. Right padding uses `<|bos|>` for input positions and `-1` for labels, so padded positions never enter the loss. The first assistant token is predicted from `<|assistant_start|>`, and `<|assistant_end|>` is itself a supervised target. Three hand-checkable samples in `docs/data/nl2bash/mask_checks.json` confirm prefix zeros, assistant ones, and the shifted first/last targets. The template is single-turn and has no system role; a system message would have to be merged into the first user message by the loader.

### C. Splits and exact counts

The pipeline starts from 8,090 NL2Bash train, 609 dev, 606 test rows and 40,639 ALFA train, 300 ALFA test rows. It removes evaluation ids/content first, then exact and near duplicates, then source-level duplicates. The materialised splits are shown in Table III.

**Table III. Frozen splits used by training and evaluation.** Token counts are non-padding input tokens and unmasked assistant targets. The hash is the file SHA256 published in `docs/data/nl2bash/provenance.md`; all values were re-checked against the files used here.

| Split | Rows | Input tokens | Assistant tokens | SHA256 |
|---|---:|---:|---:|---|
| `dev` | 526 | 27,219 | 10,654 | `254d76d4d2676c4ef3ed94470d70fe5cb891edfe6a7a515dffcbb6342f9bd728` |
| `test_alfa` | 300 | 15,023 | 6,299 | `164f3fd20d35bb633585024f68c9eb73f4ba055ec59401e4590d5797bbf450f4` |
| `test_nl2bash` | 606 | 31,281 | 12,373 | `9b3d8f5f483911b27e483b9519b96dbed5b030270409a53ecc6d4ddaf40351fd` |
| `train_clean` | 35,661 | 1,726,707 | 705,256 | `d029a20eb304ae15ab16f6112e9f471b8305c01c7f9c3e52d29f3bb525d01268` |
| `train_curated` | 27,899 | 1,214,629 | 489,884 | `bfe0b11e97e08ce32b28c122ae9541a0d2a1851f4619b3eadaf8e8caa1a47111` |
| `train_control_matched` | 24,777 | 1,198,646 | 489,875 | `08cea97c2cf911bae102765fef53965541732a65c291b4dcf774243a83511104` |
| `train_nl2bash_only` | 6,582 | 334,298 | 129,670 | `e76b424689e88c1536bebb8a44687318d5972263704ff95e757219e93e97e07c` |
| `train_alfa_only` | 29,079 | 1,392,409 | 575,586 | `cb5192071b68b92da566583ab229f05ed192ddfbaac2c55dd18fa855aa930a11` |
| `train_clean_lenient` | 35,749 | 1,731,308 | 707,250 | `5fc4b3990bfa0983b03de2b04d76f121e5c9eb57696ce75d5e7efb5ebae42c26` |

The `input tokens` column follows the data pipeline's definition (BOS, delimiters, prompt and assistant text). The trainer's manifest uses the post-shift non-padding count, which is one token smaller per example: 1,186,730 for curated and 1,173,869 for control. These are the authoritative SFT exposure counters and are the values stored in the checkpoints. The difference is the BOS position, not a data loss.

### D. Decontamination, deduplication, and exclusions

The strict pool is built as follows:

1. Remove the frozen eval split's 1,000 validation and 1,849 exclusion ALFA ids, plus every training row whose normalized NL or command is an exact or character-3gram near duplicate (Jaccard ≥ 0.7 / 0.7) of those rows.
2. Remove exact normalized prompt matches against both frozen tests and `dev`.
3. Remove exact normalized command matches (either ALFA reference command).
4. Remove near-duplicate prompts and commands at the documented thresholds (prompt Jaccard 0.80, command Jaccard 0.90, length-ratio guard 0.70).
5. Remove source-level duplicates, preferring NL2Bash provenance when the same pair appears in both sources.

**Table IV. Decontamination and curation counts.**

| Pool / stage | Rows | Removed | Kept | Main reasons |
|---|---:|---:|---:|---|
| Raw train pool | 48,729 | — | — | NL2Bash train + ALFA train |
| Eval val/exclude barrier | 48,729 | 6,894 | 41,835 | `eval_id_val=1000`, `eval_id_exclude=1849`, `eval_exact_nl=892`, `eval_exact_cmd=152`, `eval_near_nl=1944`, `eval_near_cmd=1057` |
| Strict decontamination | 41,835 | 1,449 | 40,386 | `exact_prompt=881`, `near_prompt=433`, `exact_command=31`, `near_command=104` |
| Exact-pair deduplication | 40,386 | 4,725 | 35,661 | same normalized pair in both sources |
| Curated selection | 35,661 | 7,762 | 27,899 | see Table V |
| Matched control | 35,661 | 10,884 | 24,777 | random sample to 489,875 assistant tokens, seed 1337 |

The `dev` split retains 526 of 609 official NL2Bash dev rows after 47 eval-barrier removals and 36 strict removals. Every generated split reports zero eval val/exclude hits in `analysis.json`; the zero-leakage audit passes for `dev`, `train_clean`, `train_clean_lenient`, `train_curated`, `train_control_matched`, `train_nl2bash_only`, and `train_alfa_only`. The two frozen tests are kept byte-for-byte, but the test independence caveat above remains.

**Table V. Curated-arm rejection counts.**

| Reason | Rows |
|---|---:|
| `syntax_invalid` (bashlex parse failure) | 128 |
| `placeholder` (`{{...}}` or unknown template marker) | 5 |
| `command_too_long` (> 121 characters, clean p99) | 349 |
| `prompt_too_long` (> 211 characters, clean p99) | 314 |
| `utility_cap` (all `find`, capped at 2,000) | 6,966 |
| Eligible before utility cap | 34,865 |
| Selected | 27,899 |

The utility cap removes 6,966 eligible rows, all `find`; 8,966 eligible `find` rows are capped to 2,000. This is the largest single filter and a plausible confound: the control keeps the clean pool's original utility mix. The curated arm is also shorter on average (mean assistant length 17.56 tokens vs 19.77 for control), so at the same assistant-token budget it contains 3,122 more examples. Example count is therefore a property of the recipe, not a hidden match.

### E. Curation versus matched control

The treatment arm is `train_curated`: syntax-valid commands, no placeholders, no newline-containing commands, command and prompt length within the clean-pool p99, a per-utility cap, and upstream deduplication. The control is `train_control_matched`: a random sample of `train_clean` without the curation filters, sampled to the same number of unmasked assistant tokens with seed 1337. The materialised budgets differ by 9 assistant tokens (489,884 vs 489,875), which is the sampler's residual, not a deliberate imbalance.

Both arms use the same tokenizer, chat template, instruction prefix, maximum sequence length, optimizer, learning rates, schedule, batch geometry, and seed. They differ only in the selected rows. Because the row sets differ, the same seed does not pair examples across arms: the shuffle permutations are independently applied to each arm.

### F. Test independence and residual near-duplicates

The two frozen tests are not independent. Eight NL2Bash-test rows touch the ALFA test (2 ALFA prompts, 4 ALFA commands, 1 exact pair). Some ALFA test tasks also have near neighbours in the training pools: a character-3gram audit (Jaccard ≥ 0.7 on NL or command, exact normalized matches removed) of the final splits finds the counts in Table VI. This audit is stricter than the pipeline's word-token matcher and is the one we use for the sensitivity columns below.

**Table VI. Independent near-duplicate audit of the final arms.** `Rows` counts training rows flagged; `items` counts held-out prompts/tasks touched. Exact normalized matches are zero in every cell; all counts are near matches only.

| Arm | ALFA test rows / tasks | NL2Bash test rows / tasks | `dev` rows / items |
|---|---:|---:|---:|
| `train_curated` | 5 / 5 | 117 / 103 | 92 / 73 |
| `train_control_matched` | 13 / 11 | 188 / 142 | 166 / 100 |

The final audit is persisted at `docs/sft/eval/audit-clean.json` (SHA256 `9b9b024b34ca4a12491ea4a22157abba3f993c10b4e22eab160635495cad366f`), including the final split hashes and the internal audit-file hashes. Removing the union of near-duplicated items leaves 288 ALFA tasks / 6,027 supervised tokens, with masked CE base 3.964926, curated 0.946319, and control 0.910700; on `dev` it leaves 418 items / 8,751 tokens, with base 4.059043, curated 1.090941, and control 1.025530. `eval_nl2bash/results/data_audit/` originally held a pre-alignment audit (30,271 curated rows, 573-row dev). On 2026-11-27 it was refreshed with the final audit; its two files are byte-identical to those hashed in `docs/sft/eval/audit-clean.json`. Residual near duplicates are a real threat to the interpretation of small differences, especially on `dev`; Section IX uses audit-filtered sensitivity columns rather than pretending the splits are clean.

These residual neighbours were found after training, with a stricter matcher than the one that defined the pool. We report them and measure their effect instead of removing them, because removing them would change the frozen training splits. On the primary functional judge they do not change the conclusion: with the 12 audit-flagged ALFA tasks removed, `embed` (proxy) gives curated 76/288 = 26.39%, control 74/287 = 25.78% and base 6/288 = 2.08% (Table XI), against 27.00%, 26.42% and 2.00% on the full test.

## IV. Protocol

### A. Frozen references and inherited budget

The base checkpoint is `baselines/50b/final_l3_mix.pt`, SHA256 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`, size 1,407,273,863 bytes. Its recorded completed step is 305,174 (0-based) with 305,175 scheduled updates and a declared pretraining budget of **49,999,872,000 tokens**. The SFT stage inherits those weights and that budget as lineage; it does not inherit the pretraining optimizer, schedule, loader, or RNG state. The inherited budget is reported separately from the SFT counters and is never added to them to claim a larger SFT sample efficiency.

The frozen validation artifact is `baselines/validation/val_l2.bin`, SHA256 `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`; the tokenizer is `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`. The frozen loss protocol is the mean full-vocabulary next-token cross-entropy over the first 128 × 2048 = 262,144 targets, starting at position zero with the same row boundaries. Perplexity is `exp(CE)`. The SFT dev metric is a different, assistant-only CE on the 526-row `dev` split; the two quantities are not interchangeable.

### B. SFT token accounting

The protocol requires reporting context/prompt exposures separately from unmasked assistant targets. Table VII gives both.

**Table VII. SFT exposure accounting.**

| Quantity | Curated | Control |
|---|---:|---:|
| One-epoch manifest: training examples | 27,899 | 24,777 |
| One-epoch manifest: encoded sequence tokens (includes one BOS per example) | 1,214,629 | 1,198,646 |
| One-epoch manifest: non-padding input tokens after shift | 1,186,730 | 1,173,869 |
| One-epoch manifest: unmasked assistant loss targets | 489,884 | 489,875 |
| One-epoch manifest: optimizer updates | 872 | 775 |
| Restart replay: extra updates / examples | 20 / 640 | 0 / 0 |
| Restart replay: extra input / assistant targets | 27,165 / 11,069 | 0 / 0 |
| **Actual executed: optimizer updates** | **892** | **775** |
| **Actual executed: example exposures** | **28,539** | **24,777** |
| **Actual executed: non-padding input-token exposures** | **1,213,895** | **1,173,869** |
| **Actual executed: unmasked assistant-target exposures** | **500,953** | **489,875** |
| Mean non-padding input tokens per canonical update | 1,361 | 1,515 |
| `repeated_examples` counter (next-epoch repeats only) | 0 | 0 |
| Epochs completed | 1 | 1 |

The **one-epoch manifest** contributes 1,186,730 input-token exposures (0.00237% of the inherited 49,999,872,000-token pretraining budget) and 489,884 assistant targets (0.00098% of that budget) for curated. Because the saved state lagged the log, the curated run actually executed 892 updates: the 20 replayed updates add **27,165 input tokens (+2.29%)** and **11,069 assistant targets (+2.26%)**, for **1,213,895 input tokens and 500,953 assistant targets actually executed**. The `repeated_examples` counter is 0 because it tracks next-epoch repeats, not restart replay; it must not be read as "zero repeated exposure". Control has no replay: 775 updates, 1,173,869 input tokens, 489,875 assistant targets. These totals match the result record fields `nonpadding_token_exposures = 1,213,895`, `replayed_tokens = 38,234`, and `sft_unmasked_response_tokens = 500,953` in `docs/sft/eval/result_curated.json`. The percentages are descriptive only; they are not a sample-efficiency comparison.

### C. Base versus SFT and no test peeking

The base model is evaluated under a documented 5-shot plain-text prompt; the SFT model is evaluated under the exact chat-template prefix used in training. Both are greedy-decoded with the same `max_new_tokens=128` and stop rules, and both are scored by the same unmodified `icalfa` function. The base evaluation is complete (`runs/eval_nl2bash/base`, rc=0, 1,271 s). The base retention and frozen L2 values are now standalone reruns under the same evaluator, not only the supplied pretraining references; Table XIV reports both the rerun and the small differences from the supplied records.

`test_alfa` and `test_nl2bash` were not read by the trainer. `train_sft.py` rejects the exact split names `test`, `test_alfa`, and `test_nl2bash`; model selection used `dev` only. The best checkpoint in both arms is the final update because `dev` improved monotonically; there was no early stopping and no test-based checkpoint selection.

## V. Method

### A. Weights-only initialization and full fine-tuning

`train_sft.py` loads the base checkpoint with `torch.load(..., map_location="cpu", weights_only=False)`, validates its lineage, strips a uniform `_orig_mod.` prefix if present, and calls `model.load_state_dict(..., strict=True)`. The pretraining optimizer, GradScaler, loader position, and RNG states are never restored. A fresh `MuonAdamW` optimizer and a new linear warmup/decay schedule are built.

All 146,496,016 parameters are trainable; there are no adapters, no added heads, and no frozen experts. The architecture is the supplied MiniPLE configuration: 18 layers, `d_model=640`, `d_ff=3072`, 8 query heads, 2 KV heads, head dimension 64, vocabulary 32,768, context 2,048, PLE dimension 64, local window 256, and attention pattern `GGLLLGLLLGLLLGLLLG`. The parameter count matches the assignment's reference size exactly, so no parameter-band adjustment is needed.

### B. Assistant-only objective and mask

For a sequence with input ids `x` and shifted labels `y`, the loss is

\[
\mathcal{L} = \frac{1}{N}\sum_{t:\,y_t\neq -1}
-\log p_\theta(y_t \mid x_{<t}),
\qquad
N = \sum_t \mathbf{1}[y_t\neq -1].
\]

Only assistant command tokens and `<|assistant_end|>` contribute. The prompt, BOS, role delimiters, and padding are ignored. `masked_lm_loss` selects the supervised hidden rows before the linear cross-entropy, so `-1` never reaches the target tensor. The training path checks that the serialized `loss_mask` equals `(labels != -1)` on every microbatch and raises if it does not.

### C. Exact token-weighted gradient accumulation

For an optimizer update with `G` microbatches, let `n_i` be the number of supervised tokens in microbatch `i` and `N = Σ n_i`. The trainer computes each microbatch loss `ℓ_i` as a mean over its supervised tokens, then backpropagates

\[
\tilde{\ell}_i = \ell_i \cdot \frac{n_i}{N}.
\]

Because `∇(ℓ_i n_i / N) = (1/N) ∇(Σ_t ℓ_{i,t})`, the accumulated gradient is exactly the gradient of one large token-weighted batch, up to floating-point reduction order. This is checked by `tests.test_sft` against a single-batch reference, and it matters here because right-padded variable-length batches have different `n_i`. No packing is used, so examples never share attention context.

### D. Optimization, batching, and precision

Both arms use micro-batch 8, gradient accumulation 4 (32 examples per update), maximum sequence length 2,048, AdamW LR `1e-4` for embeddings/norms/auxiliary parameters, Muon LR `2e-4` for hidden matrices, weight decay 0.1 on the Muon group only, betas `(0.9, 0.95)`, Muon momentum 0.95, 5 Newton–Schulz steps, gradient clipping 1.0, 50 warmup updates, and linear decay to a small residual LR at the planned final update. Dropout is 0.0. BF16 autocast is used on CUDA; parameters and optimizer state remain FP32. The model is not `torch.compile`d in the SFT trainer, and the training backends resolved to SDPA attention and the chunked linear-CE backend because `flash-attn` and `liger-kernel` were not installed in the training environment. This is a deliberate, recorded backend choice, not the same kernel set as the 50B pretraining run; training throughput is therefore not comparable to the pretraining baseline.

### E. Checkpoints and resume

`best_dev.pt` and `last.pt` are generation/eval-ready (`format=miniple_sft_checkpoint_v1`); `last_state.pt` is the full resume state (`format=miniple_sft_full_state_v1`) with optimizer, scaler, loader position, counters, and RNG. Resume checks reject a different base hash, dataset manifest, tokenizer, architecture, resolved backend, batch geometry, schedule, or epoch position. `step` is the count of completed SFT updates, including 0; readers do not add one for SFT checkpoints. The curated run was interrupted after it had executed step 620 but had only saved step 600; resuming from `last_state.pt` replayed updates 601–620. This is documented in Section VI-E and in the ledger.

## VI. Training Results

### A. Configurations

**Table VIII. Training configurations.** The only intentional difference between the two full runs is the training split.

| Setting | Curated | Control | Pilot |
|---|---|---|---|
| Run directory | `runs/sft_curated_full` | `runs/sft_control_full` | `runs/sft_pilot_curated` |
| Train split | `train_curated` | `train_control_matched` | `train_curated` |
| Examples | 27,899 | 24,777 | 960 |
| Updates | 872 | 775 | 30 |
| Micro-batch × accumulation | 8 × 4 | 8 × 4 | 8 × 4 |
| AdamW / Muon LR | `1e-4` / `2e-4` | `1e-4` / `2e-4` | `1e-4` / `2e-4` |
| Warmup updates | 50 | 50 | 5 |
| Eval / save interval | 100 / 100 | 100 / 100 | 10 / 10 |
| Max sequence length | 2,048 | 2,048 | 2,048 |
| Precision | BF16 autocast, FP32 masters | same | same |
| Attention / loss backend | SDPA / chunked | SDPA / chunked | SDPA / chunked |
| Seed | 1337 | 1337 | 1337 |
| Final dev CE (training eval) | 1.026832 | 0.959905 | 2.210886 |

The pilot is a pipeline/learning-rate smoke test, not a result. It used the curated split, 30 updates, and a shorter 5-update warmup; its dev CE fell from 2.6670 at step 10 to 2.2109 at step 30, which confirmed that the mask, optimizer, and evaluation path were functioning. It is reported to preserve the negative/early evidence and to document the cost of the setup.

### B. Development curve

**Table IX. Held-out assistant CE and perplexity on `dev`.** The training-time evaluator uses batch 8; the standalone `val_loss` evaluator uses batch 32. Differences between the two are ~1e-4 and are noted below.

| Update | Curated CE | Curated ppl | Control CE | Control ppl |
|---:|---:|---:|---:|---:|
| 100 | 1.683721 | 5.3856 | 1.440212 | 4.2216 |
| 200 | 1.402362 | 4.0648 | 1.277096 | 3.5862 |
| 300 | 1.261347 | 3.5302 | 1.168689 | 3.2178 |
| 400 | 1.206791 | 3.3427 | 1.102366 | 3.0113 |
| 500 | 1.167443 | 3.2138 | 1.042002 | 2.8349 |
| 600 | 1.104573 | 3.0179 | 0.998567 | 2.7144 |
| 700 | 1.063435 | 2.8963 | 0.967883 | 2.6324 |
| 800 | 1.034364 | 2.8133 | — | — |
| Final | **1.026832** (872) | **2.7922** | **0.959905** (775) | **2.6114** |

The control arm is lower at every shared evaluation point. The gap is largest early (0.2435 nats at step 100) and narrows to 0.0669 nats at the end; the curated arm improves faster in absolute CE but does not catch up. The standalone `val_loss` values on the final `best_dev.pt` files are 1.026670 (ppl 2.791754) for curated and 0.959952 (ppl 2.611572) for control. The small difference from the training-time values is consistent with batch geometry and BF16 nondeterminism; the standalone values are used in the evaluation table.

The best checkpoint is the final one in both arms: `best_dev.pt` has step 872 for curated and step 775 for control, and `last.pt` has the same step and dev loss. There was no separate early-stopping decision.

![Figure 1](figures/main_arms_curves.png)

**Figure 1. Development CE and training loss of the two main arms.** The x-axis is unmasked assistant tokens seen, because the arms are matched on that budget and not on updates. Panel (a) shows the training-time `dev` evaluator (every 100 updates and at the end). Panel (b) shows the training loss logged every 10 updates; the shaded span marks curated updates 601–620, which were replayed after the restart. The plotted values are in `figures/main_arms_curves.csv`, and the figure is produced by `eval_nl2bash/plot_sft_curves.py` from the two `metrics.jsonl` files.

### C. Loss, memory, throughput, and time

**Table X. Measured training cost.** Active time is the trainer's monotonic segment timer, including scheduled evaluation and checkpoint writes but excluding data preparation and the restart downtime. The first curated segment is measured from its `start` event to the last logged `train` event at step 620, so its 161.4 s is a lower bound on that segment's process time; the resumed segment's 123.9 s is the trainer's reported `segment_elapsed_seconds`. GPU-hours use these observed active seconds only. Peak memory is the maximum 10-step-window CUDA peak reported in `metrics.jsonl`; it is a lower bound on the process peak if a transient outside a logging window exceeded it.

| Run | Active seconds | GPU-hours | Peak allocated / reserved (GiB) | Median examples/s | Median input tok/s | Median assistant tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Pilot | 52.4 | 0.0146 | 3.09 / 3.53 | 147.2 | 6,057 | 2,482 |
| Curated | 161.4 + 123.9 = **285.3** | **0.0793** | 4.55 / 4.91 | 142.6 | 6,017 | 2,465 |
| Control | **221.0** | **0.0614** | 6.80 / 7.25 | 142.4 | 6,769 | 2,811 |

The control uses more memory (longer commands: maximum assistant length 198 vs 93; maximum input length 591 vs 310) and processes more input/assistant tokens per second, while examples/s is similar. The curated run's wall-clock from the first `start` event to the final `complete` event is 9,869 s (2.74 h), but that includes the interruption and a 2 h 39 min gap before resume; the active-compute figure is the defensible training cost. The control run has no restart, so its wall-clock and active time are the same.

The control's final 10-step training window loss is 1.2385; the curated final window loss is 1.2364. These numbers are from different data and different sequence-length distributions and are not a quality comparison. The dev CE is the comparison of record.

### D. The negative dev-loss finding

The treatment arm is worse on held-out assistant CE at every checkpoint, and at every one of the five seeds (Section VII-H). This is a negative result for the hypothesis that the curation bundle improves NL2Bash SFT at this budget. It is not by itself evidence that curation is harmful: the two arms differ in example count, command length, utility mix, and near-duplicate proximity to `dev`. The most important diagnostic is that the control arm has more lexical near neighbours in `dev` (166 flagged rows touching 100 of 526 items) than the curated arm (92 rows touching 73 items). To separate "better likelihood" from "closer neighbours", we remove the 108 dev items touched by either arm and keep 418 items (8,751 supervised tokens): base CE **4.059043**, curated **1.090941**, control **1.025530**. The control's lower CE on the audit-clean 418 items is therefore not explained by lexical near-duplicate proximity, although semantic duplicates could remain.

A similar audit on the ALFA test removes 12 tasks touched by either arm. On the remaining 288 tasks (6,027 supervised tokens), base CE is **3.96493**, curated CE is **0.94632**, and control CE is **0.91070**; the control advantage also survives there. This is the strongest evidence in the report that the control's lower CE is not merely a near-duplicate artefact. It does not establish functional superiority, because the functional judges disagree with the likelihood ranking (Section VII).

### E. Restart and replayed updates

The curated run was interrupted after step 620. The last saved full state was step 600 (save interval 100), so the resume from `runs/sft_curated_full/last_state.pt` re-executed updates 601–620:

- 20 replayed optimizer updates,
- 640 replayed examples (20 × 32),
- 27,165 replayed non-padding input tokens,
- 11,069 replayed assistant targets.

The canonical completed run is 872 unique updates and 27,899 unique examples. Including replay, the process executed 892 updates and 1,213,895 input-token exposures (1,186,730 + 27,165) and 500,953 assistant targets (489,884 + 11,069). The checkpoint's `repeated_examples` field is 0 because it counts next-epoch wraps, not restart replay; the replay is reported here explicitly. The resume checks passed, including base hash, dataset manifest, tokenizer, architecture, backends, geometry, and schedule. The cause of the interruption was not recorded in the run artifacts; no log line or status file identifies it. The first segment's start-to-last-log span was 161.4 s (a lower bound on that segment's process time) and the resumed segment's reported elapsed time was 123.9 s, giving the 285.3 s observed active total in Table X.

## VII. Evaluation

### A. Generation protocol

The SFT model is prompted with the exact chat-template prefix:

```text
<|bos|><|user_start|>Write a bash command for: {NL}<|user_end|><|assistant_start|>
```

Decoding is greedy, `max_new_tokens=128`, batch size 32, BF16, with compilation and a CUDA graph, stopping at `<|assistant_end|>`. The base model uses the frozen 5-shot plain-text prompt in `prompts/base_fewshot.json`; generation stops at the end of the line or at `<|bos|>`. The five base prompt examples were selected on 2026-11-26 from the pre-alignment `train_clean`, avoiding audit-flagged rows. Against the final splits, four are in the final `train_clean`; the fifth (`alfa:train:027786`) is one of the 1,000 retired evaluation-branch validation IDs that the final pipeline removes from training (`eval_id_val`). The final audit flags none of the five as near any ALFA-test, NL2Bash-test or dev item, and the retired validation set is not used for any decision, so this does not contaminate the evaluation. The prompt was not changed after the base run. The generation metadata records the checkpoint SHA256, prompt hash, decoding settings, `no_stop`/`multiline`/`empty` counts, and peak memory.

On the ALFA test, curated produced 9 `no_stop` outputs out of 300, control 11; neither produced multiline or empty outputs. On the NL2Bash test, curated produced 19 `no_stop` out of 606, control 21; again no multiline or empty outputs. `no_stop` means the model did not emit `<|assistant_end|>` within 128 tokens; the command text is still scored, but this is a formatting failure mode.

### B. Metrics

- **Exact match** compares the prediction with `bash` or `bash2` after whitespace normalization. It is a static string metric.
- **Template match** uses NL2Bash `bashlint` with `tree_dist.one_match(..., ignore_arg_value=True)`. The grammar knows 124 utilities; 51 of the 300 ALFA gold commands use none of them, so the covered subset is also reported.
- **Syntax validity** runs `bash --norc --noprofile -n` on stdin with an empty environment. It parses but never executes.
- **Masked CE** is the assistant-only CE on the frozen split, computed with the same shift and `ignore_index=-1` as training, batch 32, BF16, full vocabulary.
- **`icalfa` functional accuracy** executes the prediction in the icalfa Docker environment and awards 1 only when `submit_command` returns exactly 1.0. TF-IDF is the original InterCode judge; `embed` uses `mxbai-embed-large` cosine similarity > 0.75. Both are reported separately.
- **Retention** uses the four zero-shot multiple-choice tasks (HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm`) and the frozen L2 CE.

The classic and masked metrics operate on the same frozen ALFA rows as `icalfa` but score different things; they are not substitutes. The `icalfa` wrapper retries benchmark errors and reports accuracy excluding errors and errors-as-wrong separately. A benchmark error is not silently counted as a wrong answer; the plain-`icalfa` convention is the errors-as-wrong column.

### C. Completed evaluation results

**Table XI. Complete ALFA-test results.** All 300 tasks were attempted for every model and judge, and both judges use the unmodified `icalfa` 0.3.6 scorer. The `embed` rows marked *proxy* are the primary result: the Linux re-score through the truncating proxy (Section VII-G). The rows marked *legacy* record the earlier legacy-endpoint run. “Excluding errors” is the primary denominator; “errors-as-wrong” is the plain-`icalfa` convention. CIs are 95% bootstrap intervals.

| Metric | Curated | Control | Base |
|---|---:|---:|---:|
| `icalfa` TF-IDF, errors-as-wrong | **56/300 = 18.67%** [14.33, 23.33] | 51/300 = 17.00% [13.00, 21.33] | 1/300 = 0.33% [0.00, 1.00] |
| `icalfa` TF-IDF, excluding errors | 56/300 = 18.67% | 51/299 = 17.06% [13.04, 21.40] | 1/300 = 0.33% |
| `icalfa` TF-IDF benchmark errors | 0 | 1 (task 185) | 0 |
| `icalfa` TF-IDF, by difficulty 0/1/2 | 19 / 25 / 12 | 13 / 19 / 19 | 1 / 0 / 0 |
| `icalfa` TF-IDF, excluding 5 revised rows | 55/295 = 18.64% [14.24, 23.05] | 50/295 = 16.95% [12.88, 21.36] | 1/295 = 0.34% [0.00, 1.02] |
| `icalfa` embed (proxy), excluding errors | **81/300 = 27.00%** [22.00, 32.00] | **79/299 = 26.42%** [21.40, 31.44] | **6/300 = 2.00%** [0.67, 3.67] |
| `icalfa` embed (proxy), errors-as-wrong | 81/300 = 27.00% | 79/300 = 26.33% [21.33, 31.33] | 6/300 = 2.00% |
| `icalfa` embed (proxy) benchmark errors | 0 | 1 (task 185) | 0 |
| `icalfa` embed (proxy), by difficulty 0/1/2 | 25 / 35 / 21 | 18 / 29 / 32 | 5 / 0 / 1 |
| `icalfa` embed (proxy), excluding 5 revised rows | 80/295 = 27.12% | 78/294 = 26.53% | 6/295 = 2.03% |
| `icalfa` embed (proxy), audit-clean (12 tasks removed) | 76/288 = 26.39% | 74/287 = 25.78% | 6/288 = 2.08% |
| `icalfa` embed (legacy), excluding errors | 80/297 = 26.94% [21.89, 31.99] | 78/293 = 26.62% [21.50, 31.74] | 5/297 = 1.68% [0.34, 3.37] |
| `icalfa` embed (legacy) benchmark errors | 3 (77, 216, 231) | 7 (0, 77, 91, 99, 185, 231, 236) | 3 (77, 231, 236) |
| Exact match | 19/300 = 6.33% [3.67, 9.33] | 16/300 = 5.33% [3.00, 8.00] | 0/300 = 0.00% [0.00, 0.00] |
| Template match | 32/300 = 10.67% [7.33, 14.33] | 24/300 = 8.00% [5.00, 11.33] | 0/300 = 0.00% [0.00, 0.00] |
| Syntax valid | 293/300 = 97.67% [95.67, 99.33] | 289/300 = 96.33% [94.00, 98.33] | 293/300 = 97.67% [95.67, 99.33] |
| Template, bashlint-covered subset | 31/249 = 12.45% [8.43, 16.87] | 22/249 = 8.84% [5.62, 12.45] | 0/249 = 0.00% |
| Masked CE / perplexity (`alfa_icalfa`) | **0.94066 / 2.5617** | **0.90264 / 2.4661** | **3.96878 / 52.9199** |
| Masked CE on audit-clean 288 tasks | 0.946319 | 0.910700 | 3.964926 |

With the legacy endpoint, curated had three `embed` errors (tasks 77, 216, 231), base three (77, 231, 236) and control seven (0, 77, 91, 99, 185, 231, 236). Every error except task 185 was the 512-token limit, and the proxy re-score removes all of them. Task 185 is the `icalfa` `list index out of range` bug: it fails on both attempts in both runs and is the only remaining error. The base model's ALFA exact and template scores are zero while its syntax score is 97.67%: its 5-shot outputs parse as valid Bash but almost never equal a gold command. The fair cross-model comparison is therefore the paired shared-task analysis in Section VII-D, not a comparison of raw percentages with different error denominators.

For exact reference, the completed control values are: ALFA exact 16/300 = 0.0533, template 24/300 = 0.0800, syntax 289/300 = 0.9633; ALFA masked CE 0.902637 (ppl 2.4661); `dev` masked CE 0.959952; NL2Bash test CE 0.926279; HellaSwag `acc_norm` 0.359391; PIQA `acc` 0.637650; ARC-Easy `acc` 0.514310; ARC-Challenge `acc_norm` 0.279010; frozen L2 CE 3.619885 (ppl 37.3333); TF-IDF 51/299 = 0.17057 excluding task 185 and 51/300 = 0.17 errors-as-wrong; `embed` (proxy) 79/299 = 0.26421 excluding task 185 and 79/300 = 0.26333 errors-as-wrong (legacy endpoint: 78/293 = 0.26621).

**Table XII. Complete NL2Bash-test results.** These are secondary external checks; the NL2Bash test is not independent of the ALFA test.

| Metric | Curated | Control | Base |
|---|---:|---:|---:|
| Exact match | 29/606 = 4.79% [3.14, 6.60] | 39/606 = 6.44% [4.62, 8.42] | 0/606 = 0.00% [0.00, 0.00] |
| Template match | 68/606 = 11.22% [8.75, 13.70] | 86/606 = 14.19% [11.39, 17.00] | 1/606 = 0.17% [0.00, 0.49] |
| Syntax valid | 595/606 = 98.18% [97.03, 99.17] | 592/606 = 97.69% [96.37, 98.84] | 594/606 = 98.02% [96.86, 99.01] |
| Masked CE / perplexity | 1.00227 / 2.7245 | 0.92628 / 2.5251 | 4.09637 / 60.1215 |

The two benchmarks disagree on the winner: curated is better on ALFA exact/template/syntax and slightly better on ALFA TF-IDF, while control is better on NL2Bash exact/template and on all three masked-CE measurements. The NL2Bash template difference is the only unadjusted p < 0.05 in the paired table (86 vs 68, p = 0.0153), but it would not survive an eight-test Bonferroni correction (0.05/8 = 0.00625; 0.0153 × 8 ≈ 0.12). This is a warning against selecting a single metric as "the" result.

### D. Functional comparison and statistical test

The primary functional comparison is the `embed` judge (proxy re-score). On the 299 ALFA tasks scored `ok` by both SFT runs, curated solves 80 and control 79. 49 tasks are solved by both, 31 only by curated, 30 only by control, and 189 by neither. The exact two-sided McNemar test gives **p = 1.0**. The legacy-endpoint run gave the same answer: 78 vs 78 on 292 shared tasks, 30/30 discordant, p = 1.0. This is a genuine tie, not an unresolved measurement. The one-task gap is also smaller than the spread of the curated checkpoint alone across three greedy generations (82–86/300, Section VII-G). The five-seed replication confirms the tie: +1.25 pp [−1.82, +4.32] (Section VII-H).

The secondary TF-IDF judge scores 55 vs 51 on the 299 shared tasks, with 22 curated-only and 18 control-only successes; **p = 0.636**. After removing the 12 ALFA tasks near-duplicated by either arm, the TF-IDF comparison leaves 287 paired tasks, curated 52 vs control 49, with 21 vs 18 discordant pairs and **p = 0.749**. These data are consistent with no difference; they do not establish that curated is better, nor that it is worse.

**Table XIII. Paired metric comparisons.** Each row is an exact two-sided McNemar/binomial test on the same ALFA tasks (or NL2Bash tasks) scored by both SFT arms; p-values are unadjusted. The `embed` row uses the proxy re-score on the 299 tasks with an `ok` score in both runs; the TF-IDF row uses 299.

| Metric | Curated | Control | Discordant (curated-only / control-only) | Exact p |
|---|---:|---:|---:|---:|
| ALFA `icalfa` embed, proxy (299 shared) | 80 | 79 | 31 / 30 | **1.000** |
| ALFA `icalfa` TF-IDF (299 shared) | 55 | 51 | 22 / 18 | 0.636 |
| ALFA exact match | 19 | 16 | 9 / 6 | 0.607 |
| ALFA template match | 32 | 24 | 15 / 7 | 0.134 |
| ALFA syntax valid | 293 | 289 | 7 / 3 | 0.344 |
| NL2Bash exact match | 29 | 39 | 9 / 19 | 0.087 |
| NL2Bash template match | 68 | 86 | 16 / 34 | **0.0153** |
| NL2Bash syntax valid | 595 | 592 | 12 / 9 | 0.664 |

The only unadjusted p-value below 0.05 is the NL2Bash template comparison, where the control is better (86 vs 68). With **eight** paired tests in this table, a Bonferroni-adjusted threshold is 0.05/8 = 0.00625; the NL2Bash template result does not survive that correction (0.0153 × 8 ≈ 0.12). It is evidence of a consistent control advantage on NL2Bash surface form, not a definitive benchmark win. The ALFA primary `embed` judge is a tie, and the ALFA TF-IDF and exact differences are not significant.

SFT versus base is decisive on ALFA: curated `embed` 81 vs base 6 on 300 shared tasks (79/4 discordant, p = 4.0 × 10⁻¹⁹), control `embed` 79 vs base 6 on 299 (77/4, p = 1.4 × 10⁻¹⁸), and TF-IDF p ≈ 10⁻¹⁷/10⁻¹⁵ (proxy re-score; legacy endpoint p = 7.3 × 10⁻²⁰ and 2.7 × 10⁻¹⁹). On NL2Bash, SFT template accuracy is 68/606 and 86/606 versus base 1/606; exact is 29/606 and 39/606 versus 0/606. The comparison therefore supports a large SFT effect over the base model even though it does not distinguish the two SFT recipes.

The per-difficulty pattern is not monotone. TF-IDF: curated 19/25/12 vs control 13/19/19. `embed` (proxy): curated 25/35/21 vs control 18/29/32, while base is 5/0/1. Curated is better on difficulties 0 and 1, control is better on difficulty 2. With 100 tasks per stratum and no pre-registered stratum-level hypothesis, these differences should not be interpreted individually.

### E. Retention and frozen L2 loss

**Table XIV. Retention.** All three columns are complete standalone reruns: retention via `scripts/evaluate.py` (base batch 8; SFT batch 16) and L2 CE via `scripts/evaluate_loss.py --batch-size 20`; the base column is `runs/eval_nl2bash/base/retention/`, not a supplied reference. SFT values are from `runs/eval_nl2bash/{curated,control}/retention/`. Dataset revisions are identical. The supplied base references agree closely: 39.23/67.95/58.38/27.65 vs the standalone 39.07/67.52/58.38/27.90 (differences −0.16/−0.43/−0.005/+0.25 pp), and supplied L2 CE 2.799718 vs standalone 2.799646 (7 × 10⁻⁵).

| Metric | Base 50B (standalone rerun) | Curated SFT | Control SFT |
|---|---:|---:|---:|
| HellaSwag `acc` | 33.02% | 31.03% | 31.25% |
| HellaSwag `acc_norm` | 39.07% | 35.69% | 35.94% |
| PIQA `acc` | 67.52% | 63.44% | 63.77% |
| PIQA `acc_norm` | 66.65% | 62.73% | 63.28% |
| ARC-Easy `acc` | 58.38% | 49.37% | 51.43% |
| ARC-Easy `acc_norm` | 52.15% | 46.72% | 48.74% |
| ARC-Challenge `acc` | 25.77% | 25.17% | 24.15% |
| ARC-Challenge `acc_norm` | 27.90% | 26.54% | 27.90% |
| Frozen L2 CE | **2.79965** | **3.73441** | **3.61988** |
| Frozen L2 perplexity | **16.44** | **41.86** | **37.33** |

Relative to the standalone base rerun, curated loses 3.38 pp HellaSwag `acc_norm`, 4.08 pp PIQA `acc`, 9.01 pp ARC-Easy `acc`, and 1.37 pp ARC-Challenge `acc_norm`; its L2 CE rises by 0.934760 nats (+33.39%). Control loses 3.13 pp HellaSwag `acc_norm`, 3.75 pp PIQA `acc`, 6.94 pp ARC-Easy `acc`, and 0.00 pp ARC-Challenge `acc_norm`; its L2 CE rises by 0.820239 nats (+29.30%). Both SFT arms forget substantially, and at seed 1337 the control retains slightly better on most benchmarks. Across five seeds only the HellaSwag (−0.47 pp) and L2 CE differences are reliable; PIQA and both ARC differences include zero (Table XIV-g). On the audit-clean dev subset (108 near-duplicated items removed; 418 items, 8,751 supervised tokens), the ordering is the same: base CE 4.059043, control 1.025530, curated 1.090941.

The base checkpoint's internal `step` is 305174, while `baselines/50b/evaluation_metadata.json` and `runs/eval_nl2bash/base/retention/l2_ce.json` label it 305175. This is a metadata-label convention difference for the pretraining checkpoint, not a different checkpoint: the SHA256 and weights are identical. The metric values are unaffected.

### F. Judge calibration and evaluation validity

The two `icalfa` judges were validated without human labels using three oracle prediction sets built from the hand-verified test. The **gold** set predicts `bash` and is a sanity check. The **`bash2`** set predicts the alternative correct command and measures how often the judge accepts a different correct command. The **rotated** set predicts the `bash` of task (i+10) mod 300, a correct command for another task, and measures false positives, as the NL2SH-ALFA paper does with rotated pairs.

**Table XIV-b. Oracle validation of the judges.** The Linux row was run on the same host and with the same truncating proxy as the model scores, and is the reference. The macOS/arm64 row is an earlier run with the same proxy. Neither run had a benchmark error.

| Set | `embed`, Linux | `embed`, macOS | TF-IDF, Linux | TF-IDF, macOS |
|---|---:|---:|---:|---:|
| gold (sanity) | 299/300 | 299/300 | 299/300 | 299/300 |
| `bash2` (acceptance of a correct alternative) | 255/300 = 85.0% | 258/300 = 86.0% | 197/300 = 65.7% | 199/300 = 66.3% |
| `bash2`, only rows with `bash2` ≠ `bash` | 222/266 = 83.5% | 225/266 = 84.6% | 164/266 = 61.7% | 166/266 = 62.4% |
| rotated (false positives) | 10/300 = 3.3% | 9/300 = 3.0% | 2/300 = 0.7% | 2/300 = 0.7% |

`embed` accepts far more correct alternatives than TF-IDF, at the cost of more false positives. TF-IDF is conservative and under-credits correct but differently-worded commands. Task 104 cannot be solved even by the gold command, because `openssl enc` uses a random salt and the two containers' output files never match. Task 100 has a known gold/query inconsistency ("less than 20" vs 40). Both are benchmark properties, not model errors.

**Human calibration.** Track E asks that an external model judge be calibrated with human examples, and the `embed` judge uses an external embedding model. We ran a blind, two-annotator calibration:

- *Sample.* 100 distinct (task, prediction) units drawn from the curated and control ALFA predictions. The population is 565 units: 300 curated rows and 299 control rows, with an identical prediction for the same task counted once. The draw is stratified by the two judges' decisions (`embed` × TF-IDF; strata of 422 / 4 / 52 / 87 units, allocation 66 / 4 / 15 / 15), with seed 1337.
- *Blinding.* Annotators saw only the request, the two reference commands and the prediction, in a seeded random order. They did not see the model or the judge scores. Predicted commands were never executed on the host.
- *Rubric.* The labelling rubric was frozen in `eval_nl2bash/calibration/RUBRIC.md` before sampling. The hidden key was hash-committed in `eval_nl2bash/LEDGER.md` (entry 70) before labelling.
- *Labels.* The two annotators labelled independently and agreed on 89/100 units (Cohen's κ = 0.675). The 11 disagreements were settled jointly, on a sheet that still hid the model and the judge outcomes. No unit was left as "unsure".
- *Analysis.* Each unit is weighted by its stratum size divided by the number of labelled units in that stratum. The metrics therefore refer to the whole population of scored units, not to the over-sampled strata. Intervals are 95% stratified-bootstrap CIs (2,000 resamples, seed 1337).

**Table XIV-d. Judges against the adjudicated human labels (population-weighted, n = 100 labelled units).**

| Judge | Agreement | Sensitivity | Specificity | Precision | Cohen's κ |
|---|---:|---:|---:|---:|---:|
| `embed` (proxy) | 83.9% [77.4, 90.0] | 71.1% [54.5, 90.0] | 87.2% [82.7, 91.7] | 58.4% [40.9, 74.2] | 0.539 [0.353, 0.708] |
| TF-IDF | 86.6% [80.0, 92.8] | 56.8% [41.4, 75.3] | 94.2% [89.9, 98.0] | 71.2% [46.8, 90.3] | 0.552 [0.346, 0.748] |

Both judges agree only moderately with the human labels, and less than the two annotators agree with each other. The trade-off is the one the oracle validation predicts (Table XIV-b):

- `embed` finds more of the commands that humans accept (sensitivity 71% vs 57%). However, about four in ten of the commands it accepts are judged wrong by humans (precision 58%).
- TF-IDF misses more correct commands but accepts fewer wrong ones.

Neither judge should be read on its own as a measurement of functional correctness.

**Table XIV-e. Per-model accuracy: judges vs human estimate.** The human estimate is post-stratified. In each judge stratum, the model's row count is multiplied by the human acceptance rate of that model's labelled units in the stratum. Every model has labelled units in every stratum: 56 units each, of which 12 are shared because both models produced the same command.

| Model | ALFA rows | `embed` (proxy) | TF-IDF | Human estimate [95% CI] |
|---|---:|---:|---:|---:|
| curated | 300 | 27.0% | 18.7% | 19.1% [11.0, 27.4] |
| control | 299 | 26.4% | 17.1% | 28.3% [19.0, 39.3] |
| control − curated | | −0.6 pp | −1.6 pp | +9.2 pp [+0.03, +19.3] |

The human estimate does not reproduce the judges' near-tie. Its point estimate favours control by 9 pp, and `embed` over-credits curated (27.0% vs 19.1%) but not control. This contrast is post hoc and fragile, and it is not a finding that control is better:

- The per-model contrast and its interval were added to the analysis after the labels were in (LEDGER entry 91). They were not part of the planned analysis.
- The lower end of the interval is at zero (+0.03 pp).
- The difference comes mostly from the large stratum that both judges reject (422 units). There, each labelled unit stands for about 6.4 units. Humans accepted 3 of 28 control-only units, 0 of 33 curated-only units and 2 of 5 shared units.
- Using one annotator's labels alone, before adjudication, gives +5.3 pp [−4.5, +16.2] or +2.7 pp [−6.9, +12.2]. Both intervals include zero.

The conclusion we draw is narrower. The human labels give no support for a curated functional advantage, and the curated-vs-control comparison remains inconclusive. On this sample, the `embed` figure of 27% overstates the human-judged accuracy of the curated arm. The labels, the adjudication file, the key and the full analysis are in `eval_nl2bash/results/calibration/`.

### G. Proxy re-score and run-to-run variability

**Why the re-score was needed.** `icalfa`'s `embed` mode sends the first 1,000 characters of each command output to Ollama's legacy `/api/embeddings` endpoint. On longer outputs `mxbai-embed-large` exceeds its 512-token context, and Ollama 0.40 returns an error instead of truncating. `icalfa` reports that as a benchmark error.

**What the proxy does.** The evaluation branch's `ollama_truncate_proxy.py` sits on the address `icalfa` hard-codes. It forwards every request unchanged and, only on that context error, retries Ollama's `/api/embed` with `truncate: true`. Inputs that fit produce byte-identical embeddings, and `icalfa`'s scoring code is unchanged.

**The re-score.** All five models were re-scored on the Linux host (2–3 December 2026; `judge_backend = ollama-truncate-proxy/1`). The proxy truncated 39 of 2,657 embedding requests and recorded no upstream error. The statistics in this report are recomputed by `eval_nl2bash/proxy_rescore_stats.py` into `docs/sft/eval/proxy_rescore.json`. As a check, the script first reproduces the published legacy factorial interaction (+6.92 pp [−1.04, +14.88], n = 289) from the legacy scores.

**Judge run-to-run noise.** 1,474 task scores were `ok` in both the legacy and the proxy run, and 11 of them changed (0.75%): base #291; control #80, #140, #204; quality-only #176, #177, #185, #186, #199, #204; cap-only #204. These tasks involve time-relative `find` predicates (`-ctime`, `-mtime`, `-atime`), a network lookup (`dig`), or destructive commands on `/system`, whose outputs depend on when and in what container state they run. Differences of a few tasks between models are within this noise.

**Generation run-to-run noise.** On the same curated checkpoint, prompts and batch size, a fresh `generate_predictions` run reproduces only 232/300 of the predictions scored in this report. Two warm-cache runs of `eval_nl2bash/chat_infer.py` match that fresh run 300/300, so the inference CLI is faithful to the evaluation generator. Compiled BF16 greedy decoding, however, is not bit-reproducible across kernel-autotuning cache states. The reported accuracies are therefore one draw of the generation process.

**Measured generation spread (curated).** Three generations of the same curated checkpoint were scored with the same judges on the same host (macOS/arm64, proxy, 7 December 2026; `eval_nl2bash/generation_variability.py`, output `docs/sft/eval/generation_variability.json`): the predictions scored in this report, the fresh `generate_predictions` rerun, and the cold-cache `chat_infer` run. They share 232, 221 and 260 of 300 predictions pairwise. All 900 task scores per judge were `ok`.

**Table XIV-c. ALFA accuracy of three generations of the curated checkpoint (same host and judge).**

| Generation | `embed` (proxy) | `tfidf` |
|---|---:|---:|
| Report predictions | 82/300 = 27.33% | 55/300 = 18.33% |
| Fresh `generate_predictions` rerun | 86/300 = 28.67% | 56/300 = 18.67% |
| Cold-cache `chat_infer` | 86/300 = 28.67% | 54/300 = 18.00% |

The spread is 4 tasks (1.33 pp) for `embed` and 2 tasks (0.67 pp) for `tfidf`. No pairwise difference is significant (exact McNemar: `embed` 1/5 discordant, p = 0.219; 2/6, p = 0.289; 3/3, p = 1.0). Every score change comes from a changed prediction; no identical prediction changed score within this run. On this host the report predictions score 82/300 with `embed`, against 81/300 on the Linux host (one task, #111, differs). Only the curated arm was regenerated, so the spread is an estimate for one checkpoint, not for every arm. Differences between arms of a few tasks are within this generation noise.

### H. Five-seed replication of curated vs control (pre-registered)

The design and the analysis were frozen in `eval_nl2bash/LEDGER.md` (entries 85–86) before any new checkpoint was trained. Each arm was retrained with four more seeds (1338–1341), with the same splits, launcher and hyperparameters as seed 1337. The eight `run_config.json` files differ from each other only in `--seed` and the output directory, and their hyperparameters match Table VIII.

**Deviation: training kernels.** The plan (LEDGER entry 85) also fixed the same environment, and this was not met. The launcher resolves the attention and loss backends automatically (`auto`). By the time of the replication, FlashAttention 2.8.3 and Liger were installed in the training environment, so all eight new runs trained with FlashAttention + Liger, whereas the seed-1337 runs trained with SDPA + chunked CE (Table VIII). The two paths compute the same loss with different kernels and numerics. Both arms changed together, so every seed still compares curated and control under one backend, but seed and backend are confounded for seed 1337. As a sensitivity check (not pre-registered), the four FlashAttention seeds alone give an `embed` difference of +1.42 pp [−2.18, +5.01]. The CE, L2 and HellaSwag differences keep their sign and still exclude zero: dev CE +0.0777 [+0.0683, +0.0870], HellaSwag −0.53 pp [−0.78, −0.27]. The conclusions below hold with or without seed 1337. Every run completed one epoch (872 curated / 775 control updates). One control run (seed 1338) was interrupted at about update 90. As the plan requires, it was restarted from scratch with the same seed, not resumed. Every checkpoint went through the full `run_all.sh` evaluation with the truncating proxy; every new `embed` summary records `judge_backend = ollama-truncate-proxy/1`, and none has a benchmark error. The seed-1337 rows are the report's original runs.

**Primary analysis.** The outcome is ALFA `embed` accuracy, one value per checkpoint, compared as mean(curated) − mean(control). The interval is a Welch 95% t-interval with the seed as the unit. The pre-registered reading rule: if the interval includes zero, the arms are not distinguishable at this sample size, and the interval bounds the effect.

**Table XIV-f. ALFA functional accuracy by seed (`embed` proxy and TF-IDF) and dev CE.**

| Seed | Curated `embed` | Control `embed` | Curated TF-IDF | Control TF-IDF | Curated dev CE | Control dev CE |
|---|---:|---:|---:|---:|---:|---:|
| 1337 (report) | 81/300 = 27.00% | 79/299 = 26.42% | 18.67% | 17.06% | 1.0267 | 0.9600 |
| 1338 | 78/300 = 26.00% | 60/300 = 20.00% | 16.00% | 12.67% | 1.0424 | 0.9543 |
| 1339 | 71/300 = 23.67% | 71/300 = 23.67% | 13.33% | 12.67% | 1.0357 | 0.9530 |
| 1340 | 74/300 = 24.67% | 72/300 = 24.00% | 15.33% | 16.33% | 1.0316 | 0.9658 |
| 1341 | 74/300 = 24.67% | 77/300 = 25.67% | 14.00% | 17.00% | 1.0354 | 0.9614 |
| **Mean (SD)** | **25.20% (1.30)** | **23.95% (2.49)** | 15.47% (2.08) | 15.14% (2.28) | 1.0344 (0.0058) | 0.9589 (0.0052) |

**Result.** Curated − control on `embed` is **+1.25 pp, 95% CI [−1.82, +4.32]** (Welch, df 6.0, p = 0.36). The interval includes zero. Under the pre-registered rule, **the two arms are not distinguishable** at five seeds per arm. The data exclude a curated advantage larger than about 4.3 pp and a control advantage larger than about 1.8 pp. The secondary two-level bootstrap gives the same answer. It resamples the 299 tasks scored `ok` by every checkpoint, then the seeds within each arm: +1.07 pp [−3.01, +5.15].

Seed 1337 was the best or second-best seed in both arms: curated 27.00% vs a mean of 25.20%, control 26.42% vs 23.95%. The single-seed accuracies in Tables XI and XIII are therefore about 1–2.5 pp above the five-seed means. Seed 1337 was fixed by the protocol, not chosen. The gap may be ordinary seed variation or the backend difference above, and five seeds cannot tell the two apart. The seed-to-seed spread of one arm (SD 1.3–2.5 pp; control range 20.0–26.4%) is as large as the effects the single-seed comparison tried to resolve.

**Table XIV-g. Secondary outcomes, five seeds per arm.** Means; Welch 95% interval for curated − control. Interval and p are unadjusted, and these comparisons are secondary to the `embed` analysis.

| Outcome | Curated | Control | Curated − control [95% CI] | p |
|---|---:|---:|---:|---:|
| ALFA TF-IDF | 15.47% | 15.14% | +0.32 pp [−2.86, +3.51] | 0.82 |
| ALFA exact match | 5.27% | 5.07% | +0.20 pp [−1.33, +1.73] | 0.75 |
| ALFA template match | 9.00% | 8.33% | +0.67 pp [−1.43, +2.76] | 0.45 |
| ALFA syntax valid | 97.73% | 97.47% | +0.27 pp [−0.94, +1.47] | 0.62 |
| ALFA assistant CE (nats/token) | 0.9334 | 0.8954 | +0.0380 [+0.0264, +0.0496] | 1e-4 |
| dev assistant CE | 1.0344 | 0.9589 | +0.0755 [+0.0674, +0.0836] | 3e-8 |
| HellaSwag `acc_norm` | 35.70% | 36.17% | −0.47 pp [−0.69, −0.25] | 0.001 |
| PIQA | 63.62% | 63.72% | −0.10 pp [−0.85, +0.65] | 0.75 |
| ARC-Easy | 50.00% | 50.35% | −0.35 pp [−1.15, +0.44] | 0.33 |
| ARC-Challenge `acc_norm` | 27.12% | 27.25% | −0.14 pp [−1.06, +0.79] | 0.74 |
| Frozen L2 CE | 3.7514 | 3.6313 | +0.1201 [+0.0929, +0.1473] | 1e-5 |

The replication confirms the single-seed pattern in Sections VII-D and VII-E. The functional and surface metrics show no reliable difference. The control arm has reliably lower cross-entropy on `dev`, on ALFA and on the frozen L2 set, and it keeps slightly more HellaSwag. These CE and retention differences are many seed-SDs wide, so seed noise does not explain them. On ALFA function, the curated recipe buys nothing measurable, and it costs held-out likelihood and a little retention.

### I. IFEval: verifiable instruction following (pre-registered)

Track E asks for objectively checkable instruction following, reported as prompt-level and instruction-level accuracy. The protocol was frozen in LEDGER entry 87 before any model was run. We use all 541 prompts and 834 instructions of `google/IFEval` (revision `966cd895…8e84`) and the scoring rules of lm-evaluation-harness at the pinned commit, with greedy decoding and up to 1,280 new tokens. The SFT models get the training chat template; the base model gets `<|bos|>` + the raw prompt. Eleven checkpoints were run: base, and both arms at all five seeds.

**Prompt for the SFT models.** The training chat template includes the fixed instruction prefix of Table II. Each IFEval prompt is therefore sent as `<|bos|><|user_start|>Write a bash command for: {IFEval prompt}<|user_end|><|assistant_start|>` (`prompting.sft_prompt_ids`). We chose this in the frozen protocol (LEDGER entry 87) because it is the only format the SFT models were trained on. The consequence is that the SFT numbers measure instruction following *under the NL→Bash prompt*: every IFEval request reaches the model as a request for a Bash command. No run without the prefix was made, so this evaluation cannot separate the effect of fine-tuning from the effect of the prefix.

**Deterministic scoring.** The harness scoring is not deterministic. `langdetect`, used by the language and case instructions, is random unless seeded. Some instruction builders also draw a random parameter when a document's value is invalid. Re-scoring the same responses three times gave 58, 59 and 59 correct prompts. `ifeval_eval.score_rows` therefore seeds both generators; the checking rules are unchanged (LEDGER entry 98). Every number below comes from that deterministic re-score of the archived responses. It differs from the first, unseeded scoring by at most 2 prompts or instructions per checkpoint, and it also moves the echo floor by one prompt.

**Table XIV-h. IFEval accuracy.** SFT rows are means over five seeds (SD in brackets). The two floors involve no model: *empty* answers nothing; *echo* returns the prompt itself.

| Model | Prompt-level strict | Instruction-level strict | Prompt-level loose | Instruction-level loose |
|---|---:|---:|---:|---:|
| Floor: empty answer | 0.00% | 0.00% | 0.00% | 0.00% |
| Floor: echo of the prompt | **24.95%** (135/541) | **36.09%** (301/834) | 29.76% (161/541) | 41.01% (342/834) |
| Base (raw prompt, no examples) | 13.49% (73/541) | 23.74% (198/834) | 14.05% (76/541) | 24.22% (202/834) |
| Curated, 5 seeds | 13.01% (1.71) | 24.56% (1.62) | 13.01% (1.71) | 24.56% (1.57) |
| Control, 5 seeds | 13.31% (0.43) | 24.48% (0.26) | 13.31% (0.43) | 24.51% (0.29) |

**Result.** Neither SFT arm follows general instructions better than the base model. Every model scores 11–12 percentage points below a response that simply repeats the prompt.

- *SFT vs base* (pre-registered, seed 1337): curated 58 vs base 73 correct prompts (exact McNemar, 42/57 discordant, p = 0.16); control 76 vs 73 (53/50, p = 0.84). The instruction-level differences are −1.4 pp [−5.1, +2.3] and +1.0 pp [−2.8, +4.8] (prompt-clustered bootstrap). None is significant.
- *Curated vs control* (pre-registered Welch over five seeds): prompt-level strict −0.30 pp [−2.39, +1.80] (p = 0.72), instruction-level strict +0.07 pp [−1.92, +2.07] (p = 0.93). The arms are not distinguishable.

At seed 1337 alone, curated vs control on prompt level gives 58 vs 76, p = 0.011. That comparison was not pre-registered. It disappears across seeds, because curated seed 1337 is that arm's lowest IFEval value (10.72% vs a mean of 13.01%). It shows how a single-seed paired test can mislead.

**Why the SFT models score at the base level.** The responses explain the numbers. Every SFT checkpoint answers 540–541 of the 541 prompts with a single line, and most of these lines start with a command name. For example, "write a 300+ word summary of a Wikipedia page" gets a `curl`/`tr` pipeline, and "write an email to my boss" gets a `mail` command. The models turn every request into Bash. Two causes are confounded here: the fine-tuning, and the prompt itself, which begins with "Write a bash command for:" and so asks for a command. This protocol cannot tell how much of the behaviour each one explains. The instructions they still satisfy are mostly those that a short command meets by accident. At seed 1337, curated and control satisfy "no commas" in 50 and 55 of 66 cases. Curated passes almost every upper length limit: 27 of 28 "fewer than N sentences" and 13 of 18 "fewer than N words". It fails almost every minimum length: 2 of 58 "at least N sentences/words". It also passes many forbidden-word instructions, and required keywords that happen to appear in the command. They almost never satisfy format instructions: highlighted sections 1 and 3 of 48, title 0 of 37. The base model rarely stops: 481/541 generations run to the 1,280-token limit. It satisfies similar instructions by chance, in long continuations. IFEval is therefore consistent with limitation 2. Under their training prompt, these models behave as NL→Bash specialists and do not follow general instructions. The task-specific ALFA gains do not show up as general instruction following under this protocol.

## VIII. Ablations and Controls

**Scope of the controlled comparison.** The primary ablation is curated versus matched control at an equal unmasked-assistant-token budget. It estimates the effect of the **full data recipe**, not of an isolated filter: the arms differ in example count (27,899 vs 24,777), command-length distribution, utility mix, and lexical near-duplicate exposure to `dev` and the tests. It therefore cannot attribute a difference to syntax filtering, placeholder removal, length limits, or the utility cap individually. The token budget is matched to within 9 assistant tokens; the row count is deliberately not matched because it is a consequence of the recipe. The factorial in Section VIII-B subsequently separates the cap from the remaining quality bundle; individual syntax/placeholder/length filters remain unisolated.

**Table XV. Ablation status.**

| Comparison | Status | What it answers |
|---|---|---|
| Curated vs matched control, dev CE | **Run** | Does the curation bundle improve held-out assistant likelihood? Answer: no; control is lower at every checkpoint, including on audit-clean dev items. |
| Curated vs control, ALFA `embed` (primary) | **Run** | 80 vs 79 on 299 shared tasks with the proxy, p = 1.0 (legacy endpoint: 78 vs 78 on 292, p = 1.0); no functional difference. |
| Curated vs control, ALFA TF-IDF | **Run** | +5/300 for curated, p = 0.636; inconclusive. |
| Curated vs control, ALFA exact/template/syntax | **Run** | Curated is ahead on all three static metrics, but exact p = 0.607, template p = 0.134, syntax p = 0.344; none is significant. |
| Curated vs control, NL2Bash | **Run** | Control is better on exact/template and masked CE; template p = 0.0153 unadjusted, not Bonferroni-significant; curated is slightly better on syntax. |
| Curated vs control, retention | **Run** | Both forget; control retains slightly better on most tasks. |
| Base vs SFT, retention/L2 | **Run** | Base > control > curated on frozen L2 CE; both SFT arms forget relative to base. |
| Base vs SFT, ALFA/NL2Bash | **Run** | Decisive ALFA gain: embed (proxy) 81 vs 6 and 79 vs 6, p = 4.0e-19 / 1.4e-18; TF-IDF p ≈ 1e-17/1e-15. Base NL2Bash exact/template is near zero. |
| TF-IDF vs `embed` judge | **Run for all models; oracle-validated on the same host** | Curated 27.00% vs control 26.42% on embed (proxy), p = 1.0; control embed 26.42% vs TF-IDF 17.06% on the same predictions, showing judge sensitivity (Table XIV-b). The judges are not interchangeable. |
| Post-hoc 2×2 factorial (quality filters × utility cap) | **Run** | Separates the cap from the remaining quality bundle; see Section VIII-B. |
| Post-hoc ensemble/candidate selection | **Run (exploratory, no training)** | Label-free selectors and an oracle diagnostic; no deployable gain (Section VIII-C). |
| Individual curation filters (syntax, placeholder, length) | **Partially run: cap vs remaining quality bundle; individual filters still not isolated (optional future work)** | The factorial isolates the cap bundle, not syntax, placeholder, or length separately. |
| Learning-rate / schedule sweep | **Not run (optional future work)** | The retention drop may be LR-related; no sweep was budgeted. |
| Full fine-tuning vs adapters | **Not run (optional future work)** | Track E permits adapters; this project used full fine-tuning only. |
| Multiple seeds | **Done, curated and control only (Section VII-H)** | Five seeds per arm, pre-registered. `embed` curated − control +1.25 pp [−1.82, +4.32]: not distinguishable. The factorial arms remain single-seed. |
| Multi-turn / system-role SFT | **Not run (optional future work)** | The template is single-turn with no system role. |
| `report.py` combined report / `result_eval.json` | **Run for both arms** | `runs/eval_nl2bash/report_curated/` and `runs/eval_nl2bash/report_control/`; these are evaluation-only records (training fields null). Complete records: `docs/sft/eval/result_curated.json`, `docs/sft/eval/result_control.json`. |

The post-hoc factorial now separates the utility cap from the remaining quality bundle, so a separate utility-matched control is no longer an outstanding ablation. The most important remaining **optional** ablation is individual syntax, placeholder, and length filters; the factorial still treats those as one quality bundle. The second is seed replication of the factorial arms. The main arms now have five seeds (Section VII-H), and their seed SD on `embed` (1.3–2.5 pp) is as large as the factorial's single-component contrasts (2.3–3.0 pp). These are future-work upgrades, not unmeasured parts of the reported experiment.

### B. Post-hoc 2x2 factorial: utility cap versus quality filters

The main experiment changes the whole curation bundle at once. To separate the utility cap from the remaining quality filters, we ran a **post-hoc 2x2 factorial** on the frozen `train_clean` pool: quality filters (off/on) × utility cap (off/on). This was launched after the main curated-vs-control result was known; it is **not preregistered**.

**Table XIX. Factorial design and split counts.** All arms target 489,884 unmasked assistant tokens, use seed 1337, and use the same SFT recipe. Dev CE is the final training-evaluator value; the standalone masked-CE rerun is noted below.

| Arm | Quality | Cap | Rows | Input tokens | Assistant tokens | Updates | Dev CE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Control | 0 | 0 | 24,777 | 1,173,869 | 489,875 | 775 | 0.95990 |
| Cap-only | 0 | 1 | 26,877 | 1,174,530 | 489,873 | 840 | 1.03403 |
| Quality-only | 1 | 0 | 25,620 | 1,182,896 | 489,857 | 801 | 0.95971 |
| Curated | 1 | 1 | 27,899 | 1,186,730 | 489,884 | 872 | 1.02683 |

The new split SHA256 values are `2ae4ae06d04796c4116a5a086bb8bd29ca762cc1486cbf43080399ae009245e0` for quality-only and `e6aa4787f515a34d450ce091f7995f7cfbff499efa16834e48eb8154924490b8` for cap-only. The split builder reproduces `train_curated` and verifies its ID/SHA256 (`bfe0b11e…a47111`) before writing the new arms. The factorial audit flags 13 quality-only rows touching 11 ALFA tasks and 5 cap-only rows touching 5 ALFA tasks; exact normalized matches are zero. The new checkpoints are `35525f8ab3aedf590d710da8ecefdb3872392d108f90df4692df2c384382ec33` (quality-only) and `cfb7293e52a7c924f17a895528a7b87f4c38641214b4d3fa7ef87673ebf401a8` (cap-only). Active training time was 565.8 s (0.1572 GPU-h) for quality-only and 575.5 s (0.1599 GPU-h) for cap-only; these include unusually slow shared-disk checkpoint writes and are **not** a speed comparison. Peak VRAM was 3.33/3.88 GiB (allocated/reserved) for quality-only and 6.68/7.02 GiB for cap-only.

The final training-evaluator values in Table XIX are control 0.95990, quality-only 0.95971, cap-only 1.03403, and curated 1.02683. The separate masked-CE evaluator gives control 0.959952, quality-only 0.960008, curated 1.026670, and cap-only 1.035011; the small differences (0.0010 nat or less) are BF16/batch geometry. The factorial conclusions use the training-evaluator values.

**Table XX. Four-arm ALFA and NL2Bash results.** ALFA functional values exclude benchmark errors; denominators are shown. The embed column is the proxy re-score; its only error is control task 185. The legacy-endpoint values were control 78/293, cap-only 71/295, quality-only 66/292 and curated 80/297. Exact/template/syntax are counts out of 300. TF-IDF errors: control 1 (task 185), all others 0; the cap-only task-7 error was retried successfully.

| Arm | ALFA embed | ALFA TF-IDF | Exact | Template | Syntax | ALFA CE | NL2Bash exact | NL2Bash template | NL2Bash CE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Control | 26.42% (79/299) | 17.06% (51/299) | 16 | 24 | 289 | 0.902637 | 39 | 86 | 0.926279 |
| Cap-only | 24.00% (72/300) | 12.67% (38/300) | 14 | 25 | 298 | 0.933563 | 23 | 62 | 1.013163 |
| Quality-only | 24.00% (72/300) | 13.33% (40/300) | 16 | 28 | 297 | 0.887386 | 43 | 89 | 0.925943 |
| Curated | 27.00% (81/300) | 18.67% (56/300) | 19 | 32 | 293 | 0.940659 | 29 | 68 | 1.002272 |

**Table XXI. Four-arm retention and frozen L2.** HellaSwag is `acc_norm`, PIQA and ARC-Easy are `acc`, ARC-Challenge is `acc_norm`.

| Arm | HellaSwag | PIQA | ARC-Easy | ARC-Challenge | L2 CE |
|---|---:|---:|---:|---:|---:|
| Control | 35.94 | 63.77 | 51.43 | 27.90 | 3.619885 |
| Cap-only | 35.62 | 63.93 | 50.55 | 25.94 | 3.694645 |
| Quality-only | 35.98 | 64.25 | 52.23 | 28.41 | 3.700450 |
| Curated | 35.69 | 63.44 | 49.37 | 26.54 | 3.734406 |

![Figure 2](factorial/interaction.png)

**Figure 2. Post-hoc 2x2 interaction plot.** The four arms are shown in the quality-by-cap design. The figure was drawn from the legacy-endpoint embed scores on the common valid ALFA set (n=289); the proxy values are in Table XXII; error bars/confidence intervals are not drawn in the figure and are tabulated in Table XXII.

![Figure 3](factorial/dev_curves.png)

**Figure 3. Development CE curves for the four arms.** The cap arms sit about 0.07 nats above the no-cap arms, while the quality-only and control curves nearly overlap. The common n=289 applies to the ALFA paired analysis, not to `dev`.

**Table XXII. Factorial contrasts and interaction.** Embed contrasts use the proxy re-score on the 299 tasks valid for all four arms (all but control task 185); the legacy-endpoint values on 289 tasks are given in brackets in the text below. TF-IDF component contrasts use 299 pairs where control task 185 is an error, and 300 pairs for the two curated comparisons that do not involve control; the TF-IDF interaction CI uses the 289 common set. p-values are unadjusted exact McNemar; CE intervals are bootstrap 95%.

| Contrast | Embed Δ pp (p) | TF-IDF Δ tasks / pp (p) | ALFA CE Δ nats [95% CI] |
|---|---:|---:|---:|
| Quality-only vs control | −2.68 (0.358) | −11 / −3.69 (0.135) | −0.0163 [−0.0315, −0.0015] |
| Curated vs cap-only | +2.68 (0.396) | +18 / +6.02 (0.0114) | +0.0087 [−0.0068, +0.0238] |
| Cap-only vs control | −2.34 (0.477) | −13 / −4.35 (0.105) | +0.0302 [+0.0088, +0.0516] |
| Curated vs quality-only | +3.01 (0.306) | +16 / +5.35 (0.0195) | +0.0552 [+0.0331, +0.0779] |
| **Interaction:** (curated − cap-only) − (quality-only − control) | **+5.35** [−2.34, +13.04] | **+9.69** [+3.11, +16.61] | **+0.0250** [+0.0046, +0.0459] |

The exact interaction is +1.04 pp [−2.08, +4.15] and the template interaction is +0.35 pp [−3.46, +4.15]. Positive accuracy means the cap helps more when quality filters are on; positive CE means the cap hurts more when quality filters are on. The primary embed interaction CI includes zero; the TF-IDF and CE interaction CIs exclude zero. With the legacy endpoint the embed contrasts on 289 tasks were −4.15 (p = 0.155), +2.77 (0.396), −2.77 (0.403) and +4.15 (0.155), and the interaction was +6.92 pp [−1.04, +14.88]. On the 299-task set used for the proxy embed analysis, the TF-IDF interaction is +9.36 pp [+3.01, +16.05], which also excludes zero.

**Table XXIII. NL2Bash paired contrasts.** Each cell is `A vs B; discordant A-only/B-only; exact p`. All are unadjusted post-hoc comparisons.

| Comparison | Exact | Template | Syntax |
|---|---|---|---|
| Quality-only vs control | 43 vs 39; 13/9; p=0.5235 | 89 vs 86; 21/18; p=0.7493 | 592 vs 592; 9/9; p=1.0 |
| Quality-only vs curated | 43 vs 29; 25/11; p=0.0288 | 89 vs 68; 39/18; p=0.0075 | 592 vs 595; 7/10; p=0.6291 |
| Cap-only vs control | 23 vs 39; 4/20; p=0.0015 | 62 vs 86; 12/36; p=0.0007 | 585 vs 592; 12/19; p=0.281 |
| Curated vs cap-only | 29 vs 23; 13/7; p=0.2632 | 68 vs 62; 22/16; p=0.4177 | 595 vs 585; 16/6; p=0.0525 |
| Curated vs control | 29 vs 39; 9/19; p=0.0872 | 68 vs 86; 16/34; p=0.0153 | 595 vs 592; 12/9; p=0.6636 |

The NL2Bash benchmark favors quality-only, not the full bundle. Quality-only matches or beats control on exact/template (not significant), but is significantly better than curated on exact (p = 0.0288) and template (p = 0.0075). Cap-only is significantly worse than control on exact (p = 0.0015) and template (p = 0.0007). Adding quality filters to the cap improves the curated-vs-cap-only point estimates (exact +6, template +6) but not significantly (p = 0.2632 and 0.4177). These are the clearest component signals in the factorial, but they are unadjusted and one-seed.

**Table XXIV. Utility mechanism on the common ALFA tasks (legacy-endpoint embed, n = 289).** `find-gold` and `non-find-gold` are embed accuracy on tasks whose gold command does or does not use `find`; utility Jaccard compares the predicted and gold utility sets.

| Arm | `find` prediction rate | `find`-gold acc | Non-`find` acc | Utility Jaccard |
|---|---:|---:|---:|---:|
| Control | 38.75% | 40.91% | 18.44% | 0.5404 |
| Cap-only | 30.45% | 26.36% | 22.91% | 0.5419 |
| Quality-only | 34.26% | 28.18% | 19.55% | 0.5360 |
| Curated | 24.91% | 27.27% | 26.82% | 0.5349 |

The cap reduces `find` overprediction (38.75% → 30.45%), and the combination reduces it most (24.91%), while raising non-`find` accuracy to 26.82%. The cost is lower `find`-gold accuracy and worse CE/retention for the cap arms. This is consistent with the cap changing the utility mix rather than uniformly improving command understanding.

**Table XXV. Audit-clean ALFA subset (278 tasks, legacy-endpoint embed).** Removing the 12 tasks near-duplicated by either main arm leaves 278 tasks; the proxy audit-clean values for the main arms are in Table XI; the smaller n is not directly comparable to the 289 common-valid set.

| Arm | Embed accuracy | ALFA CE |
|---|---:|---:|
| Control | 26.62% | 0.9126 |
| Cap-only | 23.38% | 0.9408 |
| Quality-only | 22.30% | 0.9008 |
| Curated | 26.26% | 0.9501 |

The audit-clean ordering matches the full-set pattern: control and curated are highest on embed, quality-only lowest; quality-only has the best CE, curated the worst. This is likelihood/function dissociation again, not a separate significance claim.

Per-difficulty ALFA embed (proxy, excluding errors, d0/d1/d2): control 18/29/32; cap-only 24/28/20; quality-only 20/30/22; curated 25/35/21. TF-IDF: control 13/19/19; cap-only 20/14/4; quality-only 12/19/9; curated 19/25/12. The control is best on hard ALFA; the bundle is better on easy/medium. With 100 tasks per stratum and no preregistered stratum hypothesis, these are descriptive.

**Interpretation.** Both single components are below control on the primary embed judge, although neither difference is significant: quality-only −2.68 pp (p = 0.358), cap-only −2.34 pp (p = 0.477). The combination is best at 27.00% but is not significantly above control (80 vs 79 on 299 shared tasks, p = 1.0). The TF-IDF interaction is positive and excludes zero (+9.69 pp, [+3.11, +16.61]), and the ALFA CE interaction also excludes zero (+0.0250 nats, [+0.0046, +0.0459]); the primary embed interaction does not (+5.35 pp, [−2.34, +13.04]; legacy endpoint +6.92 pp, [−1.04, +14.88]). The pattern is a consistent mechanism, not proof of superiority.

The components trade different objectives. The cap raises dev/ALFA CE and hurts single-component ALFA function; quality-only matches control dev CE but is functionally weaker on ALFA. The combination recovers ALFA function. Quality-only has the best ALFA CE (0.8874) but, tied with cap-only, the lowest embed (24.00%); curated has the worst ALFA CE (0.9407) but the best embed (27.00%). Quality-only is the NL2Bash/CE/retention-accuracy specialist (NL2Bash template 89/606 vs curated 68/606; best HellaSwag/PIQA/ARC-Easy/ARC-Challenge among the four), curated is the ALFA functional specialist, control is strongest on hard ALFA and frozen L2 CE, and cap-only is the syntax specialist (298/300). The combination is synergistic on ALFA function, not additive.

This analysis is **post-hoc, one seed, and based on 299 common ALFA tasks for the proxy embed judge (289 for the legacy endpoint and the CE/TF-IDF interaction CIs)**; the component arms differ in example count (24,777–27,899), command length (cap-only max assistant 261 vs quality-only 93), and utility mix. No multiplicity-adjusted claim is made. The primary embed interaction CI includes zero; the TF-IDF and CE interactions exclude zero. The cap-only arm deliberately includes malformed rows (115 syntax-invalid, 5 placeholder), while quality-only removes them. One quality-only evaluation attempt was discarded because stale Docker container names produced 31 task errors; the clean rerun returned rc=0 and unchanged predictions. The first cap-only evaluation attempt was interrupted by a transient ENOSPC on the shared host after 96 embed cache entries; the cache was repaired by truncating the last line and the run resumed with `run_all.sh`, completing rc=0 at 02:55:38 UTC without changing scores. The five-seed replication of the main arms (Section VII-H) shows an `embed` seed SD of 1.3–2.5 pp per arm, as large as the single-component contrasts here (2.3–3.0 pp). It also shows that seed 1337 was one of the strongest seeds for both curated and control. The factorial therefore identifies a mechanism and a trade-off, not a globally best configuration.

### C. Complementarity and label-free candidate selection

This section uses the **legacy-endpoint** embed scores: the ensemble/selector predictions were not re-scored through the proxy. The curated and control models tie on the primary ALFA embed judge, but they do not fail on the same tasks. On the 292 tasks valid for both in the legacy run, 48 are solved by both, 30 only by curated, and 30 only by control. An oracle that could choose the better candidate per task would score 108/292 = 36.99%, versus 78/292 for each model. This is a **complementarity diagnostic that uses the held-out labels**; it is not a model score or a deployable ensemble.

**Table XXVI. Oracle candidate union on ALFA.** Oracle uses the held-out labels only for this diagnostic and is not a model output.

| Metric | Curated | Control | Oracle union | Headroom |
|---|---:|---:|---:|---:|
| `icalfa` embed (292 common) | 78 | 78 | 108 (36.99%) | +30 |
| `icalfa` TF-IDF (299 common) | 55 | 51 | 73 | +18 |
| Exact (300) | 19 | 16 | 25 | +6 |
| Template (300) | 32 | 24 | 39 | +7 |
| Syntax (300) | 293 | 289 | 296 | +3 |

We then tested label-free selectors that never read `bash`, `bash2`, difficulty, or judge output. The confidence selectors score both candidates under the same assistant-only masked CE and choose the lower-CE candidate; `shorter` chooses the shorter command. Table XXVII reports the classic metrics, which are the diagnostic surface for all selectors. Only `shorter` was also run through both full `icalfa` judges (embed and TF-IDF).

**Table XXVII. Label-free selector results on ALFA classic metrics.** Selected counts are curated/control candidates. The oracle row is shown only for reference and is not deployable.

| Selector | Selected curated/control | Exact | Template | Syntax |
|---|---:|---:|---:|---:|
| Curated alone | 300 / 0 | 19 | 32 | 293 |
| Control alone | 0 / 300 | 16 | 24 | 289 |
| `self` | 149 / 151 | 17 | 27 | 290 |
| `cross_mean` | 147 / 153 | 15 | 23 | 290 |
| Curated-model judge | 234 / 66 | 17 | 30 | 290 |
| Control-model judge | 85 / 215 | 15 | 22 | 289 |
| `shorter` | 203 / 97 | **21** | **32** | **296** |
| Oracle union (not deployable) | n/a | 25 | 39 | 296 |

Each model strongly prefers its own candidate: the curated model has mean CE 0.426 on curated candidates versus 0.570 on control candidates, and the control model has 0.629 versus 0.429. The confidence selectors therefore mostly reproduce a coin flip and do not recover the oracle headroom. `self` and `cross_mean` are at or below the better single arm; the model-specific judges select mostly their own outputs and also fail to recover the union.

The length prior is the only selector with a positive point estimate. It selects 203 curated and 97 control candidates and reaches exact 21/300, template 32/300, and syntax 296/300. On the full embed judge (legacy endpoint; the selector output was not re-scored through the proxy) it reaches **82/294 = 27.89%** (6 benchmark errors), versus curated 80/297 = 26.94% and control 78/293 = 26.62% on the same endpoint. Paired tests are not significant: `shorter` vs curated is +3 on 294 shared tasks (10/7 discordant, p = 0.6291); `shorter` vs control is +3 on 292 shared tasks (24/21, p = 0.7660). Classic paired tests are also null: exact 1/3 discordant (p = 0.625), template 3/3 (p = 1.0), syntax 0/3 (p = 0.25).

The completed TF-IDF run makes the result mixed/neutral rather than a consistent win. `shorter` scores **55/299 = 18.39%** (1 benchmark error), versus curated 56/300 = 18.67% and control 51/299 = 17.06%. On 299 shared tasks it is 55 vs 55 against curated (7/7 discordant, p = 1.0) and 55 vs 51 against control (16/12, p = 0.5716). The length prior therefore gives +0.95 pp embed, +2 exact, and +3 syntax, but no template gain and no TF-IDF gain; every paired comparison is non-significant.

The oracle gap is real but remains inaccessible to these simple label-free rules. The `shorter` result is an exploratory mixed/neutral observation, not a benchmark win, not a deployable ensemble, and not a replacement for the pre-specified comparison. It motivates a learned selector or execution-aware reranking, but execution-aware reranking would require test-time feedback that is unavailable in this protocol. The analysis is post-hoc and one-seed.

## IX. Discussion

### A. Why does the control beat the curated arm on dev CE?

The control has lower assistant CE on `dev`, ALFA, and NL2Bash, and it retains slightly better. The dev, ALFA and L2 CE gaps and the HellaSwag gap hold at all five seeds (Section VII-H). Four non-exclusive explanations are consistent with the data:

1. **Example count and command length.** At a fixed assistant-token budget, the curated arm has 27,899 shorter examples while the control has 24,777 longer examples. The control therefore sees fewer but longer commands per update. Longer commands provide more supervised tokens per example and may teach compositional structure more efficiently; shorter commands may be easier but less informative per sequence. The curated arm's mean assistant length is 17.56 tokens vs 19.77 for control.
2. **Near-duplicate proximity.** The control has more lexical near neighbours in `dev` (100 items vs 73) and ALFA (11 tasks vs 5). This can lower CE without improving generalization. The audit-clean recomputation reduces but does not eliminate the control's advantage: on 418 dev items touched by neither arm, base CE is 4.0590, control 1.0255, curated 1.0909. So proximity is a confound, but not the whole story.
3. **The filters remove useful diversity.** Syntax-invalid rows are not necessarily useless for a model that must learn to avoid them; placeholder rows may teach template patterns; long commands may be hard but informative. The utility cap removes 6,966 `find` rows, which may be a substantial part of the ALFA distribution. Curated commands are also capped at 121 characters, and their maximum assistant length is 93 tokens versus 198 for control.
4. **The control is a better match to the evaluation distribution.** `dev` and the tests are NL2Bash/ALFA commands with a natural length distribution. A random sample of the clean pool preserves that distribution; the curated arm deliberately shortens and rebalances it. The lower CE may reflect distributional match rather than "better learning".

The factorial sharpens the dev-CE explanation. The cap main effect is about +0.07 nats (cap arms 1.0268/1.0340 vs no-cap arms 0.9597/0.9599), while the quality filters are approximately zero. The dev gap between curated and control is therefore mostly the utility cap, not the quality filters. But the cap is not a free win: cap-only raises dev/ALFA CE and lowers single-component ALFA function, while the combination recovers ALFA function. The mechanism is a cap/quality trade-off, not a single "quality" effect; the remaining example-count and length confounds are discussed in Section VIII-B.

### B. Why do likelihood and functional metrics disagree?

Control has lower masked CE on all three splits, but at seed 1337 curated has higher ALFA exact/template/syntax and a slightly higher TF-IDF functional score. Across five seeds those curated leads shrink to at most 0.7 pp, and every interval includes zero, while the CE gap stays (Table XIV-g). So the replicated dissociation is narrower: likelihood reliably favors control, and function is tied. Several factors can produce this:

- CE is dominated by high-frequency tokens and by the model's confidence on common command patterns; a model can be more fluent/likely yet less often exactly right.
- Exact/template metrics reward specific surface forms; curated's filters may have removed malformed or unusual commands, making its outputs more canonical.
- TF-IDF is a conservative functional judge; the 5-task difference is not significant. The more lenient primary `embed` judge is a tie for both arms (80 vs 79 on 299 tasks with the proxy, p = 1.0; 78–78 with the legacy endpoint), so it does not show a curated functional win either.
- The control's lower CE may be partly due to near-duplicate proximity; the audit-clean CE still favors control, but the functional judges are the more relevant target and they do not show a control win on ALFA.

The factorial makes the dissociation explicit. Quality-only has the best ALFA CE (0.8874) but, tied with cap-only, the lowest ALFA embed (24.00%); curated has the worst ALFA CE (0.9407) but the best ALFA embed (27.00%); control is strongest on hard ALFA and frozen L2; cap-only is the syntax specialist (298/300); quality-only is the NL2Bash/retention-accuracy specialist (89/606 template; best HellaSwag/PIQA/ARC-Easy/ARC-Challenge). NL2Bash favors quality-only, not the full bundle, while ALFA functional accuracy favors curated/control. There is no single globally best arm. The honest summary is that the likelihood metrics favor control, the primary ALFA embed judge is a tie between curated and control, the factorial interaction is positive for TF-IDF and CE but not for embed, and a claim that either arm is universally "better" would overfit the metric choice.

### C. Confounds

The experiment has several deliberate and unintended confounds:

- **Bundled filters.** Syntax validity, placeholder removal, length limits, and the utility cap are changed together in the main experiment. The 2x2 factorial isolates the cap from the remaining quality bundle, but not individual syntax, placeholder, or length filters.
- **Factorial component differences.** The four factorial arms range from 24,777 to 27,899 examples; cap-only has maximum assistant length 261 vs 93 for quality-only; cap-only deliberately retains 115 syntax-invalid and 5 placeholder rows. The factorial is therefore a component-bundle comparison, not a clean per-filter isolation.
- **Post-hoc and one seed.** The factorial was launched after the main result was known. It uses one seed, 299 common ALFA tasks for the primary proxy interaction (289 with the legacy endpoint), and unadjusted p-values. No multiplicity-adjusted superiority claim is made.
- **More curated examples at equal tokens.** 27,899 vs 24,777 examples. This is a property of shorter commands, not a matched variable.
- **Near duplicates.** Lexical near duplicates remain in both arms; the control has more `dev`/ALFA neighbours. The audit-clean columns mitigate but do not remove semantic duplicates.
- **Test overlap.** ALFA and NL2Bash tests are not independent; 8 NL2Bash rows touch ALFA. The two scores should not be pooled.
- **Length distribution.** Control has much longer maximum sequences (591 input tokens, 198 assistant tokens) than curated (310, 93). This changes padding, memory, and the effective token mix per update; it also changes throughput.
- **Base contamination unknown.** The 50B pretraining corpus cannot be decontaminated by this pipeline. Base-vs-SFT differences may include pretraining exposure to NL2Bash/ALFA-like text.
- **Backend differences.** SFT training used SDPA/chunked CE without FlashAttention/Liger; the 50B pretraining and the evaluation generation used FlashAttention/Liger. Losses are mathematically the same, but numerical details and speed differ. Training speed is not compared to pretraining.

### D. What would change the conclusion?

The `embed` and base evaluations are complete, and the post-hoc factorial now covers the utility-matched comparison. A causal component claim would become credible with: (i) an individual syntax/placeholder/length filter ablation; (ii) more seeds for the factorial arms (the two main arms now have five; Section VII-H); (iii) an audit-clean evaluation set with semantic, not only lexical, decontamination; and (iv) a learned selector that chooses between the ALFA-specialist and NL2Bash/retention-specialist behaviours without test labels. These upgrades were not completed here; they are future work, not unmeasured parts of the reported experiment. The current evidence is a complete training/evaluation comparison plus a post-hoc mechanism study; it does not support a simple curated functional advantage or a single globally best arm.

## X. Limitations and Threats to Validity

**Protocol compliance and deviations.** The experiment follows the frozen validation/tokenizer, seed 1337, full-vocabulary CE accounting, weights-only Track E initialization, and the no-test-peeking rule. Five deviations must be read with the results: (i) ALFA and NL2Bash are public development benchmarks with public test labels, not an instructor-held-out private test; (ii) the original analysis plan was not preregistered, and the 2x2 factorial and ensemble/candidate-selection analyses were run post hoc after the main result was known, although the data splits, metrics, and model-selection rule were fixed before the final evaluation. The seed replication and IFEval were added later with a plan frozen in advance (LEDGER entries 85–88; Sections VII-H, VII-I); (iii) Track E's generic instruction-following requirement is measured with IFEval only for the base model and the two main arms (Section VII-I); the factorial arms were not run on IFEval; (iv) the main arms have five seeds each, but the factorial arms have one; (v) the `icalfa` embed judge first ran on the legacy 512-token endpoint (3/7/3 benchmark errors). The primary embed numbers come from a re-score through a truncating embedding proxy, which changes the judge's environment but not `icalfa`'s scoring code (Section VII-G). The base model uses a 5-shot plain prompt while SFT uses the chat template, as required by their training formats. No validation bytes, tokenizer, target alignment, or benchmark examples were altered.

1. **Seeds.** The curated and control arms have five seeds each (Section VII-H). Tables XI–XIV, the factorial and the ensemble analyses are single-seed (1337). Seed 1337 was among the best seeds for both arms, so those single-seed accuracies are optimistic by about 1–2.5 pp. Across seeds, the `embed` difference is +1.25 pp [−1.82, +4.32] and the TF-IDF difference +0.32 pp [−2.86, +3.51]. The single-seed 5/300 TF-IDF gap is within seed noise. Generation non-determinism adds noise within a seed (item 5). The four new seeds trained with FlashAttention + Liger kernels, seed 1337 with SDPA + chunked CE, a deviation from the frozen plan (Section VII-H). The conclusions hold on the four new seeds alone.
2. **One domain, single turn.** The task is English NL→Bash, one user turn, no system role, no conversation history. IFEval, run with the training prompt prefix "Write a bash command for:", shows that the models do not follow general instructions under that prompt: they answer almost every IFEval prompt with a one-line command and score at the base level, below an echo of the prompt (Section VII-I). The fine-tuning and the prefix are confounded in this measurement; no run without the prefix was made. The results establish neither general instruction following, nor multi-turn behaviour, nor Italian ability.
3. **Functional judges have benchmark errors and backend limits.** All 300 tasks were attempted per model. With the proxy, valid `embed` denominators are 300 for every model except control (299, task 185). With the legacy endpoint they were 297 (curated), 297 (base), 293 (control), 292 (quality-only) and 295 (cap-only). The primary two-arm comparison uses the 299 tasks valid for both main SFT arms, and the factorial embed contrasts use the 299 tasks valid for all four arms. The evaluation is complete.
4. **`embed` 512-token/Ollama errors and the proxy.** On the legacy endpoint the 512-token limit caused three errors for curated (77, 216, 231), three for base (77, 231, 236), six for control (0, 77, 91, 99, 231, 236), eight for quality-only and five for cap-only. The truncating proxy removes all of them: inputs that fit are passed through byte-identically, and only over-long inputs are truncated to the model context. Truncation is a change to the judge's environment, not to its scoring code, and the original `icalfa` setup is not documented on this point. Control task 185 remains an `icalfa` `list index out of range` bug.
5. **Generation non-determinism.** BF16 generation is not bitwise stable: 44/300 ALFA predictions changed between two runs of the same curated checkpoint and prompts, and a later fresh run reproduced only 232/300 of the scored predictions (Section VII-G). Across three generations of the curated checkpoint, scored on one host, ALFA accuracy spans 82–86/300 (`embed`) and 54–56/300 (`tfidf`); only the curated arm was measured (Table XIV-c). Exact/TF-IDF counts therefore carry generation noise even when the weights and prompts are fixed. All offline metrics and the combined per-arm reports are complete; the complete records are `docs/sft/eval/result_curated.json` and `docs/sft/eval/result_control.json`.
6. **Dev is not a clean test.** It is used for model selection and contains near duplicates; audit-clean CE changes the absolute values (curated 1.0267 → 1.0909 on items touched by neither arm). The dev ranking is informative but not a generalization estimate.
7. **Lexical decontamination only.** The pipeline's matcher and the independent audit are lexical; semantic paraphrases and transformed copies can survive. Near-duplicate removal is defined by the pipeline's word-token thresholds (prompt 0.80, command 0.90) against the held-out data; inside the training pool only exact normalized duplicate pairs are removed. The stricter character-3gram audit still flags training rows near held-out items (Table VI). They were kept, to leave the frozen splits unchanged, and their effect is measured instead: the audit-clean ALFA `embed` result keeps the same conclusion (Section III-F). The control's higher near-duplicate counts are a measured confound, not a solved one.
8. **Test overlap.** ALFA and NL2Bash tests are not independent; 8 NL2Bash rows touch ALFA. The two accuracies are separate measurements, not independent samples.
9. **ALFA train is not execution-verified.** `bashlex` syntax validity is not functional correctness. The curated arm's "syntax-valid" filter removes parse failures, not wrong commands.
10. **Base pretraining contamination is unknown.** The 50B corpus cannot be decontaminated here. Base-vs-SFT comparisons are descriptive.
11. **One hyperparameter setting.** LR 1e-4/2e-4, 50 warmup updates, and one epoch were not swept. The retention drop may be sensitive to LR; a lower LR could reduce forgetting at the cost of adaptation.
12. **Verification status.** `tests.test_nl2bash_data` passes 25/25 after correcting one stale whitespace expectation in a test (test-only; no template, training, or evaluation semantics changed). `eval_nl2bash/tests` passes all 88 tests with none skipped. This was run on 8 December 2026 with `NL2BASH_ROOT` pointing to the pinned NL2Bash checkout and `MINIPLE_NL2BASH_DATA` pointing to the final splits. Without those two variables, the 3 tests that need them are skipped. `tests.test_sft` passes 40 tests with 1 skip. There are no unresolved test failures.
13. **Benchmark flaws.** Task 104 is unsolvable even with gold (`openssl enc` random salt); task 100's gold contradicts its query. Container images are built from unpinned `apt` packages, so exact outputs can vary by build date. The 300-task test has limited statistical power.
14. **Timing scope.** Training timings are active segment times from the trainer, not launcher wall-clock; the curated run includes a 2 h 39 min restart gap in its wall-clock but not in GPU-hours. Evaluation timings are single-GPU wall-clock on a shared host and include Docker/Ollama waits: curated 719 s standard + 568 s separate embed = 1,287 s; control 1,507 s; base 1,271 s; total 4,065 s = 1.1292 h. The factorial adds 1,842 s + 1,764 s, and the project total is 2.6032 GPU-h (upper bound). These are not a controlled speed benchmark. The seed replication adds 0.782 GPU-h of active training time for the eight runs (trainer segment times, as above; 0.077–0.120 h per run) and 0.782 h of IFEval generation for the eleven checkpoints (RTX 3090, according to the IFEval metadata). The interrupted control seed-1338 attempt is not counted. The archive does not record the evaluation time of the eight new checkpoints.
15. **Human evaluation covers a 100-unit calibration sample, not every prediction.** The functional judges are automatic. The blind two-annotator calibration (Section VII-F, Tables XIV-d and XIV-e) covers 100 stratified units from the curated and control ALFA predictions; the base model and the factorial arms were not sampled. Both judges agree only moderately with the humans (κ 0.54 and 0.55; `embed` precision 58%). Every `embed` and TF-IDF accuracy in this report is therefore a judge score, not a measured functional accuracy. The human-estimated accuracies (curated 19.1%, control 28.3%) have wide intervals. Their difference was analysed post hoc and is not robust to the choice of annotator. Prompt-level and instruction-level accuracy are reported separately for IFEval (Section VII-I); ALFA and NL2Bash remain task-level.
16. **Post-hoc factorial.** The 2x2 factorial was launched after the main result was known; it is not preregistered. It uses one seed, the primary embed interaction is evaluated on 299 common ALFA tasks (289 with the legacy endpoint), and no multiplicity-adjusted superiority claim is made.
17. **Component arms are not clean filter isolation.** The factorial separates the cap from the remaining quality bundle, but the four arms differ in example count (24,777–27,899), command length (cap-only maximum assistant 261 vs quality-only 93), and utility mix. Cap-only deliberately retains 115 syntax-invalid and 5 placeholder rows; quality-only removes them. Individual syntax, placeholder, and length filters remain unisolated.
18. **Factorial metric dissociation.** The primary `embed` interaction CI includes zero (+5.35 pp [−2.34, +13.04] with the proxy; +6.92 pp [−1.04, +14.88] with the legacy endpoint); the TF-IDF (+9.69 pp [+3.11, +16.61]) and ALFA CE (+0.0250 nats [+0.0046, +0.0459]) interactions exclude zero. This is a consistent mechanism, not proof that the combination is globally superior. NL2Bash favors quality-only, ALFA function favors curated/control, and no single arm wins every metric.
19. **Factorial infrastructure note.** One quality-only evaluation attempt was discarded because stale Docker container names produced 31 task errors; after removing the stale `intercode-*` containers, the clean rerun returned rc=0 and unchanged predictions. The preserved directory is `runs/eval_nl2bash/quality_only_dockerfail`. The first cap-only attempt was interrupted by a transient ENOSPC after 96 embed cache entries; the cache was repaired by truncating the last line and the run resumed with `run_all.sh`, completing rc=0 at 02:55:38 UTC. These are infrastructure events, not model results.
20. **Ensemble analysis is exploratory and uses the legacy-endpoint embed scores.** The oracle union uses held-out labels only as a diagnostic, not as a model score. The label-free confidence selectors fail to recover the gap, and the `shorter` prior gives a non-significant +0.95 pp embed point estimate with no template or TF-IDF gain. No deployable ensemble or benchmark win is claimed.

## XI. Reproducibility

### A. Environment

**Table XVI. Recorded environment.** Values are from `run_config.json` and the checkpoint provenance. The training environment did not have FlashAttention or Liger installed; the evaluation environment did.

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3090, 24 GiB, UUID `5043b069-a874-2bbc-de57-4d6889d6aff9`, driver `580.178.04` |
| Python | 3.13.17 (curated first segment); 3.13.18 (curated resume, control, evaluation) |
| PyTorch | 2.8.0+cu128 |
| CUDA runtime | 12.8 |
| Training attention / loss | SDPA / chunked linear CE (`ce_chunk_size=2048`); seed replication 1338–1341: FlashAttention 2.8.3.post1 / Liger (backend `auto`, Python 3.13.18) |
| Training compile | none in `train_sft.py` |
| Evaluation generation | FlashAttention + Liger, compiled, CUDA graph, BF16 |
| Tokenizer | `baselines/validation/tokenizer.json`, SHA256 `78025606…104272` |
| Seed | 1337 (main, factorial and ensemble runs); 1338–1341 (seed replication) |
| OS / host | Linux x86_64, Docker 29.10.1; Ollama 0.40.18 with `mxbai-embed-large:latest` (digest `468836162de7f81e`, 1,024 dims). First embed run on the legacy endpoint; primary embed re-score behind `eval_nl2bash/ollama_truncate_proxy.py` (`ollama-truncate-proxy/1`) |

### B. Commands

Data preparation (from `docs/data/nl2bash/provenance.md`; `DATA_PYTHON` is the Python of the `fds-competition` conda environment):

```bash
"$DATA_PYTHON" \
  prepare_nl2bash_data.py download --raw-dir data/nl2bash/raw
"$DATA_PYTHON" \
  prepare_nl2bash_data.py build --raw-dir data/nl2bash/raw \
  --out-dir data/nl2bash/processed --reports-dir docs/data/nl2bash
"$DATA_PYTHON" \
  prepare_nl2bash_data.py analyze
```

The run directories do not contain a `train.log`, and the exact shell history was not preserved. The following launcher-equivalent commands reproduce the recorded `run_config.json` arguments; `PYTHON` is set to the Python of the `sft-cuda` virtual environment, the environment that produced the checkpoints (Python 3.13.17 for the first curated segment, 3.13.18 for the resume/control).

```bash
# Curated arm (one epoch, 872 unique updates; 892 executed with replay)
export PYTHON=/path/to/sft-cuda/bin/python
GPU_ID=0 OUT_DIR=runs/sft_curated_full \
  BASE_CHECKPOINT=baselines/50b/final_l3_mix.pt \
  DATA_DIR=data/nl2bash/processed \
  TRAIN_SPLIT=train_curated EVAL_SPLIT=dev \
  TOKENIZER=baselines/validation/tokenizer.json \
  MICRO_BATCH=8 GRAD_ACCUM=4 LR=1e-4 MUON_LR=2e-4 \
  WARMUP_STEPS=50 MAX_STEPS=0 EVAL_INTERVAL=100 SAVE_INTERVAL=100 \
  LOG_INTERVAL=10 EVAL_BATCH_SIZE=8 SEED=1337 DTYPE=bf16 \
  MAX_SEQ_LEN=2048 GRAD_CLIP=1.0 \
  bash scripts/train_sft.sh

# Control arm (one epoch, 775 updates)
export PYTHON=/path/to/sft-cuda/bin/python
GPU_ID=0 OUT_DIR=runs/sft_control_full \
  BASE_CHECKPOINT=baselines/50b/final_l3_mix.pt \
  DATA_DIR=data/nl2bash/processed \
  TRAIN_SPLIT=train_control_matched EVAL_SPLIT=dev \
  TOKENIZER=baselines/validation/tokenizer.json \
  MICRO_BATCH=8 GRAD_ACCUM=4 LR=1e-4 MUON_LR=2e-4 \
  WARMUP_STEPS=50 MAX_STEPS=0 EVAL_INTERVAL=100 SAVE_INTERVAL=100 \
  LOG_INTERVAL=10 EVAL_BATCH_SIZE=8 SEED=1337 DTYPE=bf16 \
  MAX_SEQ_LEN=2048 GRAD_CLIP=1.0 \
  bash scripts/train_sft.sh
```

The seed replication uses the same launcher and arguments with `SEED=<s> OUT_DIR=runs/sft_<arm>_s<s>` for `s` in 1338–1341; its `run_config.json` files are in `seeds_ifeval.tgz`. The post-hoc factorial arms use the same launcher with `TRAIN_SPLIT=train_quality_only OUT_DIR=runs/sft_quality_only_full` and `TRAIN_SPLIT=train_cap_only OUT_DIR=runs/sft_cap_only_full`; the exact argv is in `docs/sft/factorial/result_quality_only.json` and `result_cap_only.json`, and the split builder/audit records are in `docs/sft/factorial/`. The ensemble analysis uses existing predictions and does not train a model; its rules and outputs are in `docs/sft/ensemble/`.

The actual curated run was interrupted and resumed with the same environment and geometry:

```bash
GPU_ID=0 OUT_DIR=runs/sft_curated_full \
  ...same variables... \
  bash scripts/train_sft.sh --resume runs/sft_curated_full/last_state.pt
```

The launcher only forwards `--resume`; it does not forward arbitrary `train.py` flags. `train_sft.py` was invoked with the arguments recorded in `run_config.json`; the command above is the launcher form of those arguments, not a verbatim shell log.

Evaluation (SFT arms; `PYTHON` as above):

```bash
PATH="$(dirname "$PYTHON"):$PATH" PYTHONPATH="$PWD" \
MINIPLE_NL2BASH_DATA="$PWD/data/nl2bash/processed" \
NL2BASH_ROOT="$PWD/../nl2bash_ext" \
bash eval_nl2bash/run_all.sh sft \
  runs/sft_curated_full/best_dev.pt runs/eval_nl2bash/curated \
  "$PWD/../nl2bash_ext" "$PWD/data/nl2bash/processed"

PATH="$(dirname "$PYTHON"):$PATH" PYTHONPATH="$PWD" \
MINIPLE_NL2BASH_DATA="$PWD/data/nl2bash/processed" \
NL2BASH_ROOT="$PWD/../nl2bash_ext" \
bash eval_nl2bash/run_all.sh sft \
  runs/sft_control_full/best_dev.pt runs/eval_nl2bash/control \
  "$PWD/../nl2bash_ext" "$PWD/data/nl2bash/processed"
```

Base evaluation (completed, 1,271 s):

```bash
PATH="$(dirname "$PYTHON"):$PATH" PYTHONPATH="$PWD" \
MINIPLE_NL2BASH_DATA="$PWD/data/nl2bash/processed" \
NL2BASH_ROOT="$PWD/../nl2bash_ext" \
bash eval_nl2bash/run_all.sh base \
  baselines/50b/final_l3_mix.pt runs/eval_nl2bash/base \
  "$PWD/../nl2bash_ext" "$PWD/data/nl2bash/processed"
```

The curated `embed` step was completed separately after Ollama became available:

```bash
python -m eval_nl2bash.icalfa_scorer \
  --predictions runs/eval_nl2bash/curated/predictions.jsonl \
  --mode embed --out-dir runs/eval_nl2bash/curated/icalfa
```

It used the same legacy Ollama backend (`ollama-legacy`, no truncating proxy) as the control and base runs. The primary embed numbers come from the proxy re-score. Ollama is moved to port 11435 and the proxy takes the address `icalfa` hard-codes:

```bash
OLLAMA_HOST=127.0.0.1:11435 ollama serve &
python -m eval_nl2bash.ollama_truncate_proxy --listen 127.0.0.1:11434 \
  --upstream http://127.0.0.1:11435 --log runs/eval_nl2bash/env/proxy_events.jsonl &
for M in base curated control quality_only cap_only; do
  python -m eval_nl2bash.icalfa_scorer --predictions runs/eval_nl2bash/$M/predictions.jsonl \
    --mode embed --out-dir runs/eval_nl2bash/$M/icalfa_proxy
done
python -m eval_nl2bash.validate_benchmark score --out-dir runs/eval_nl2bash/phase1/judge_validation_linux --modes tfidf embed
python -m eval_nl2bash.proxy_rescore_stats --root . --audit-dir eval_nl2bash/results/data_audit \
  --out docs/sft/eval/proxy_rescore.json
```

Generation spread (macOS host, same Ollama and proxy setup; each `<gen>` directory holds a `predictions.jsonl` of the curated checkpoint):

```bash
for G in report rerun cold; do for MODE in embed tfidf; do
  python -m eval_nl2bash.icalfa_scorer --predictions <gen_$G>/predictions.jsonl \
    --mode $MODE --out-dir <gen_$G>/icalfa_$MODE
done; done
python -m eval_nl2bash.generation_variability --run report=<gen_report> --run rerun=<gen_rerun> \
  --run cold=<gen_cold> --out docs/sft/eval/generation_variability.json
```

The human calibration (Section VII-F) is re-analysed from the committed files with:

```bash
python -m eval_nl2bash.human_calibration analyze --dir eval_nl2bash/results/calibration
```

The seed replication and IFEval (Sections VII-H, VII-I) are recomputed from `seeds_ifeval.tgz` at the repository root (sha256 `6a5c4514…13d9`; no checkpoints). Unpack it outside the repository as `<seeds>`, then:

```bash
E=<seeds>/runs/eval_nl2bash
ARGS=(--run curated:1337=$E/curated --run control:1337=$E/control)
for S in 1338 1339 1340 1341; do ARGS+=(--run curated:$S=$E/curated_s$S --run control:$S=$E/control_s$S); done
python -m eval_nl2bash.seed_summary "${ARGS[@]}" --out docs/sft/eval/seed_summary.json
for D in base curated control curated_s1338 ... control_s1341; do   # all eleven
  python -m eval_nl2bash.ifeval_eval score --responses $E/$D/ifeval/responses.jsonl --out <out>/$D.json
done
python -m eval_nl2bash.ifeval_eval compare --a $E/curated/ifeval/responses.jsonl \
  --b $E/base/ifeval/responses.jsonl --out eval_nl2bash/results/ifeval/compare/curated_vs_base.json
python -m eval_nl2bash.ifeval_eval score --baseline echo --out eval_nl2bash/results/ifeval/baseline_echo.json
```

`seed_summary` reads `ifeval/summary.json` inside each run directory. The committed `seed_summary.json` was computed with those files replaced by the deterministic re-score (LEDGER entry 98). Run on the archive as shipped, the four IFEval rows can differ by at most 2 items per checkpoint.

The combined per-arm reports were generated with:

```bash
python -m eval_nl2bash.report \
  --base-dir runs/eval_nl2bash/base \
  --sft-dir runs/eval_nl2bash/curated \
  --out-dir runs/eval_nl2bash/report_curated

python -m eval_nl2bash.report \
  --base-dir runs/eval_nl2bash/base \
  --sft-dir runs/eval_nl2bash/control \
  --out-dir runs/eval_nl2bash/report_control
```

Both combined reports are evaluation-only records: their training fields are null. The complete template-filled records are `docs/sft/eval/result_curated.json` and `docs/sft/eval/result_control.json`.

The commands above omit `--audit-dir` because, at the time of the run, the packaged `eval_nl2bash/results/data_audit` predated the final split alignment (30,271 curated rows and 573 dev rows). It was refreshed on 2026-11-27 and is now byte-identical to the final audit. The audit-clean numbers in Table XI and Section IX-A were recomputed from the final splits into `runs/eval_nl2bash/data_audit_final` and are recorded compactly in `docs/sft/eval/audit-clean.json`.

**Commit hashes.** On 2026-11-27 the commit messages were rewritten with every tree left unchanged. The code revisions quoted in this report are the hashes recorded at run time (for example `32c4fa02`, `ca2e31c9`, `c5e69ef6`). Their current equivalents on `main` are listed in `docs/sft/experiment-ledger.md`, Appendix.

### C. Artefact hashes and locations

**Table XVII. Key artefacts.** Full hashes are given where they were read from the files or metadata.

| Artefact | Path | SHA256 / size |
|---|---|---|
| Base 50B checkpoint | `baselines/50b/final_l3_mix.pt` | `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`, 1,407,273,863 bytes |
| Tokenizer | `baselines/validation/tokenizer.json` | `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272` |
| Frozen validation | `baselines/validation/val_l2.bin` | `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8` |
| Curated best/last | `runs/sft_curated_full/best_dev.pt`, `last.pt` | `02f133e3a2136352a4fb71e4b20dbb85274bcc2136d49fc0b2606b9146a85328`, 586,062,197 bytes |
| Curated full state | `runs/sft_curated_full/last_state.pt` | `d79a2a6dc38b40522dab963185b7ddcbcf5530fec91785e2646de1a6e9f268aa` |
| Control best/last | `runs/sft_control_full/best_dev.pt`, `last.pt` | `9d8325afbc28f6693472db46196e013e1e4a80c74d0240754465990b4483498b`, 586,062,133 bytes |
| Control full state | `runs/sft_control_full/last_state.pt` | `c452b334d83a96d13ff1ff2781787a514e2f16e73401377d26514aa08dde028c` |
| Pilot best | `runs/sft_pilot_curated/best_dev.pt` | `e62ad156533994abf2bbdde84b3f819df153af5b4d10d372116e6996a23f4fbe` |
| Curated predictions | `runs/eval_nl2bash/curated/predictions.jsonl` | `ec19a8e65c91b19e9065ae38a754e87d192cdcc21c6e876336cd7f2275b218fc` |
| Control predictions | `runs/eval_nl2bash/control/predictions.jsonl` | `45dd5659daa69df259181daca54b09d88fbe3d6ae1bd5e6d1f5878100a58d2b4` |
| Curated TF-IDF summary | `runs/eval_nl2bash/curated/icalfa/summary_tfidf.json` | `211ca6d66ca4702f302c8e6ba4002f36548cca8aa5b19a51c6da1120eeeb6ec2` |
| Curated embed summary | `runs/eval_nl2bash/curated/icalfa/summary_embed.json` | `dbf453f1083d544c6dab5322606945926bb673b1c7f11611e7c5dc9032a680a2` |
| Control TF-IDF summary | `runs/eval_nl2bash/control/icalfa/summary_tfidf.json` | `733581fdc5fa5f90c72240b25327c5484b68ef8e6a46b298e06d994594a3bec2` |
| Control embed summary | `runs/eval_nl2bash/control/icalfa/summary_embed.json` | `12965454e1af3939fea9e56d66e42f582eab684807af3ad6e34b682d6fc01ed6` |
| Base predictions | `runs/eval_nl2bash/base/predictions.jsonl` | `6f496638df58ea457bacdaba2d245ed6254cfe5a0c8098ea1d88936b81b9e68e` |
| Base TF-IDF summary | `runs/eval_nl2bash/base/icalfa/summary_tfidf.json` | `6c4f90417113402dd307326806225f0a55c2b628283ff4281a1f60efe22a91ac` |
| Base embed summary | `runs/eval_nl2bash/base/icalfa/summary_embed.json` | `719a3cb3e53e002c051b310b76fa0b1b30c9770c9f5d1c45f8703b02c7945390` |
| Complete curated record | `docs/sft/eval/result_curated.json` | `ad2ec651350117ac2176b8f37349ab5fbfaadb3580fbda5ff61f7a31cb054805`; complete template-filled record |
| Complete control record | `docs/sft/eval/result_control.json` | `069ce091fe9de2a22444e4d683370501e5c46d19533c46884e795ebb2e3953e9`; complete template-filled record |
| Proxy re-score statistics | `docs/sft/eval/proxy_rescore.json` | computed by `eval_nl2bash/proxy_rescore_stats.py` from the archive `eval_for_simone.tgz` (sha256 `7bb22942…3cee`) |
| Generation spread (curated) | `docs/sft/eval/generation_variability.json` | three curated generations from the same archive, scored on macOS with `embed` (proxy) and `tfidf`; computed by `eval_nl2bash/generation_variability.py` |
| Human calibration | `eval_nl2bash/results/calibration/` | blind sample (`to_label.csv`), key and population (sha256 in LEDGER entry 70), both independent label files, `adjudication.csv`, and `calibration.{json,md}` from `human_calibration.py analyze` |
| Seed replication and IFEval raw outputs | `seeds_ifeval.tgz` (repository root) | eight new training logs, `metrics.jsonl` and `run_config.json`; full `run_all.sh` outputs of the eight new checkpoints and the seed-1337 runs; IFEval responses of all eleven checkpoints; checkpoint sha256 list; proxy events |
| Seed analysis | `docs/sft/eval/seed_summary.json` | per-run values, arm means and SDs, Welch intervals, two-level bootstrap; computed by `eval_nl2bash/seed_summary.py` |
| IFEval scores | `eval_nl2bash/results/ifeval/` | deterministic re-score per checkpoint (`base.json`, `{curated,control}_s{1337..1341}.json`), the two floors, and the pre-registered paired comparisons in `compare/` |
| Audit-clean record | `docs/sft/eval/audit-clean.json` | `9b9b024b34ca4a12491ea4a22157abba3f993c10b4e22eab160635495cad366f`; internal audit hashes `f4cf9a4c…66e5f6` and `68042371…913445` |

The split hashes are in Table III; the data manifest hashes are `d73713a3…2fc0c` (curated) and `997a2635…4b1e` (control), as stored in `run_config.json` and `dataset_manifest.json`. The combined per-arm evaluation records are `runs/eval_nl2bash/report_curated/result_eval.json` and `runs/eval_nl2bash/report_control/result_eval.json`; their training fields are null by design.

Factorial artefacts: [README](factorial/README.md), [summary](factorial/summary.md), [design/splits](factorial/splits.json), [audit](factorial/audit.json), [results](factorial/results.json), [quality-only record](factorial/result_quality_only.json), [cap-only record](factorial/result_cap_only.json), [interaction figure](factorial/interaction.png), and [development curves](factorial/dev_curves.png).

Candidate-selection artefacts: [README](ensemble/README.md), [selection.json](ensemble/selection.json), and the selector outputs under `runs/eval_nl2bash/ensemble_{self,cross_mean,curated,control,shorter}/`. The oracle union is a diagnostic, not a model output.

The full SFT checkpoints (about 559 MB each) and the prepared JSONL splits are local artifacts under `runs/` and `data/`, both git-ignored; they are identified by the hashes above and can be regenerated with the commands in this section. The base checkpoint is a separate release asset and is not redistributed in this repository.

### D. Cost

Training cost is the sum of the active segment times on one RTX 3090: pilot 0.0146 + curated 0.0793 + control 0.0614 = **0.1553 GPU-h**.

Evaluation is single-GPU wall-clock including Docker/Ollama waits, so it is an upper bound on GPU compute:
- Curated: standard `run_all.sh` 719 s + separate successful `embed` 568 s = 1,287 s = 0.3575 h.
- Control: 1,507 s = 0.4186 h.
- Base: 1,271 s = 0.3531 h.
- Evaluation total: 4,065 s = 1.1292 h.
- Main project total: 0.1553 + 1.1292 = **1.2845 GPU-h**, explicitly an upper bound.

Factorial training active time is 565.8 s (0.1572 GPU-h) for quality-only and 575.5 s (0.1599 GPU-h) for cap-only; these include unusually slow shared-disk checkpoint writes and are not speed measurements. Factorial evaluation wall-clock is 1,842 s for quality-only (0.5117 h) and 1,764 s for cap-only (0.4900 h). Using the arm-record totals, the factorial adds 0.6688 + 0.6499 = 1.3187 GPU-h, and the **project total is 1.2845 + 1.3187 = 2.6032 GPU-h**, an upper bound that includes Docker/Ollama waits. The seed replication adds 0.782 GPU-h of active training time for eight runs and 0.782 h of IFEval generation for eleven checkpoints. The evaluation time of the eight new checkpoints is not in the archive. The project total is therefore at least 2.6032 + 1.564 = 4.17 GPU-h. The candidate-selection analysis used existing predictions and classic re-scoring; it added no training and its inference/classic cost was not separately metered. Main-arm per-step timings from `runs/eval_nl2bash/summary.md` (seconds): curated ALFA generation 25, TF-IDF 538, `embed` 1 (failed; successful separate run 568), ALFA classic 5, ALFA CE 6, dev CE 4, NL2Bash generation 25, NL2Bash classic 7, NL2Bash CE 5, retention 96, L2 CE 7; control 22, 579, 755, 5, 5, 5, 22, 7, 5, 95, 7; base 29, 521, 574, 4, 6, 5, 27, 7, 5, 86, 7. These are shared-host wall-clock observations, not a controlled speed benchmark.

**Table XVIII. Submission summary.** The 3.00824 target is the assignment's pretraining CE reference; it is not an SFT objective, so "target reached" is reported for lineage context only. Task metrics are the completed ALFA evaluation; ALFA embed is the proxy re-score. Peak VRAM is the maximum logged training allocation. The quality-only and cap-only rows are post-hoc factorial arms; their training GPU-h includes slow shared-disk checkpoint writes and is **not** a speed comparison.

| Configuration | Parameters (total / trainable) | SFT input / assistant tokens | Frozen L2 CE | 3.00824 target | Time to target | Training GPU-h | Peak VRAM (GiB, allocated / reserved) | ALFA embed / TF-IDF / exact |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| Base 50B (supplied) | 146,496,016 / 0 | 0 / 0 | 2.799646 | yes (pretraining reference) | n/a | inherited 50B pretraining | not measured | 2.00% / 0.33% / 0.00% |
| Control SFT | 146,496,016 / 146,496,016 | 1,173,869 / 489,875 | 3.619885 | no (retention cost) | n/a | 0.0614 | 6.80 / 7.25 reserved | 26.42% / 17.00% / 5.33% |
| Quality-only SFT (post-hoc) | 146,496,016 / 146,496,016 | 1,182,896 / 489,857 | 3.700450 | no (retention cost) | n/a | 0.1572* | 3.33 / 3.88 | 24.00% / 13.33% / 5.33% |
| Cap-only SFT (post-hoc) | 146,496,016 / 146,496,016 | 1,174,530 / 489,873 | 3.694645 | no (retention cost) | n/a | 0.1599* | 6.68 / 7.02 | 24.00% / 12.67% / 4.67% |
| Curated SFT | 146,496,016 / 146,496,016 | 1,213,895 / 500,953 | 3.734406 | no (retention cost) | n/a | 0.0793 | 4.55 / 4.91 reserved | 27.00% / 18.67% / 6.33% |

\* Post-hoc factorial training time includes unusually slow shared-disk checkpoint writes; do not compare these times with the main arms or use them for a speed claim.

## XII. Conclusion

This project built and ran a controlled Track E SFT comparison on NL2Bash/InterCode-ALFA. The pipeline and trainer are reproducible: weights-only initialization from the supplied 50B checkpoint, a frozen tokenizer and chat template, an assistant-only shifted loss, exact token-weighted accumulation, a fresh optimizer, and one epoch with no next-epoch repeats. Both arms improve dramatically over the base model on ALFA: curated `embed` 27.00% vs base 2.00%, control `embed` 26.42% vs base 2.00% (proxy re-score); TF-IDF 18.67% and 17.00% vs base 0.33%; exact match 6.33% and 5.33% vs base 0.00%. NL2Bash template accuracy is 11.22% and 14.19% vs base 0.17%. Both arms nevertheless forget on retention and frozen L2: base L2 CE 2.79965, control 3.61988, curated 3.73441; HellaSwag `acc_norm` 39.07% base vs 35.94% control and 35.69% curated.

The pre-specified curated-vs-control comparison does not support a functional benefit for the full curation bundle. The primary `embed` judge is a tie: 80 vs 79 on 299 shared ALFA tasks with the proxy re-score, exact McNemar p = 1.0 (78 vs 78 on 292 with the legacy endpoint). TF-IDF gives curated +5/300 (p = 0.636). Curated is ahead on ALFA exact/template/syntax, but none of those differences is significant (p = 0.607, 0.134, 0.344), and across five seeds they shrink to at most 0.7 pp. Control is better on NL2Bash template (86 vs 68, p = 0.0153 unadjusted), and that result does not survive an eight-test Bonferroni correction (0.05/8 = 0.00625; 0.0153 × 8 ≈ 0.12). Control also has lower assistant CE on `dev`, ALFA, and NL2Bash, including the audit-clean subsets, and retains slightly better. This is a negative/inconclusive result for the **full recipe** as a single treatment, with confounds of more curated examples at equal tokens, shorter commands, the `find` utility cap, and residual near duplicates. The pre-registered five-seed replication settles the seed question (Section VII-H). The `embed` difference is +1.25 pp [−1.82, +4.32], so the arms are not distinguishable. Control keeps reliably lower dev, ALFA and L2 cross-entropy across seeds. The blind human calibration points the same way (Section VII-F). Both judges agree only moderately with the annotators (κ 0.54 and 0.55). The `embed` judge over-credits the curated arm: 27.0% by the judge against a human estimate of 19.1% [11.0, 27.4], while control is 26.4% by the judge and 28.3% [19.0, 39.3] by humans. So the human labels do not support a curated benefit either. Their +9.2 pp lead for control is post hoc, its interval reaches zero, and it shrinks to +2.7 or +5.3 pp (both CIs include zero) with either annotator's labels alone.

The post-hoc 2x2 factorial changes the interpretation from a simple "bundle null" to a component trade-off. Cap-only raises dev/ALFA CE and reduces single-component ALFA function; quality-only matches control dev CE but is functionally weaker on ALFA; the combination recovers ALFA function. The primary embed interaction is +5.35 pp [−2.34, +13.04] with the proxy (+6.92 pp [−1.04, +14.88] with the legacy endpoint; both include zero), but the TF-IDF interaction is +9.69 pp [+3.11, +16.61] and the ALFA CE interaction is +0.0250 nats [+0.0046, +0.0459] (both exclude zero). NL2Bash favors quality-only (template 89/606 vs curated 68/606; exact 43 vs 29), while ALFA function favors curated/control, control is strongest on hard ALFA and L2, and cap-only is the syntax specialist. The combination is synergistic, not additive, but no single arm is globally best and the primary judge does not establish superiority.

The curated and control candidates are complementary: an oracle union reaches 108/292 legacy-endpoint embed versus 78/78, but simple label-free confidence selection does not recover that headroom, and the `shorter` prior gives only a non-significant +0.95 pp embed point estimate with no template or TF-IDF gain. No deployable ensemble gain is claimed.

On general instruction following (IFEval) neither arm beats the base model, and all three score below an echo of the prompt. Prompt-level strict accuracy is 13.0% (curated, mean of five seeds), 13.3% (control) and 13.5% (base), against 25.0% for the echo. The SFT models were prompted with their training prefix ("Write a bash command for:"), so this measures instruction following under the NL→Bash prompt. Under that prompt, NL→Bash SFT produces a Bash specialist, not a general instruction follower; how much of this comes from the prefix rather than the fine-tuning was not measured.

The remaining upgrades are an individual syntax/placeholder/length filter ablation, more seeds for the factorial arms, semantic rather than only lexical decontamination, and a learned selector that chooses between the ALFA-functional and NL2Bash/retention behaviours without test labels. Those are future work; the reported experiment and its post-hoc factorial are complete.

## References

[1] MiniPLE challenge assignment, `README.md`, `docs/TRACKS.md` (Track E), `docs/PROTOCOL.md`, `docs/SETUP.md`, and `docs/BASELINE.md`, repository `spindro/miniple-challenge`, `v1.1.0`, 2026. Base checkpoint `baselines/50b/final_l3_mix.pt`, SHA256 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`.

[2] X. V. Lin, C. Wang, L. Zettlemoyer, and M. D. Ernst, “NL2Bash: A Corpus and Semantic Parser for Natural Language Interface to the Linux Operating System,” in *Proc. LREC*, 2018. arXiv:1802.08979. Data/repo: `jiacheng-ye/nl2bash`, raw corpus `TellinaTool/nl2bash@d6b9f5bdff45621d190134e31ab63b7bf7002190`.

[3] J. Yang, A. Prabhakar, K. Narasimhan, and S. Yao, “InterCode: Standardizing and Benchmarking Interactive Coding with Execution Feedback,” *NeurIPS*, 2023. arXiv:2306.14898.

[4] F. Westenfelder, E. Hemberg, M. Tulla, S. Moskal, U.-M. O’Reilly, and S. Chiricescu, “LLM-Supported Natural Language to Bash Translation,” *NAACL*, 2025. arXiv:2502.06858. Dataset `westenfelder/NL2SH-ALFA@aa717c642bea32c8eca775d9a29108f405c90716`.

[5] L. Ouyang *et al.*, “Training Language Models to Follow Instructions with Human Feedback,” *NeurIPS*, 2022. arXiv:2203.02155.

[6] J. Wei, M. Bosma, V. Y. Zhao, K. Guu, A. W. Yu, B. Lester, N. Du, A. M. Dai, and Q. V. Le, “Finetuned Language Models Are Zero-Shot Learners,” *ICLR*, 2022. arXiv:2109.01652.

[7] K. Lee, D. Ippolito, A. Nystrom, C. Zhang, D. Eck, C. Callison-Burch, and N. Carlini, “Deduplicating Training Data Makes Language Models Better,” *ACL*, 2022. arXiv:2107.06499.

[8] `icalfa` 0.3.6, benchmark implementation used by `eval_nl2bash`; unmodified scoring function `submit_command`. Integrity checked against the release wheel/sdist in `eval_nl2bash/env_info.py`; Docker images `intercode-bash-1..5`, image ids recorded in `runs/eval_nl2bash/*/icalfa/preflight_*.json`.

[9] NL2Bash `bashlint` at `d6b9f5bdff45621d190134e31ab63b7bf7002190`, used for template match via `eval_nl2bash/bashlint_adapter.py`; fetched outside the repository by `eval_nl2bash/fetch_nl2bash.sh`.

[10] `data_pipeline.chat.ChatTemplate` and `prepare_nl2bash_data.py`, repository `feature/sft`; data pipeline code revision `c5e69ef68b7edf6f7fb32fd50d399354256c9a4e`, seed 1337. Split hashes and provenance: `docs/data/nl2bash/provenance.md`.

[11] `train_sft.py`, `scripts/train_sft.sh`, `muon.py`, `model.py`, and `eval_nl2bash/` in the same repository; SFT code revision `32c4fa020db768bdefda132ab999b58fc42d7efe` (dirty at run time), evaluation revision `ca2e31c9f54a71a400346aff2e9726f3cf269e17`.

[12] Hugging Face `datasets` 5.0.1, `tokenizers` 0.23.3, PyTorch 2.8.0+cu128, and the pinned dataset revisions `Rowan/hellaswag@218ec52e09a7e7462a5400043bb9a69a41d06b76`, `baber/piqa@142f6d7367fd9877f0fb3b5734ea6a545f54cdd1`, `allenai/ai2_arc@210d026faf9955653af8916fad021475a3f00453`.
