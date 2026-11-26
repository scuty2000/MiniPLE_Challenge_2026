# NL2Bash data pipeline design

**Branch:** `feature/sft` (data pipeline merged from `feature/data`)

**Scope:** data acquisition, decontamination, split construction, token accounting, and
descriptive analysis for Track E (instruction tuning) on NL2Bash.  
**Out of scope:** SFT training, model code, generation, InterCode-ALFA execution harness,
and final benchmark scoring. Those are handled on separate branches.

**Generated evidence:** [`report.md`](nl2bash/report.md), [`analysis.json`](nl2bash/analysis.json),
[`provenance.md`](nl2bash/provenance.md), [`mask_checks.json`](nl2bash/mask_checks.json),
and the plots under `nl2bash/plots/`.

## Question

Can a controlled data recipe produce a useful NL2Bash assistant while keeping the
evaluation honest? This branch builds the data foundation for that question:

1. a frozen, documented evaluation set;
2. a clean training pool with no exact or near-duplicate leakage into evaluation;
3. two training recipes for the planned quality-vs-quantity comparison;
4. manifests and token accounting sufficient to reproduce every split.

## Hypothesis and falsification

**Hypothesis.** At a fixed unmasked assistant-token budget, the curated recipe
(syntax-valid, no placeholders, length-filtered, utility-capped, deduplicated)
produces a better NL2Bash assistant than a random sample of the same clean pool.
The proposed mechanism is less utility dominance and fewer malformed or
template-like commands, not simply more unique examples.

**Smallest useful change.** Keep the pretrained checkpoint, tokenizer, chat
template, optimizer/schedule, seed, and evaluation protocol fixed; change only the
training rows. `train_curated` and `train_control_matched` are the two arms.

**Primary check.** InterCode-ALFA functional/exact accuracy from the evaluation
branch, plus held-out assistant-token cross-entropy. Secondary: official NL2Bash
test accuracy and the four retention benchmarks.

**What would falsify it.** Curated is not better than control on ALFA beyond noise;
any gain appears only on NL2Bash or only in loss; retention drops materially; or the
gain disappears when command length and utility mix are controlled. Because curated
commands are shorter, it contains more examples at the same token budget, so report
rows and tokens separately and treat example count as a possible confound, not a
quality effect.

**Known confounds.** The two-arm comparison is deliberately a first pilot, not a
claim that every curation filter is independently beneficial:

- `train_curated` changes four things at once: syntax validity, placeholder removal,
  prompt/command length limits, and the per-utility cap. The primary comparison
  estimates the effect of the bundle. If the pilot is promising and budget remains,
  ablate one filter at a time (especially removing the utility cap) before
  attributing the gain to a single mechanism.
- The utility cap removes 6,966 eligible rows; all of them are `find` (8,966
  eligible `find` rows are capped to 2,000). The control keeps the clean pool's
  original utility mix. A utility-matched control would be needed to separate "less
  utility dominance" from the other filters.
- At the same assistant-token budget, curated has 27,899 rows and the control 24,777.
  Report both row and token counts; do not describe the difference as a pure quality
  effect.
- Exact/near-duplicate detection is lexical (word Jaccard plus character n-grams).
  It can miss semantic paraphrases, and it retains distinct commands attached to the
  same or similar prompt because those are valid alternative annotations.
- The two frozen tests are not independent: 8 NL2Bash-test rows touch the ALFA test
  (2 ALFA prompts, 4 ALFA commands, 1 exact pair). Report the two benchmark scores
  separately, not as independent samples.
- ALFA train is not execution-verified; `bashlex` syntax validity is not a
  functional correctness check. The base checkpoint's pretraining data cannot be
  decontaminated by this pipeline.
- The template is single-turn. It has no system role and no multi-turn history; a
  system message would have to be merged into the first user message by the training
  loader.

## Sources and provenance

| Source | Revision / URL | License | Use |
|---|---|---|---|
| NL2Bash official splits | `jiacheng-ye/nl2bash` loading script, Dropbox archive `nl2bash.zip` (`train.json`, `dev.json`, `test.json`) | data MIT; repo code GPL-3.0 | primary NL2Bash train/dev/test |
| NL2Bash raw corpus | `TellinaTool/nl2bash` at `d6b9f5bdff45621d190134e31ab63b7bf7002190`, `data/bash/all.nl` + `all.cm` | data MIT; repo code GPL-3.0 | provenance and cross-check only |
| NL2SH-ALFA | `westenfelder/NL2SH-ALFA` at `aa717c642bea32c8eca775d9a29108f405c90716`, `train.csv` + `test.csv` | MIT | additional training data and held-out ALFA test |
| Frozen tokenizer | `baselines/validation/tokenizer.json`, SHA256 recorded in manifest | frozen assignment asset | tokenization and chat template |

Every download is pinned by URL plus SHA256. The generated manifest records the
actual hash and byte size. No raw third-party data is committed to Git; `/data/`
is ignored and splits are regenerated with the pipeline.

ALFA is pinned to `aa717c64`, the revision whose 300 test rows are the task data
used by `icalfa 0.3.6` and by `eval_nl2bash`. The later revisions `a99cb578` and
`6cbd6af5` revise five test rows; `train.csv` is byte-identical at all three
revisions (40,639 rows, SHA256 `f45ada6b…`). The generated `test_alfa` content
hash is checked against the eval's expected 300-row hash.

### Preprocessing note

The source loaders trim leading and trailing whitespace from `nl` and `bash`.
This changes 16 ALFA-train NL fields and 13 ALFA-train command fields; it changes
no NL2Bash rows and no ALFA-test or NL2Bash-test rows at the pinned revision. The
generated `test_alfa` rows match the 300 rows expected by the eval (content hash
`fba60f51…`), and the test hashes are recorded in `nl2bash/provenance.md`.

## Definitions

- **Normalized prompt:** Unicode NFKC, lowercase, whitespace collapsed, surrounding
  punctuation stripped. Used for exact-prompt decontamination.
- **Normalized command:** Unicode NFKC, lowercase, whitespace collapsed, surrounding
  quotes/backticks stripped. Used for exact-command decontamination.
- **Near-duplicate prompt:** token Jaccard similarity at or above a documented
  threshold, with a length-ratio guard. Character 5-gram Jaccard is reported as a
  secondary signal. Candidates are generated with an inverted index, then compared.
- **Near-duplicate command:** same procedure on command tokens; exact normalized
  command matches are always removed.
- **Document:** one source pair (`nl`, `bash`). The official NL2Bash splits are
  pair-disjoint, but they are not fully prompt/command-disjoint: the raw audit finds
  11 exact prompt overlaps between train/test, 9 between train/dev, and 13 exact
  command overlaps between dev/test. The pipeline removes those overlaps. ALFA pairs
  are treated as individual documents, but any pair sharing a normalized prompt or
  command with a held-out set is removed.

## Split policy

The primary evaluation target is the public **InterCode-ALFA test set** (300 prompts,
two reference commands each). The public **NL2Bash test set** is kept as a secondary
external check. Both are frozen and never used for model selection.

| Split | Contents | Rule |
|---|---|---|
| `test_alfa` | ALFA `test.csv`, 300 rows | frozen, unchanged |
| `test_nl2bash` | NL2Bash official `test.json` | frozen, unchanged |
| `dev` | NL2Bash official `dev.json` | remove overlaps with both frozen tests; never train on it |
| `train_clean` | NL2Bash train + ALFA train | remove eval ids/content, then deduplicate and decontaminate against `dev`, `test_nl2bash`, `test_alfa` |
| `train_curated` | subset of `train_clean` | syntax-valid, no placeholders, length filters, utility cap |
| `train_control_matched` | random subset of `train_clean` | same assistant-token budget as `train_curated`, seed 1337 |
| `train_nl2bash_only` | subset of `train_clean` from NL2Bash | source-mix analysis |
| `train_alfa_only` | subset of `train_clean` from ALFA | source-mix analysis |

Decontamination is conservative by default:

1. remove the frozen eval split first: the 1,000 validation and 1,849 exclusion
   ALFA ids, plus every training row whose normalized NL or command is an exact or
   char-3gram near duplicate (Jaccard ≥ 0.7 / 0.7) of those val+exclude rows. The
   normalization, n-gram size and thresholds are imported from
   `eval_nl2bash.leakage`, not redefined here;
2. remove exact normalized prompt matches;
3. remove exact normalized command matches (either ALFA reference command);
4. remove near-duplicate prompts and commands above the documented threshold;
5. remove source-level duplicates (an ALFA pair that repeats an NL2Bash pair is
   represented once, with NL2Bash provenance preferred);
6. record every removal reason and count in the manifest.

`dev` is also passed through the eval barrier before it is used for model
selection, so it is disjoint from both frozen tests and from the eval
validation/exclusion content. A lenient sensitivity split is also produced for
analysis: only exact pairs and near-duplicate prompts are removed, while exact
command overlap is retained. The strict split is the primary training pool.

## Training recipes

`train_curated` is the treatment arm:

- command parses with `bashlex`;
- no `{{...}}` placeholders or unknown template markers;
- no newline-containing commands (ALFA is explicitly not a multi-line dataset);
- command length within a documented percentile range;
- per-utility cap to reduce the `find` dominance;
- deduplication already applied upstream.

`train_control_matched` is the control arm: a random sample from `train_clean`
without the curation filters, sampled to the same number of unmasked assistant
tokens as the curated arm. Both arms use seed 1337, the same chat template, and the
same tokenizer.

The materialized comparison uses **489,884 assistant tokens** for the curated arm
and 489,875 for the matched control (delta -9). The pipeline also writes full pools
plus a token-budget sampler so a different budget can be fixed before training
without regenerating data. Curated commands are shorter than the clean-pool average,
so the curated arm contains more examples (27,899) than the control (24,777) at the
same assistant-token budget; this is a property of the recipe, not a hidden match.

## Chat format and token accounting

Canonical rendering:

```text
<|bos|><|user_start|>Write a bash command for: {nl}<|user_end|><|assistant_start|>{bash}<|assistant_end|>
```

Loss mask:

- `0` for BOS, the instruction prefix, user text, user delimiters, and
  `assistant_start`;
- `1` for assistant command tokens and `assistant_end`;
- targets shifted one position to the right; ignored positions use `-1`.

The pipeline reports, separately:

- total non-padding input tokens;
- unmasked assistant loss tokens;
- examples, mean, median, p95, and maximum lengths;
- token counts by source and split.

A small tokenized sample and a hand-checkable mask report are committed; full
tokenized arrays are generated locally because they are large.

## Analyses

The pipeline produces machine-readable JSON and a Markdown report covering:

- source counts, byte sizes, SHA256, and license/provenance;
- duplicate pairs, duplicate prompts, duplicate commands;
- utility distribution and long-tail coverage;
- prompt/command length distributions;
- exact and near-duplicate overlap matrices between all splits;
- every decontamination removal by reason, including the eval val/exclude barrier;
- a zero-leakage audit of every generated training pool against the eval
  val+exclude content;
- token counts and estimated SFT exposure at one epoch;
- chat-template examples and mask boundary checks;
- sensitivity of the overlap counts to the near-duplicate threshold.

## Reproducibility

- fixed seed `1337` for sampling;
- pinned source URLs/revisions;
- SHA256 for raw downloads, generated splits, and tokenizer;
- a manifest with code revision, command, seed, thresholds, and counts;
- deterministic ordering: sort by stable source ID before sampling;
- tests for normalization, determinism, split disjointness, and mask correctness.

## Open decisions resolved by the analysis

- near-duplicate threshold and length guard;
- curated command-length range and per-utility cap;
- final SFT token budget;
- whether `train_clean` or a source-balanced pool is the better control.

These are recorded in the generated manifest and report, not hidden in code.
