# NL2Bash / InterCode-ALFA data pipeline

This directory documents the `feature/data` branch: the data-only part of Track E
(instruction tuning) for the MiniPLE challenge. It covers acquisition,
decontamination, split construction, token accounting, and descriptive analysis.
SFT training, generation, and InterCode-ALFA scoring are out of scope and belong to
the model/evaluation branch.

## Deliverables

| document | contents |
|---|---|
| [`nl2bash-data-pipeline.md`](nl2bash-data-pipeline.md) | design, hypothesis, split policy, chat template, confounds, limitations |
| [`nl2bash/report.md`](nl2bash/report.md) | generated inventory, contamination, split, token and mask report |
| [`nl2bash/provenance.md`](nl2bash/provenance.md) | pinned URLs/revisions, source and split SHA256, exact reproduction commands |
| [`nl2bash/analysis.json`](nl2bash/analysis.json) | machine-readable analysis |
| [`nl2bash/mask_checks.json`](nl2bash/mask_checks.json) | hand-checkable loss-mask boundaries |
| [`nl2bash/tokenized_samples.jsonl`](nl2bash/tokenized_samples.jsonl) | tokenized examples with labels and masks |
| [`nl2bash/plots/`](nl2bash/plots/) | utility, command-length and training-arm plots |

The generated JSONL splits themselves are not committed; they live under the ignored
`data/nl2bash/processed/` directory and are rebuilt from pinned sources.

## Final split summary

All token counts are non-padding tokens. Assistant tokens are the unmasked loss
tokens, including `assistant_end`.

| split | rows | input tokens | assistant tokens |
|---|---:|---:|---:|
| `test_alfa` | 300 | 15,041 | 6,301 |
| `test_nl2bash` | 606 | 31,281 | 12,373 |
| `dev` | 573 | 29,440 | 11,483 |
| `train_clean` | 41,506 | 2,025,059 | 824,679 |
| `train_clean_lenient` | 41,713 | 2,033,090 | 827,597 |
| `train_curated` | 30,271 | 1,307,790 | 528,201 |
| `train_control_matched` | 26,595 | 1,295,806 | 528,186 |
| `train_nl2bash_only` | 7,483 | 373,121 | 144,141 |
| `train_alfa_only` | 34,023 | 1,651,938 | 680,538 |

The two planned arms are `train_curated` and `train_control_matched`, matched on
unmasked assistant tokens (delta −15). The control is a random sample of the same
strictly cleaned pool; the curated arm applies syntax, placeholder, length and
utility-cap filters. At equal token budget curated has more rows because its commands
are shorter, so rows and tokens must be reported separately.

## Why decontamination was necessary

The published splits are not already clean:

- Official NL2Bash is not fully disjoint: 11 raw exact prompt overlaps train/test,
  9 train/dev, and 13 raw exact command overlaps dev/test.
- ALFA train covers 490 unique NL2Bash-test prompts, 492 unique commands and 492 exact
  pairs.
- ALFA train shares 51 unique commands with ALFA test.
- The two frozen tests overlap: 8 NL2Bash-test rows touch ALFA test (2 prompts,
  4 commands, 1 exact pair).

The strict pipeline removes 1,956 rows from 48,729 by decontamination and 5,267 more
by exact-pair deduplication, leaving `train_clean = 41,506`. The final generated
checks are zero for every training arm against both tests and against `dev`. The
frozen test strings are preserved exactly; see `nl2bash/provenance.md` for hashes.

## Chat and loss contract

```text
<|bos|><|user_start|>Write a bash command for: {NL}<|user_end|><|assistant_start|>{BASH}<|assistant_end|>
```

Loss is `0` on BOS, instruction, user text and `assistant_start`; `1` on command
tokens and `assistant_end`. An SFT loader must shift targets one position right
(`input_ids[:-1]` against `labels[1:]`). The tokenizer's special-token IDs and the
mask boundaries are validated by the tests.

## Visual data documentation

`viewer.py` is a read-only, six-page Streamlit app that documents the dataset
and lets you inspect every generated split. The pages cover the overview and
pipeline, the sources, contamination and split policy, the interactive
explorer, the training recipe and control group, and reproducibility and
limitations.

```bash
pip install -r requirements-viewer.txt
streamlit run viewer.py
```

The app reads `data/nl2bash/processed/` and the committed analysis under
`docs/data/nl2bash/`. Run `python prepare_nl2bash_data.py download` and
`python prepare_nl2bash_data.py build` first; run
`python prepare_nl2bash_data.py analyze` to populate the analysis-derived
sections of the contamination page. If the analysis is missing or stale, the
app keeps the local split tables and warns instead of showing unverified
numbers. Set `NL2BASH_DATA_DIR` to point at a different processed directory.
The viewer does not modify the splits.

Design: [viewer visual documentation design](../superpowers/specs/2026-11-26-viewer-visual-documentation-design.md).

## Reproduce

Use the `fds-competition` environment and the pinned dependencies in
`requirements-data.txt`:

```bash
/home/scutigliani/miniforge3/envs/fds-competition/bin/python \
  prepare_nl2bash_data.py download

/home/scutigliani/miniforge3/envs/fds-competition/bin/python \
  prepare_nl2bash_data.py build

/home/scutigliani/miniforge3/envs/fds-competition/bin/python \
  prepare_nl2bash_data.py analyze
```

`download` verifies all source SHA256. `build` writes the splits and full
`split_manifest.json`. `analyze` regenerates `report.md`, `analysis.json`, mask checks,
samples and plots. Rebuilds with the same code and seed produced byte-identical
splits.

## Scope and caveats

No SFT training, GPU run, or benchmark score was produced on this branch. The
curated-vs-control comparison is a bundle-level pilot, not an isolated estimate of
each filter: the utility cap alone removes 10,339 `find` rows, and the curated arm has
more examples at the same token budget. The design document records the planned
ablations, falsification criteria and remaining lexical/pretraining limitations.
