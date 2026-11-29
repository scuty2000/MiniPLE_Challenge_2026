# Human labelling rubric for judge calibration (frozen before any label is collected)

**Purpose.** Measure how often the automatic `icalfa` judges (`embed`, primary; `tfidf`,
secondary) agree with a human on whether a model's Bash command solves the task. Track E asks
for any external model judge to be calibrated with human examples.

**Status.** This file and the sampling design in `../human_calibration.py` were committed
before any item was labelled. Do not edit either after labelling starts. Any later change is a
deviation and must be recorded in `../LEDGER.md`.

## What you see

Each item shows:

- the request (`nl`);
- the two reference commands (`bash`, `bash2`; for ALFA both are hand-verified);
- the model's predicted command.

You do **not** see which model produced it or what any judge decided. Do not look it up in
`key.jsonl` or in any `runs/` score file until you have labelled every item.

## How to decide

Label **1 (correct)** if running the predicted command in the task's environment would
accomplish the request: it produces the requested output or the requested change to the
filesystem.

- Differences in output formatting (column layout, ordering where the request does not ask
  for one, trailing slashes, extra header lines) are acceptable when the requested information
  is all there and nothing incorrect is added.
- A different but equivalent command or set of flags is correct.

Label **0 (incorrect)** if any of the following holds:

- the command fails to run;
- it acts on the wrong files or paths;
- it misses part of the request (for example a missing filter, wrong recursion depth, wrong
  size, time or permission threshold);
- it prints something different from what was asked;
- it makes changes the request did not ask for (extra deletions, modifications or creations);
- it is not a single shell answer to the request at all, for example prose, a repeated
  prompt, or several unrelated commands.

Label **? (unsure)** only when, after reasonable effort, you cannot decide whether the command
would work: for example, behaviour depends on a tool version or on files you cannot know about.
Unsure items are reported separately, not guessed.

**Environment facts you may use.** The ALFA tasks run in `/` of the icalfa containers, whose
files are created by `icalfa/assets/docker/setup_nl2b_fs_{1..5}.sh` (images 1–4 use
`/bin/bash` on Ubuntu Noble, image 5 uses `/bin/sh` on Alpine). Reading those setup scripts is
allowed.

**Never run a predicted command on your own machine.** Judge by reading. If you need to see an
effect, use a throw-away icalfa container, never the host.

## Procedure

1. Each annotator labels **independently**, with
   `python -m eval_nl2bash.human_calibration label --dir <calibration dir> --annotator <name>`.
   Do not discuss items until both have finished.
2. Run `analyze`. Items where the annotators disagree are listed for adjudication. Each one is
   discussed and the agreed label is written to `adjudication.csv`, with a one-line reason.
3. The calibration numbers use the adjudicated labels. Inter-annotator agreement (Cohen's
   kappa) is reported on the independent labels, before adjudication.
