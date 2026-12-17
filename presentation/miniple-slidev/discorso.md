# MiniPLE Challenge — Track E · Discorso / Speaker script

Trascrizione completa del talk, allineata alle note del relatore in `slides.md`.
Lo split è 7 / 6 / 7 slide, circa 3 minuti per presenter. I cue `[click]` indicano quando avanzare l'animazione.


## Presenter 1 — slides 1–7 (~3 min)


### Slide 1 — Cover

Good afternoon, everyone. We are Simone, Luca and Alessio, and today we present our Track E project.


### Slide 2 — One question, three macro steps

Our talk has three parts. In Part 1, I will define the task and the data. In Part 2 we cover supervised fine-tuning. In Part 3 we present the evaluation. The question is whether curation beats a random sample of the same clean pool at a fixed assistant-token budget.


### Slide 3 — Part 1 — Task & Data

Let's start with Part 1


### Slide 4 — A command is right only if its result matches

The task we choose is natural language to Bash: the model receives a natural language request and must output a Bash command.
When do we consider a command to be valid?
[click] Multiple commands can be valid for the same request: for example this two commands are equivalent to each other.
[click] Correct syntax is not enough: this du pipeline is valid Bash, but it does not answer the request.
[click] That is why we evaluate by execution.


### Slide 5 — We start from the 50B-token checkpoint

For this track we start from the 50B-parameter checkpoint.
[click] We did not change the architecture of the model.
[click] Our new stage is full supervised fine-tuning of those weights, followed by evaluation.


### Slide 6 — A clean training pool from two datasets

We start from around 48000 raw training rows from the NL2Bash and InterCode-ALFA datasets.
[click] First, we remove rows that overlap or closely match held-out evaluation data, including dev and the frozen tests.
[click] Then we remove duplicate prompt–command pairs that appear in both datasets.
[click] That is our clean pool: 35,661 rows; the final train/test check shows no exact overlap, and the tests are never used for training or selection.


### Slide 7 — The question: curated or control?

At the same number of unmasked assistant tokens, does curation beat a random sample of the same clean pool? Curated has 27,899 examples and 489,884 assistant tokens after three filters applied together:
- valid syntax with no placeholders
- lengths within the 99th percentile
- and at most 2,000 examples per utility.
Control has 24,777 examples and 489,875 tokens — a random sample keeping the original utility mix; the 9-token difference is sampler residual, not imbalance. All else is fixed: model, tokenizer, template, optimizer, schedule, seed 1337, and one RTX 3090.


## Presenter 2 — slides 8–13 (~3 min)


### Slide 8 — Part 2 — SFT

Part 2 is about the fine-tuning stage.


### Slide 9 — Only the assistant tokens are supervised

Each training example uses a frozen chat template.
[click] the BOS token, the role delimiters, the request and the padding are masked out so they never enter the loss.
[click] We compute the loss only on assistant tokens, using the standard one-token shift, and normalize by the exact number of supervised tokens. That also defines our budget: every target we count is an assistant token.


### Slide 10 — One recipe, two token-matched runs

Both arms start from the same pretrained checkpoint, and we do full fine-tuning of all weights. They share the same recipe: one epoch, effective batch size of 32, AdamW for embeddings and norms, Muon for hidden matrices, with the same learning-rate schedule, seed 1337, on a single RTX 3090. They also share the same assistant-token budget: curated has 27,899 examples and 489,884 tokens, control 24,777 examples and 489,875 tokens. Only the selected training rows differ. Because curated examples are shorter, it takes about 12.5 percent more updates for the same token budget — roughly 0.08 versus 0.06 GPU-hours on one RTX 3090.


### Slide 11 — Control stays lower on held-out CE

We track held-out assistant CE on the dev set; lower is better.
[click] Curated ends at 1.027.
[click] Control ends lower at 0.960, below curated at every matched budget.
[click] The gap is 0.067 nats — but lower dev CE does not represent functional correctness.


### Slide 12 — SFT works; curation is a tie

Now the functional result on the 300-task ALFA test.
[click] Fine-tuning clearly works: the base model barely solves any task, while both SFT arms solve around a quarter — a large gain, with almost no gap between curated and control.
[click] The five-seed replication confirms the tie: the interval includes zero, so there is no functional win for curation.


### Slide 13 — Specialization costs retention

Fine-tuning helps on Bash, but it costs general ability in both arms. Frozen general-text loss rises from about 2.8 to 3.62–3.73 — around a 30% increase, a loss increase rather than a percentage of knowledge forgotten. HellaSwag drops by roughly three points, and ARC-Easy by seven to nine points. General instruction following on IFEval does not improve either: both arms stay at the base level.


## Presenter 3 — slides 14–20 (~3 min)

### Slide 14 — Part 3 — Evaluation

Part 3 is the evaluation: metrics, judge validation and replication.


### Slide 15 — Different types of evaluation

We climb a ladder of five metrics.
[click] Exact match requires the exact gold string; template match ignores arguments.
[click] Syntax only checks parsing, and masked CE measures likelihood, not correctness.
[click] Only icalfa runs the command in Docker against gold. Our functional evidence comes from execution, so we must validate that judge.


### Slide 16 — Validate the judge before trusting the score

The score comes from an automatic judge, so we validate it first.
[click] Against a Linux oracle, both judges recover 299 of 300 gold commands. Embed accepts 85% of alternative commands versus 65.7% for TF-IDF, with more false positives. Human calibration shows moderate agreement: kappa 0.54 for embed and 0.55 for TF-IDF; embed precision is 58.4%, so about four in ten accepted commands are rejected by humans.
[click] Human estimates are 19.1% curated versus 28.3% control, with wide intervals; the control lead is post-hoc and includes zero. Judges are estimates, not ground truth.


### Slide 17 — Five seeds confirm a tie, not a win

We also ran four more seeds per arm under a pre-registered plan.
[click] Seed 1337 was among the best seeds in both arms.
[click] The five-seed means are 25.2% curated and 24.0% control: plus 1.25 points, while seed spread is as large as the effect.
[click] The 95% interval is minus 1.82 to plus 4.32, so it crosses zero. The arms are not distinguishable; excluding seed 1337 confirms the tie.


### Slide 18 — Skill, tie, cost: what we learned

Three takeaways: skill, tie, cost.
[click] SFT works: from 2.0% for the base to roughly 24–27% across arms and seeds.
[click] Curated versus control is a tie: no significant difference, control has lower cross-entropy, and no support for a curated advantage.
[click] Specialization costs retention: general-text CE rises 29–33%, HellaSwag drops to about 36%, and IFEval does not improve. The upside is format: 96–98% syntax-valid Bash-like outputs.


### Slide 19 — Where to go next

Next steps: reasoning before the command, with a short plan before the Bash line; and more epochs and seeds to map the retention–specialization frontier. The 2-epoch runs are preliminary pilots only.


### Slide 20 — Thank you

Thank you. Happy to take questions about the control, the judges, or the replication.
