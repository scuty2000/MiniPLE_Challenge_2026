# MiniPLE Challenge — Track E · Discorso / Speaker script

Trascrizione completa del talk, allineata alle note del relatore in `slides.md`.
Lo split è 7 / 5 / 7 slide, circa 3 minuti per presenter. I cue `[click]` indicano quando avanzare l'animazione.


## Presenter 1 — slides 1–7 (~3 min)


### Slide 1 — Cover

Good afternoon, everyone. We are Simone, Luca and Alessio, and today we present our Track E project.


### Slide 2 — One question, three acts

Our talk has three parts. In Part 1, I will define the task and the data. In Part 2 we cover supervised fine-tuning. In Part 3 we present the evaluation. The question is whether curation beats a random sample of the same clean pool at a fixed assistant-token budget.


### Slide 3 — Part 1 — Task & Data

Let's start with Part 1


### Slide 4 — A command is right only if its result matches

The task we choose is natural language to Bash: the model receives a natural language request and must output a Bash command.
When do we consider a command to be valid?
[click] Multiple commands can be valid for the same request: for example this two commands are equivalent to each other.
[click] Correct syntax is not enough: this du pipeline is valid Bash, but it does not answer the request.
[click] That is why we evaluate by execution.


### Slide 5 — We start from a 50B-token base model

For this track we start from the 50B-parameter checkpoint.
[click] We did not change the architecture of the model.
[click] Our new stage is full supervised fine-tuning of those weights, followed by evaluation.


### Slide 6 — A hashed, clean pool feeds both arms

We start from around 48000 raw training rows from the NL2Bash and InterCode-ALFA datasets.
[click] First, the rows related to the retired evaluation split or near copies are removed,
[click] then we do a decontamination stage against both frozen tests,
[click] and finally we de-duplicate the normalized prompt–command pairs across both sources.
[click] That is our clean pool.


### Slide 7 — The question: curated or control?

At the same number of unmasked assistant tokens, does curation beat a random sample of the same clean pool? Curated has 27,899 examples and 489,884 assistant tokens after four filters applied together:
- valid syntax with no placeholders
- lengths within the 99th percentile
- and at most 2,000 examples per utility.
Control has 24,777 examples and 489,875 tokens — a random sample keeping the original utility mix; the 9-token difference is sampler residual, not imbalance. All else is fixed: model, tokenizer, template, optimizer, schedule, seed 1337, and one RTX 3090.


## Presenter 2 — slides 8–12 (~3 min)


### Slide 8 — Part 2 — SFT

Thank you. Part 2 is the fine-tuning stage: how we train, and what changes in the model.


### Slide 9 — Only the assistant tokens are supervised

Each example uses a frozen chat template.
[click] BOS, role delimiters, the request and padding are masked out: their labels are minus one, so they never enter the loss.
[click] Only the command and the closing assistant-end token are supervised; the loss is shifted by one position and weighted by token count.
[click] Both arms share one recipe: one epoch, batch 32, AdamW 1e-4 and Muon 2e-4, BF16 on one RTX 3090 — about 0.06 to 0.08 GPU-hours per run.


### Slide 10 — One recipe, two runs, matched tokens

Only the selected rows differ. Curated runs 872 unique updates and 0.0793 GPU-hours; control 775 updates and 0.0614. Curated's examples are shorter, so it needs 12.5 percent more updates for the same assistant-token budget — compute we report openly. One interruption replayed 20 updates, adding 27,165 input tokens and 11,069 assistant targets, all counted in exposures. Everything else is fixed: one epoch, no packing, batch 32, warmup plus linear decay, seed 1337.


### Slide 11 — Control stays lower on held-out CE

We track held-out assistant CE on dev; lower is better.
[click] Curated ends at 1.027 after 872 updates.
[click] Control ends lower at 0.960 and stays below curated at every matched budget.
[click] The gap is 0.067 nats in control's favour — but lower dev CE is not functional correctness; that needs the execution judge.


### Slide 12 — SFT works; curation is a tie

Now functional accuracy on the 300-task ALFA test.
[click] On seed 1337, base is 2.0%, curated 27.0%, control 26.4% — a large SFT gain, but only 0.6 points between arms, one task out of 299.
[click] The pre-registered five-seed means are 25.2% curated and 24.0% control: plus 1.25 points, 95% interval minus 1.82 to plus 4.32, which includes zero. A tie; seed 1337 was the best or second-best seed in both arms.
[click] Specialization costs retention: frozen general-text CE rises from 2.80 to 3.62–3.73, a 29–33% increase, and HellaSwag falls from 39.1% to about 36%.

## Presenter 3 — slides 13–19 (~3 min)

### Slide 13 — Part 3 — Evaluation

Part 3 is the evaluation: metrics, judge validation and replication.


### Slide 14 — Climb from string match to execution

We climb a ladder of five metrics.
[click] Exact match requires the exact gold string; template match ignores arguments.
[click] Syntax only checks parsing, and masked CE measures likelihood, not correctness.
[click] Only icalfa runs the command in Docker against gold. Our functional evidence comes from execution, so we must validate that judge.


### Slide 15 — Validate the judge before trusting the score

The score comes from an automatic judge, so we validate it first.
[click] Against a Linux oracle, both judges recover 299 of 300 gold commands. Embed accepts 85% of alternative commands versus 65.7% for TF-IDF, with more false positives. Human calibration shows moderate agreement: kappa 0.54 for embed and 0.55 for TF-IDF; embed precision is 58.4%, so about four in ten accepted commands are rejected by humans.
[click] Human estimates are 19.1% curated versus 28.3% control, with wide intervals; the control lead is post-hoc and includes zero. Judges are estimates, not ground truth.


### Slide 16 — Five seeds confirm a tie, not a win

We also ran four more seeds per arm under a pre-registered plan.
[click] Seed 1337 was among the best seeds in both arms.
[click] The five-seed means are 25.2% curated and 24.0% control: plus 1.25 points, while seed spread is as large as the effect.
[click] The 95% interval is minus 1.82 to plus 4.32, so it crosses zero. The arms are not distinguishable; excluding seed 1337 confirms the tie.


### Slide 17 — Skill, tie, cost: what we learned

Three takeaways: skill, tie, cost.
[click] SFT works: from 2.0% for the base to roughly 24–27% across arms and seeds.
[click] Curated versus control is a tie: no significant difference, control has lower cross-entropy, and no support for a curated advantage.
[click] Specialization costs retention: general-text CE rises 29–33%, HellaSwag drops to about 36%, and IFEval does not improve. The upside is format: 96–98% syntax-valid Bash-like outputs.


### Slide 18 — Where to go next

Next steps: reasoning before the command, with a short plan before the Bash line; and more epochs and seeds to map the retention–specialization frontier. The 2-epoch runs under runs/ are preliminary pilots only.


### Slide 19 — Thank you

Thank you. Happy to take questions about the control, the judges, or the replication.
