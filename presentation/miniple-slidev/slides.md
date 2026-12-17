---
theme: default
title: MiniPLE Project — Natural Language to Bash Commands
colorSchema: auto
transition: fade
hlcFooter: MiniPLE · Track E — NL→Bash SFT
layout: cover
class: hlc-cover text-left
---

<img :src="'./sapienza-logo.png'" class="c-sap" alt="Sapienza Università di Roma">

<CoverTerminal class="c-term" />

<div class="c-text">
  <div class="c-kick">MINIPLE CHALLENGE<br>TRACK E — INSTRUCTION TUNING</div>
  <h1>MiniPLE<br><span class="c-x">× NL2BASH</span></h1>
  <div class="c-place">Natural Language to Bash Commands</div>
  <div class="c-rule"></div>
  <div class="c-author">Simone Mazzi<br>Luca Scutigliani<br>Alessio Marini</div>
  <div class="c-contrib">Sapienza University of Rome<br>December 2026</div>
</div>

<!--
PRESENTER 1 · slides 1–7 · ~3 min

Good afternoon, everyone. We are Simone, Luca and Alessio, and today we present our Track E project.
-->

---
---

<div class="kicker">Roadmap</div>

# One question, three macro steps

<div class="roadmap-grid">
  <div class="roadmap-card">
    <div class="roadmap-part">Part 1</div>
    <div class="roadmap-title">Task &amp; Data</div>
    <div class="roadmap-desc">What a correct command means, the 50B base model, and the clean pool behind both arms.</div>
    <ul class="roadmap-list">
      <li>Natural language → Bash</li>
      <li>Execution matters, not syntax</li>
      <li>48,729 → 35,661 clean rows</li>
    </ul>
  </div>
  <div class="roadmap-card">
    <div class="roadmap-part">Part 2</div>
    <div class="roadmap-title">SFT</div>
    <div class="roadmap-desc">One controlled recipe, two token-matched runs, and the trade-off between a new skill and retained capability.</div>
    <ul class="roadmap-list">
      <li>Assistant-only loss mask</li>
      <li>Curated vs control curves</li>
      <li>2% → ~24–27% functional</li>
    </ul>
  </div>
  <div class="roadmap-card">
    <div class="roadmap-part">Part 3</div>
    <div class="roadmap-title">Evaluation</div>
    <div class="roadmap-desc">A ladder of five metrics, calibrated judges and a pre-registered five-seed replication.</div>
    <ul class="roadmap-list">
      <li>Exact → execution</li>
      <li>Judge validation + human labels</li>
      <li>Tie on function; retention cost</li>
    </ul>
  </div>
</div>
<div class="roadmap-question">
  <b>The question:</b> at a fixed assistant-token budget, does a curated NL→Bash dataset beat a random sample of the same clean pool?
</div>

<!--
Our talk has three parts. In Part 1, I will define the task and the data. In Part 2 we cover supervised fine-tuning. In Part 3 we present the evaluation. The question is whether curation beats a random sample of the same clean pool at a fixed assistant-token budget.
-->

---
layout: section
class: hlc-section
---

<div class="sec-num">01</div>
<div class="kicker">PART 1</div>

# Task &amp; Data

<div class="sec-sub">What the model must do, where it starts, and how the training pool was built.</div>
<div class="sec-rule"></div>

<!--
Let's start with Part 1
-->

---
clicks: 3
---

<div class="kicker">Part 1 · Task</div>

# A command is right only if its result matches

<TerminalDemo :step="$clicks" />

<div class="cite">InterCode-ALFA · execution-based evaluation · 300 hand-verified tasks</div>

<!--
The task we choose is natural language to Bash: the model receives a natural language request and must output a Bash command.
When do we consider a command to be valid?
[click] Multiple commands can be valid for the same request: for example this two commands are equivalent to each other.
[click] Correct syntax is not enough: this du pipeline is valid Bash, but it does not answer the request.
[click] That is why we evaluate by execution.
-->

---
clicks: 2
---

<div class="kicker">Part 1 · Starting point</div>

# We start from the 50B-token checkpoint

<ModelDiagram :step="$clicks" />

<div class="cite">Supplied checkpoint baselines/50b/final_l3_mix.pt · 49,999,872,000 inherited pretraining targets</div>

<!--
For this track we start from the 50B-parameter checkpoint.
[click] We did not change the architecture of the model.
[click] Our new stage is full supervised fine-tuning of those weights, followed by evaluation.
-->

---
clicks: 3
---

<div class="kicker">Part 1 · Data</div>

# A clean training pool from two datasets

<DataFunnel :step="$clicks" />

<div class="cite">Frozen splits · no exact test/train overlap · tests never used for training or selection</div>

<!--
We start from around 48000 raw training rows from the NL2Bash and InterCode-ALFA datasets.
[click] First, we remove rows that overlap or closely match held-out evaluation data, including dev and the frozen tests.
[click] Then we remove duplicate prompt–command pairs that appear in both datasets.
[click] That is our clean pool: 35,661 rows; the final train/test check shows no exact overlap, and the tests are never used for training or selection.
-->

---
---

<div class="kicker">Part 1 · Hypothesis</div>

# The question: curated or control?

<div class="arms-slide">
  <div class="arms-question">
    At the same number of <b>unmasked assistant tokens</b>, does a curated dataset produce a better NL→Bash model than a random sample of the same clean pool?
  </div>
  <div class="arms-grid">
    <div class="arm-big">
      <div class="arm-big-head">
        <div class="arm-big-name">Curated</div>
        <div class="arm-big-count">27,899 examples · 489,884 tokens</div>
      </div>
      <div class="arm-big-sub">Three filters applied together — a bundle, not a single factor</div>
      <ul>
        <li>Valid Bash syntax and no template placeholders</li>
        <li>Prompt/command length within clean-pool p99</li>
        <li>At most 2,000 examples per utility (caps <i>find</i>)</li>
      </ul>
    </div>
    <div class="arm-big control">
      <div class="arm-big-head">
        <div class="arm-big-name">Control</div>
        <div class="arm-big-count">24,777 examples · 489,875 tokens</div>
      </div>
      <div class="arm-big-sub">Random sample of <i>train_clean</i>, matched to the same token budget</div>
      <ul>
        <li>No syntax, placeholder or length curation filters</li>
        <li>Keeps the clean pool's original utility mix</li>
        <li>9 fewer assistant tokens: sampler residual, not imbalance</li>
      </ul>
    </div>
  </div>
  <div class="fixed-strip">
    <span class="tag-mini">held fixed</span>
    <span>same <b>model</b></span>
    <span>· same <b>tokenizer</b> and chat template</span>
    <span>· same <b>optimizer</b> and schedule</span>
    <span>· same <b>seed 1337</b> and RTX 3090</span>
  </div>
</div>

<!--
At the same number of unmasked assistant tokens, does curation beat a random sample of the same clean pool? Curated has 27,899 examples and 489,884 assistant tokens after three filters applied together:
- valid syntax with no placeholders
- lengths within the 99th percentile
- and at most 2,000 examples per utility.
Control has 24,777 examples and 489,875 tokens — a random sample keeping the original utility mix; the 9-token difference is sampler residual, not imbalance. All else is fixed: model, tokenizer, template, optimizer, schedule, seed 1337, and one RTX 3090.
-->

---
layout: section
class: hlc-section
---

<div class="sec-num">02</div>
<div class="kicker">PART 2</div>

# SFT

<div class="sec-sub">One controlled recipe, two token-matched runs, and what changes in the model.</div>
<div class="sec-rule"></div>

<!--
PRESENTER 2 · slides 8–13 · ~3 min

Part 2 is about the fine-tuning stage.
-->

---
clicks: 2
---

<div class="kicker">Part 2 · Training format</div>

# Only the assistant tokens are supervised

<ChatMask :step="$clicks" />

<div class="cite">ChatTemplate · assistant-only shifted loss · exact token-weighted accumulation</div>

<!--
Each training example uses a frozen chat template.
[click] the BOS token, the role delimiters, the request and the padding are masked out so they never enter the loss.
[click] We compute the loss only on assistant tokens, using the standard one-token shift, and normalize by the exact number of supervised tokens. That also defines our budget: every target we count is an assistant token.
-->

---
---

<div class="kicker">Part 2 · Controlled setup</div>

# One recipe, two token-matched runs

<SetupRuns />

<div class="cite">docs/sft/experiment-ledger.md · T1/T2 · identical recipe; only the selected rows differ</div>

<!--
Both arms start from the same pretrained checkpoint, and we do full fine-tuning of all weights. They share the same recipe: one epoch, effective batch size of 32, AdamW for embeddings and norms, Muon for hidden matrices, with the same learning-rate schedule, seed 1337, on a single RTX 3090. They also share the same assistant-token budget: curated has 27,899 examples and 489,884 tokens, control 24,777 examples and 489,875 tokens. Only the selected training rows differ. Because curated examples are shorter, it takes about 12.5 percent more updates for the same token budget — roughly 0.08 versus 0.06 GPU-hours on one RTX 3090.
-->

---
clicks: 3
---

<div class="kicker">Part 2 · Training curves</div>

# Control stays lower on held-out CE

<DevCurves :step="$clicks" />

<div class="cite">Dev assistant CE · T1/T2 curves from experiment-ledger</div>

<!--
We track held-out assistant CE on the dev set; lower is better.
[click] Curated ends at 1.027.
[click] Control ends lower at 0.960, below curated at every matched budget.
[click] The gap is 0.067 nats — but lower dev CE does not represent functional correctness.
-->

---
clicks: 2
---

<div class="kicker">Part 2 · What changed</div>

# SFT works; curation is a tie

<SftSummary :step="$clicks" />

<div class="cite">ALFA embed judge · 300 tasks (299 shared) · five-seed replication</div>

<!--
Now the functional result on the 300-task ALFA test.
[click] Fine-tuning clearly works: the base model barely solves any task, while both SFT arms solve around a quarter — a large gain, with almost no gap between curated and control.
[click] The five-seed replication confirms the tie: the interval includes zero, so there is no functional win for curation.
-->

---
---

<div class="kicker">Part 2 · Retention cost</div>

# Specialization costs retention

<RetentionCost />

<div class="cite">Frozen general-text CE · HellaSwag · ARC-Easy · IFEval (prompt-level strict accuracy)</div>

<!--
Fine-tuning helps on Bash, but it costs general ability in both arms. Frozen general-text loss rises from about 2.8 to 3.62–3.73 — around a 30% increase, a loss increase rather than a percentage of knowledge forgotten. HellaSwag drops by roughly three points, and ARC-Easy by seven to nine points. General instruction following on IFEval does not improve either: both arms stay at the base level.
-->

---
layout: section
class: hlc-section
---

<div class="sec-num">03</div>
<div class="kicker">PART 3</div>

# Evaluation

<div class="sec-sub">A ladder of metrics, calibrated judges and a pre-registered five-seed replication.</div>
<div class="sec-rule"></div>

<!--
PRESENTER 3 · slides 14–20 · ~3 min

Part 3 is the evaluation: metrics, judge validation and replication.
-->

---
clicks: 3
---

<div class="kicker">Part 3 · Metrics</div>

# Different types of evaluation

<MetricLadder :step="$clicks" />

<div class="cite">Metric definitions · ALFA test (300 tasks) · dev assistant CE</div>

<!--
We climb a ladder of five metrics.
[click] Exact match requires the exact gold string; template match ignores arguments.
[click] Syntax only checks parsing, and masked CE measures likelihood, not correctness.
[click] Only icalfa runs the command in Docker against gold. Our functional evidence comes from execution, so we must validate that judge.
-->

---
clicks: 2
---

<div class="kicker">Part 3 · Evaluation validity</div>

# Validate the judge before trusting the score

<JudgeCalibration :step="$clicks" />

<div class="cite">Linux oracle row · blind two-annotator calibration · eval_nl2bash/results/calibration/</div>

<!--
The score comes from an automatic judge, so we validate it first.
[click] Against a Linux oracle, both judges recover 299 of 300 gold commands. Embed accepts 85% of alternative commands versus 65.7% for TF-IDF, with more false positives. Human calibration shows moderate agreement: kappa 0.54 for embed and 0.55 for TF-IDF; embed precision is 58.4%, so about four in ten accepted commands are rejected by humans.
[click] Human estimates are 19.1% curated versus 28.3% control, with wide intervals; the control lead is post-hoc and includes zero. Judges are estimates, not ground truth.
-->

---
clicks: 3
---

<div class="kicker">Part 3 · Seed replication</div>

# Five seeds confirm a tie, not a win

<SeedScatter :step="$clicks" />

<div class="cite">docs/sft/eval/seed_summary.json · five seeds per arm · ALFA embed judge · Welch 95% CI</div>

<!--
We also ran four more seeds per arm under a pre-registered plan.
[click] Seed 1337 was among the best seeds in both arms.
[click] The five-seed means are 25.2% curated and 24.0% control: plus 1.25 points, while seed spread is as large as the effect.
[click] The 95% interval is minus 1.82 to plus 4.32, so it crosses zero. The arms are not distinguishable; excluding seed 1337 confirms the tie.
-->

---
clicks: 3
---

<div class="kicker">Conclusions</div>

# Skill, tie, cost: what we learned

<ConclusionCards :step="$clicks" />

<div class="cite">Seed 1337 and five-seed scopes reported separately · judge scores are estimates</div>

<!--
Three takeaways: skill, tie, cost.
[click] SFT works: from 2.0% for the base to roughly 24–27% across arms and seeds.
[click] Curated versus control is a tie: no significant difference, control has lower cross-entropy, and no support for a curated advantage.
[click] Specialization costs retention: general-text CE rises 29–33%, HellaSwag drops to about 36%, and IFEval does not improve. The upside is format: 96–98% syntax-valid Bash-like outputs.
-->

---
---

<div class="kicker">Next steps</div>

# Where to go next

<div class="steps-grid">
  <div class="steps-card">
    <div class="steps-num">01</div>
    <div class="steps-title">Reasoning before command</div>
    <div class="steps-desc">Generate a short plan before the Bash line; check assumptions before execution.</div>
  </div>
  <div class="steps-card">
    <div class="steps-num">02</div>
    <div class="steps-title">More epochs and more seeds</div>
    <div class="steps-desc">Map the retention–specialization frontier and separate seed from backend noise.</div>
  </div>
</div>

<div class="prelim-note">
  <b>Preliminary pilots:</b> the 2-epoch runs are exploratory only and are not included in the results reported in this talk.
</div>

<div class="cite">Next steps · docs/sft/experiment-ledger.md</div>

<!--
Next steps: reasoning before the command, with a short plan before the Bash line; and more epochs and seeds to map the retention–specialization frontier. The 2-epoch runs are preliminary pilots only.
-->

---
layout: end
class: hlc-end
---

<div class="end-wrap">
  <div class="end-kicker">MINIPLE CHALLENGE · TRACK E — INSTRUCTION TUNING</div>
  <h1>Thank you</h1>
  <div class="end-sub">Questions &amp; discussion</div>
  <div class="end-rule"></div>
  <div class="end-meta">Natural Language to Bash Commands · curated vs control SFT</div>
  <div class="end-authors">Simone Mazzi · Luca Scutigliani · Alessio Marini</div>
  <div class="end-links">Sapienza University of Rome</div>
</div>

<!--
Thank you. Happy to take questions about the control, the judges, or the replication.
-->
