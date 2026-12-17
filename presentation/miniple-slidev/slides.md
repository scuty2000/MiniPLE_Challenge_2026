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

# One question, three acts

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

# We start from a 50B-token base model

<ModelDiagram :step="$clicks" />

<div class="cite">Supplied checkpoint baselines/50b/final_l3_mix.pt · 49,999,872,000 inherited pretraining targets</div>

<!--
For this track we start from the 50B-parameter checkpoint.
[click] We did not change the architecture of the model.
[click] Our new stage is full supervised fine-tuning of those weights, followed by evaluation.
-->

---
clicks: 4
---

<div class="kicker">Part 1 · Data</div>

# A hashed, clean pool feeds both arms

<DataFunnel :step="$clicks" />

<div class="cite">Frozen splits · dev/test never used for training or checkpoint selection</div>

<!--
We start from around 48000 raw training rows from the NL2Bash and InterCode-ALFA datasets.
[click] First, the rows related to the retired evaluation split or near copies are removed,
[click] then we do a decontamination stage against both frozen tests,
[click] and finally we de-duplicate the normalized prompt–command pairs across both sources.
[click] That is our clean pool.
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
      <div class="arm-big-sub">Four filters applied together — a bundle, not a single factor</div>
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
At the same number of unmasked assistant tokens, does curation beat a random sample of the same clean pool? Curated has 27,899 examples and 489,884 assistant tokens after four filters applied together:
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
PRESENTER 2 · slides 8–12 · ~3 min

Thank you. Part 2 is the fine-tuning stage: how we train, and what changes in the model.
-->

---
clicks: 3
---

<div class="kicker">Part 2 · Training format</div>

# Only the assistant tokens are supervised

<ChatMask :step="$clicks" />

<div class="cite">ChatTemplate · assistant-only shifted loss · exact token-weighted accumulation</div>

<!--
Each example uses a frozen chat template.
[click] BOS, role delimiters, the request and padding are masked out: their labels are minus one, so they never enter the loss.
[click] Only the command and the closing assistant-end token are supervised; the loss is shifted by one position and weighted by token count.
[click] Both arms share one recipe: one epoch, batch 32, AdamW 1e-4 and Muon 2e-4, BF16 on one RTX 3090 — about 0.06 to 0.08 GPU-hours per run.
-->

---
---

<div class="kicker">Part 2 · Controlled setup</div>

# One recipe, two runs, matched tokens

<div class="arms-slide">
  <div class="arms-grid">
    <div class="arm-big">
      <div class="arm-big-head">
        <div class="arm-big-name">Curated</div>
        <div class="arm-big-count">872 unique updates · 0.0793 GPU-h</div>
      </div>
      <div class="arm-big-sub">892 executed updates including a documented 20-update restart replay</div>
      <ul>
        <li>27,899 examples · 489,884 assistant tokens · one epoch</li>
        <li>More, shorter examples → 97 more unique updates for the same token budget</li>
        <li>Active compute ≈ 285 s on one RTX 3090</li>
      </ul>
    </div>
    <div class="arm-big control">
      <div class="arm-big-head">
        <div class="arm-big-name">Control</div>
        <div class="arm-big-count">775 updates · 0.0614 GPU-h</div>
      </div>
      <div class="arm-big-sub">No restart · no replay</div>
      <ul>
        <li>24,777 examples · 489,875 assistant tokens · one epoch</li>
        <li>Fewer, longer examples → 775 updates at the same assistant tokens</li>
        <li>Active compute ≈ 221 s on one RTX 3090</li>
      </ul>
    </div>
  </div>
  <div class="fixed-strip">
    <span class="tag-mini">shared recipe</span>
    <span>1 epoch · no packing</span>
    <span>· batch 32 (micro 8 × accum 4)</span>
    <span>· AdamW 1e-4 / Muon 2e-4</span>
    <span>· warmup 50 + linear decay</span>
    <span>· BF16 · max seq 2048</span>
    <span>· seed 1337 · RTX 3090</span>
  </div>
  <div class="roadmap-question">
    <b>Budget is assistant tokens, not wall-clock:</b> curated has 3,122 more examples and 12.5% more unique updates, so its compute cost is reported rather than hidden. The 20 replayed updates add 27,165 input tokens (+2.29%) and 11,069 assistant targets (+2.26%).
  </div>
</div>

<div class="cite">docs/sft/experiment-ledger.md · T1/T2 · active compute only; restart downtime excluded</div>

<!--
Only the selected rows differ. Curated runs 872 unique updates and 0.0793 GPU-hours; control 775 updates and 0.0614. Curated's examples are shorter, so it needs 12.5 percent more updates for the same assistant-token budget — compute we report openly. One interruption replayed 20 updates, adding 27,165 input tokens and 11,069 assistant targets, all counted in exposures. Everything else is fixed: one epoch, no packing, batch 32, warmup plus linear decay, seed 1337.
-->

---
clicks: 3
---

<div class="kicker">Part 2 · Training curves</div>

# Control stays lower on held-out CE

<DevCurves :step="$clicks" />

<div class="cite">Dev assistant CE · T1/T2 curves from experiment-ledger</div>

<!--
We track held-out assistant CE on dev; lower is better.
[click] Curated ends at 1.027 after 872 updates.
[click] Control ends lower at 0.960 and stays below curated at every matched budget.
[click] The gap is 0.067 nats in control's favour — but lower dev CE is not functional correctness; that needs the execution judge.
-->

---
clicks: 3
---

<div class="kicker">Part 2 · What changed</div>

# SFT works; curation is a tie

<SftSummary :step="$clicks" />

<div class="cite">ALFA embed judge · 300 tasks (299 shared) · five-seed replication · frozen L2 CE &amp; HellaSwag</div>

<!--
Now functional accuracy on the 300-task ALFA test.
[click] On seed 1337, base is 2.0%, curated 27.0%, control 26.4% — a large SFT gain, but only 0.6 points between arms, one task out of 299.
[click] The pre-registered five-seed means are 25.2% curated and 24.0% control: plus 1.25 points, 95% interval minus 1.82 to plus 4.32, which includes zero. A tie; seed 1337 was the best or second-best seed in both arms.
[click] Specialization costs retention: frozen general-text CE rises from 2.80 to 3.62–3.73, a 29–33% increase, and HellaSwag falls from 39.1% to about 36%.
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
PRESENTER 3 · slides 13–19 · ~3 min

Part 3 is the evaluation: metrics, judge validation and replication.
-->

---
clicks: 3
---

<div class="kicker">Part 3 · Metrics</div>

# Climb from string match to execution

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
  <b>Preliminary pilots:</b> the 2-epoch runs under <span class="mono">runs/</span> are exploratory only and are not included in the results reported in this talk.
</div>

<div class="cite">Next steps · docs/sft/experiment-ledger.md</div>

<!--
Next steps: reasoning before the command, with a short plan before the Bash line; and more epochs and seeds to map the retention–specialization frontier. The 2-epoch runs under runs/ are preliminary pilots only.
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
