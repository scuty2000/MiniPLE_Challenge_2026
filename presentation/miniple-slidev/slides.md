---
theme: default
title: MiniPLE Project — Natural Language to Bash Commands
colorSchema: auto
transition: fade
hlcFooter: MiniPLE · Track E — NL→Bash SFT
layout: cover
class: hlc-cover text-left
---

<img :src="'./hlc-logo-full.png'" class="c-hlc" alt="HLC Lab">
<img :src="'./sapienza-logo.png'" class="c-sap" alt="Sapienza Università di Roma">
<img :src="'./hlc-stripes.png'" class="c-stripes" alt="">

<div class="c-text">
  <div class="c-kick">MINIPLE CHALLENGE · TRACK E — INSTRUCTION TUNING</div>
  <h1>MiniPLE Project</h1>
</div>
<div class="c-place">Natural Language to Bash Commands</div>
<div class="c-author">Simone Mazzi · Luca Scutigliani · Alessio Marini</div>
<div class="c-contrib">Sapienza University of Rome · HLC Lab · December 2026</div>

<!--
Opening: we turn the supplied 50B-token MiniPLE checkpoint into a natural-language-to-Bash assistant and ask whether a curated training recipe beats a token-matched random control.
The talk is in three parts: task and data, SFT, evaluation.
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
    <div class="roadmap-desc">A ladder of five metrics, calibrated judges, five-seed replication, factorial analysis and IFEval.</div>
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
Roadmap. The talk follows the experiment: first the task and the data, then the fine-tuning stage, then the evidence and its limits.
The whole project answers one narrow, testable question; everything else is the control that makes that answer interpretable.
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
Part 1 introduces the task, the starting checkpoint, the hypothesis and the data pipeline.
-->

---
clicks: 3
---

<div class="kicker">Part 1 · Task</div>

# A command is right only if its result matches

<TerminalDemo :step="$clicks" />

<div class="cite">InterCode-ALFA · execution-based evaluation · 300 hand-verified tasks</div>

<!--
Start from the concrete task: translate an English request into a Bash command.
[click] Multiple commands can be valid for the same request: find and the ls/awk pipeline produce the same result.
[click] Correct syntax is not enough: the du pipeline looks plausible and is valid Bash, but it does not answer the request.
[click] InterCode-ALFA executes each command in a Docker container and compares filesystem state and output with the reference. That is why functionality is measured by execution, not only by string match.
-->

---
clicks: 2
---

<div class="kicker">Part 1 · Starting point</div>

# We start from a 50B-token base model

<ModelDiagram :step="$clicks" />

<div class="cite">Supplied checkpoint baselines/50b/final_l3_mix.pt · 49,999,872,000 inherited pretraining targets</div>

<!--
We inherit the supplied 50B-token checkpoint rather than training from random initialization.
[click] It is the same 146,496,016-parameter MiniPLE architecture: 18 layers, 2,048-token context, pre-trained on 49,999,872,000 tokens.
[click] Our new stage is full supervised fine-tuning of those weights, followed by evaluation. The inherited pretraining budget is reported separately from the roughly 0.49M assistant targets in SFT.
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
This is the pre-specified comparison. The treatment changes four filters at once, so it tests a curation bundle, not an isolated filter.
Curated has 3,122 more examples because its responses are shorter on average; the budget is matched on assistant tokens, not examples.
Everything else is held fixed: base checkpoint, tokenizer, template, optimizer, schedule, seed and hardware.
-->

---
clicks: 5
---

<div class="kicker">Part 1 · Data</div>

# A hashed, clean pool feeds both arms

<DataFunnel :step="$clicks" />

<div class="cite">Frozen splits · docs/sft/report.md Tables III–IV · dev/test never used for training or checkpoint selection</div>

<!--
Both arms start from exactly the same cleaned pool.
[click] Remove 6,894 rows tied to the retired evaluation split or near copies of it: 41,835 remain.
[click] Remove 1,449 rows from strict decontamination against both frozen tests: 40,386 remain.
[click] Remove 4,725 duplicate normalized pairs across NL2Bash and InterCode-ALFA: 35,661 rows remain in the clean pool.
[click] The clean, hashed pool has 35,661 rows. Every split has a recorded SHA256.
[click] Curated selects 27,899 examples (489,884 assistant tokens); control samples 24,777 examples (489,875 tokens) from the same pool. The difference is the selection recipe itself.
-->

---
clicks: 3
---

<div class="kicker">Part 1 · Training format</div>

# Only the assistant tokens are supervised

<ChatMask :step="$clicks" />

<div class="cite">ChatTemplate · assistant-only shifted loss · exact token-weighted accumulation</div>

<!--
The model sees a single-turn chat template with frozen special tokens.
[click] BOS, user/assistant role tokens, the request and padding are masked out: their labels are -1 and they never enter the loss.
[click] Only the command tokens and the closing <|assistant_end|> token are supervised; the loss is shifted by one position and token-weighted across microbatches.
[click] Both arms use one epoch, effective batch 32, AdamW 1e-4 for embeddings/norms and Muon 2e-4 for hidden matrices, BF16 on one RTX 3090. A full run costs about 0.06–0.08 GPU-hours.
-->
