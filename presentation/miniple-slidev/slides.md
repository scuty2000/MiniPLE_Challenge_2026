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
Part 2 covers the supervised fine-tuning stage: the controlled training setup, the dev curves, and the trade-off between a new skill and retained capability.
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
Both arms use the identical optimizer, schedule, batch geometry, tokenizer, template, seed and single RTX 3090. Only the selected training rows differ.
Curated needs 872 unique updates versus 775 for control because its 27,899 examples are shorter on average while the assistant-token budget is matched; active compute is 0.0793 versus 0.0614 GPU-hours, which is disclosed rather than presented as a speed result.
The curated run was interrupted after step 620 but had saved step 600; resuming replayed 20 updates (640 examples, 27,165 input tokens, 11,069 assistant targets). The canonical checkpoint is step 872; all 892 executed updates are counted in exposures and compute.
-->

---
clicks: 3
---

<div class="kicker">Part 2 · Training curves</div>

# Control stays lower on held-out CE

<DevCurves :step="$clicks" />

<div class="cite">Dev assistant CE · docs/sft/report.md · T1/T2 curves from experiment-ledger</div>

<!--
We track held-out assistant cross-entropy on dev throughout SFT: lower is better, and the x-axis counts assistant tokens seen. This ranks likelihoods of the fixed dev set; it is not functional accuracy.
[click] Curated drops steeply and ends at 1.027 dev CE after 872 updates.
[click] Control ends lower at 0.960 dev CE after 775 updates; it sits below curated at every matched budget.
[click] The final gap is 0.067 nats in control's favour. Remember: lower dev CE does not settle NL→Bash correctness, where the functional comparison is a tie.
-->

---
clicks: 3
---

<div class="kicker">Part 2 · What changed</div>

# SFT works; curation is a tie

<SftSummary :step="$clicks" />

<div class="cite">ALFA embed judge · 300 tasks (299 shared) · five-seed replication · frozen L2 CE &amp; HellaSwag · docs/sft/report.md</div>

<!--
Now the functional question: how often does a command pass the automatic judge on the 300-task ALFA test?
[click] On seed 1337, Base is 2.0% (6/300), Curated 27.0% (81/300), Control 26.4% (79/299). SFT is a large gain over the base checkpoint; the seed-1337 curated-control difference is only 0.6 pp (81/300 vs 79/299; 80 vs 79 on the 299 shared tasks, a one-task gap).
[click] The pre-registered five-seed replication gives Curated 25.2% (sd 1.30) and Control 24.0% (sd 2.49): difference +1.25 pp, 95% CI [−1.82, +4.32], which includes zero. This is a tie; seed 1337 was the best or second-best seed in both arms.
[click] The retention check shows the cost of specialization in both arms: frozen general-text CE rises from 2.80 to 3.73 curated (+33.4%) and 3.62 control (+29.3%), which is a CE increase of +29–33%, not a percentage of knowledge forgotten. HellaSwag falls from 39.1% to 35.7% and 35.9% (about 3.2–3.4 pp). The same direction appears on ARC-Easy and the frozen L2 loss.
-->

---
layout: section
class: hlc-section
---

<div class="sec-num">03</div>
<div class="kicker">PART 3</div>

# Evaluation

<div class="sec-sub">A ladder of metrics, calibrated judges, seed replication, factorial analysis and IFEval.</div>
<div class="sec-rule"></div>

<!--
Part 3 turns from training to evidence: what we measure, how far the judges can be trusted, whether the result replicates across seeds, what the factorial shows, and what happened outside Bash.
-->

---
clicks: 5
---

<div class="kicker">Part 3 · Metrics</div>

# Climb from string match to execution

<MetricLadder :step="$clicks" />

<div class="cite">docs/sft/report.md · metric definitions and limits · ALFA test (300 tasks) · dev assistant CE</div>

<!--
The evaluation uses a ladder of metrics, each answering a narrower or weaker question than it may appear.
[click] Exact match checks string equality with the gold command; it is very strict and misses correct commands written differently.
[click] Template match compares the bashlint syntactic tree while ignoring arguments; it still accepts wrong arguments, and 51/300 gold commands use utilities outside the grammar.
[click] Syntax checks whether Bash can parse the command; high validity shows the output format was learned, not that the command is semantically right.
[click] Masked CE is held-out assistant-token loss; control has lower dev CE, yet the functional comparison is a tie, so likelihood is not correctness.
[click] icalfa runs the command in Docker and compares filesystem state and output with gold. It is the rung that checks behaviour, but it is still a noisy judge — which is why we validate it next. The ladder verdict is static match → execution judge.
-->

---
clicks: 3
---

<div class="kicker">Part 3 · Evaluation validity</div>

# Validate the judge before trusting the score

<JudgeCalibration :step="$clicks" />

<div class="cite">Linux oracle row · blind two-annotator calibration · eval_nl2bash/results/calibration/ · docs/sft/report.md</div>

<!--
The functional score comes from an automatic judge, so the judge itself has to be validated before we trust the comparison.
[click] Oracle predictions built from the hand-verified test: gold gives 299/300 for both judges; bash2 gives a different correct command and embed accepts 255/300 (85.0%) versus 197/300 (65.7%) for TF-IDF; rotated gives a correct command for another task, where embed produces 10/300 false positives (3.3%) versus 2/300 (0.7%). Embed is more generous in both directions; TF-IDF is conservative.
[click] Blind human calibration on 100 stratified predictions with two annotators: Cohen's κ is 0.54 for embed and 0.55 for TF-IDF — only moderate agreement. Embed precision is 58.4%, meaning about four in ten commands it accepts are rejected by humans. The annotators themselves agreed on 89/100 units (κ 0.675) and adjudicated 11 disagreements jointly.
[click] Post-stratified human-estimated accuracy: curated 19.1% [11.0, 27.4] versus control 28.3% [19.0, 39.3]. Embed over-credits curated (27.0% judge vs 19.1% human). The +9.2 pp point estimate for control is post-hoc, its interval reaches zero, and per-annotator differences include zero; it is not evidence that control is better. The takeaway: judges are estimates, not ground truth, and the human labels give no support for a curated advantage.
-->

---
clicks: 3
---

<div class="kicker">Part 3 · Seed replication</div>

# Five seeds confirm a tie, not a win

<SeedScatter :step="$clicks" />

<div class="cite">docs/sft/eval/seed_summary.json · five seeds per arm · ALFA embed judge · Welch 95% CI</div>

<!--
To check whether seed 1337 was a fluke, four more seeds per arm were run under a pre-registered replication plan, all evaluated the same way.
[click] Each point is one seed's ALFA embed-judge pass rate: curated 27.0, 26.0, 23.7, 24.7, 24.7; control 26.4, 20.0, 23.7, 24.0, 25.7. Seed 1337 was fixed by the protocol and was the best or second-best seed in both arms — about 1.8 and 2.5 pp above its own five-seed mean — so it is not a neutral single draw even though it was not selected.
[click] The five-seed means are 25.20% (sd 1.30) for curated and 23.95% (sd 2.49) for control: a +1.25 pp difference. Seed-to-seed spread (control range 20.0–26.4%) is as large as the effect the single-seed comparison tried to resolve.
[click] The pre-registered Welch 95% CI is [−1.82, +4.32] with p = 0.36; the interval crosses the zero line. Under the pre-registered rule the two arms are not distinguishable: the data exclude a curated advantage larger than about 4.3 pp and a control advantage larger than about 1.8 pp. A sensitivity check excluding seed 1337 (the eight new runs used FlashAttention + Liger instead of SDPA + chunked CE) gives +1.42 pp [−2.18, +5.01] — same conclusion.
-->

---
clicks: 3
---

<div class="kicker">Part 3 · Factorial analysis</div>

# The curation bundle is not one mechanism

<FactorialMatrix :step="$clicks" />

<div class="cite">docs/sft/report.md (Table XXII) · docs/sft/eval/proxy_rescore.json · post-hoc 2×2 factorial · one seed</div>

<!--
A post-hoc 2×2 factorial asks which part of the curation bundle does the work. It is one seed, not pre-registered, and it should be read as mechanism evidence rather than a new confirmatory test.
[click] Labels reveal the four arms: quality filters off/on as rows, utility cap off/on as columns — Control, Cap-only, Quality-only, Curated.
[click] Values: on embed / ALFA CE, Control is 26.4% / 0.9026; Cap-only 24.0% / 0.9336; Quality-only 24.0% / 0.8874; Curated 27.0% / 0.9407. Both single components are below control on the primary embed judge; quality-only has the best ALFA CE but tied-lowest embed; curated has the best embed but worst ALFA CE. The combination is best on embed but not significantly above control (80 vs 79 shared tasks, p = 1.0).
[click] Interactions: embed +5.4 pp [−2.3, +13.0] includes zero; TF-IDF +9.7 pp [+3.1, +16.6] excludes zero; ALFA CE +0.0250 nats [+0.0046, +0.0459] excludes zero. Verdict: the combination recovers ALFA function relative to its components — a synergy on function — but it is not a win over control, and it is post-hoc on one seed.
-->

---
clicks: 2
---

<div class="kicker">Part 3 · General instruction following</div>

# A Bash specialist, not a general assistant

<IfEvalChart :step="$clicks" />

<div class="cite">IFEval · 541 prompts · prompt-level strict accuracy · docs/sft/report.md</div>

<!--
Does the NL→Bash SFT also make the model better at general instructions? IFEval tests 541 prompts that ask for things well outside Bash.
[click] Prompt-level strict accuracy: Base 13.5%, Curated 13.0%, Control 13.3%. Neither SFT arm beats the base model; both are slightly below it.
[click] The echo floor — trivially echoing the prompt's instructions — scores 25.0%, far above all three models. The reason is behavioural: the base model rarely stops (481/541 generations run to the 1,280-token limit) and satisfies some instructions by chance; the SFT checkpoints answer 540–541 of 541 prompts with one line, usually a command name, even for “write an email”. Fine-tuning and the training prefix “Write a bash command for:” are confounded, so this protocol cannot separate their contributions. The verdict is Bash specialist, not general instruction follower.
-->

---
clicks: 3
---

<div class="kicker">Conclusions</div>

# Skill, tie, cost: what we learned

<ConclusionCards :step="$clicks" />

<div class="cite">docs/sft/report.md · seed 1337 and five-seed scopes reported separately · judge scores are estimates</div>

<!--
Three takeaways, in order of the question we asked: skill, tie, cost.
[click] SFT works on NL→Bash. Against the 50B base model at 2.0% on the ALFA embed judge, fine-tuning lifts functional pass rates into the ~24–27% range across arms and seeds: seed 1337 reaches 27.0% curated / 26.4% control, and the five-seed means are 25.2% curated / 24.0% control. Report both scopes and remember the judge is an estimate.
[click] The core comparison is a tie: curated versus control shows no significant functional difference. Seed 1337 is +0.6 pp (81/300 vs 79/299; 80 vs 79 on the 299 shared tasks); the pre-registered five-seed difference is +1.25 pp with 95% CI [−1.82, +4.32], which crosses zero. Control keeps lower dev, ALFA and L2 cross-entropy. There is no support for a curated advantage; the result is negative/inconclusive for the pre-specified bundle, and the post-hoc factorial is mechanism evidence rather than a win.
[click] Specialization costs retention in both arms: frozen general-text CE rises from 2.80 to 3.62–3.73 (+29–33%), HellaSwag falls from 39.1% to ~36%, and IFEval does not improve. The upside is format: ~96–98% syntax-valid Bash-like outputs. That trade-off, with calibrated uncertainty, is the honest summary.
-->

---
---

<div class="kicker">Limits &amp; next steps</div>

# What remains open

<div class="limits-grid">
  <div class="col-panel">
    <div class="col-head">
      <div class="col-title">Limits of this evidence</div>
      <span class="col-tag">honest scope</span>
    </div>
    <ul class="col-list">
      <li>
        <span class="num">01</span>
        <div>
          <b>Public tests; lexical-only decontamination</b>
          <small>ALFA and NL2Bash tests are public. Cleaning is lexical only; audit-clean sensitivity checks reduce this risk but do not eliminate semantic near duplicates.</small>
        </div>
      </li>
      <li>
        <span class="num">02</span>
        <div>
          <b>Judges agree only moderately with humans</b>
          <small>Cohen’s κ 0.54 / 0.55; embed precision 58.4%. Functional accuracies are judge scores, not measured ground truth.</small>
        </div>
      </li>
      <li>
        <span class="num">03</span>
        <div>
          <b>Factorial is post-hoc and one seed</b>
          <small>Mechanism evidence for quality × cap, not a confirmatory comparison or a claim that curation is harmful.</small>
        </div>
      </li>
      <li>
        <span class="num">04</span>
        <div>
          <b>IFEval confounds prefix and fine-tuning</b>
          <small>“Write a bash command for:” is part of the prompt, so command-like answers cannot be attributed to fine-tuning alone.</small>
        </div>
      </li>
    </ul>
  </div>

  <div class="col-panel">
    <div class="col-head">
      <div class="col-title">Where to go next</div>
      <span class="col-tag accent">next steps</span>
    </div>
    <ul class="col-list">
      <li>
        <span class="num">01</span>
        <div>
          <b>Reasoning before command</b>
          <small>Generate a short plan before the Bash line; check assumptions before execution.</small>
        </div>
      </li>
      <li>
        <span class="num">02</span>
        <div>
          <b>More epochs and more seeds</b>
          <small>Map the retention–specialization frontier and separate seed from backend noise.</small>
        </div>
      </li>
      <li>
        <span class="num">03</span>
        <div>
          <b>Learned reranker</b>
          <small>Rank candidate commands with execution-grounded signals or a calibrated verifier instead of single-pass decoding.</small>
        </div>
      </li>
      <li>
        <span class="num">04</span>
        <div>
          <b>Semantic decontamination + stronger judges</b>
          <small>Search paraphrase-level leakage; combine execution with human-calibrated rubrics.</small>
        </div>
      </li>
    </ul>
  </div>
</div>

<div class="prelim-note">
  <b>Preliminary pilots:</b> the 2-epoch runs in <span class="mono">runs/</span> are exploratory only and are not part of the final evidence — label them as pilots, not results.
</div>

<div class="cite">docs/sft/report.md · Limits and future work · docs/sft/experiment-ledger.md</div>

<!--
State the limits plainly before anyone asks. The tests are public and decontamination is lexical only, so semantic near neighbours can survive; we report audit-clean sensitivity checks rather than claiming perfect separation. The automatic judges agree only moderately with humans, so every functional accuracy is an estimate. The 2×2 factorial is post-hoc on one seed — mechanism evidence, not a confirmatory win. IFEval is confounded by the training prefix and the fine-tuning.
Next steps follow from those limits: reasoning-before-command, more epochs and seeds to map the retention–specialization trade-off, a learned reranker over candidate commands, and semantic decontamination with stronger calibrated judges. Important for the record: the 2-epoch runs already present under runs/ are preliminary pilots only; do not report them as final results.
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
  <div class="end-links">Sapienza University of Rome · HLC Lab · docs/sft/report.md</div>
</div>
<img :src="'./hlc-stripes.png'" class="end-stripes" alt="">

<!--
Close by pointing the audience to docs/sft/report.md, the experiment ledger and the reproducible pipeline. Invite questions about the control, the calibrated judges, the seed replication and the limits — those are the parts that make the negative/inconclusive result credible.
-->
