<script setup lang="ts">
/**
 * Judge validation and calibration.
 * step = $clicks:
 *  1 Linux oracle validation matrix
 *  2 blind human calibration (kappa, precision)
 *  3 human-estimated accuracy + takeaway
 */
import { judge } from '../data/report'

withDefaults(defineProps<{ step?: number }>(), { step: 0 })

const o = judge.oracle
const c = judge.calibration
</script>

<template>
  <div class="jc">
    <div class="top">
      <div class="panel oracle" :class="{ show: step >= 1 }">
        <div class="panel-head">
          <div>
            <div class="p-kick">01 · Oracle validation · Linux reference</div>
            <div class="p-title">Can the judge recognize a valid answer?</div>
          </div>
          <span class="p-chip">300 tasks</span>
        </div>

        <div class="matrix">
          <div class="m-row m-head">
            <span class="m-label">Oracle prediction set</span>
            <span>embed</span>
            <span>TF-IDF</span>
          </div>
          <div class="m-row">
            <span class="m-label">gold <small>sanity check</small></span>
            <span class="m-val">{{ o.gold.embed }}</span>
            <span class="m-val">{{ o.gold.tfidf }}</span>
          </div>
          <div class="m-row">
            <span class="m-label">bash2 <small>different correct command</small></span>
            <span class="m-val">{{ o.alt.embed }} <em>{{ o.alt.embedLabel }}</em></span>
            <span class="m-val">{{ o.alt.tfidf }} <em>{{ o.alt.tfidfLabel }}</em></span>
          </div>
          <div class="m-row">
            <span class="m-label">rotated <small>correct command, wrong task</small></span>
            <span class="m-val">{{ o.rotated.embed }} <em>{{ o.rotated.embedLabel }}</em></span>
            <span class="m-val">{{ o.rotated.tfidf }} <em>{{ o.rotated.tfidfLabel }}</em></span>
          </div>
        </div>

        <div class="micro-note">
          <b>embed</b> accepts more valid alternatives — and more false positives. <b>TF-IDF</b> is conservative.
        </div>
      </div>

      <div class="panel human" :class="{ show: step >= 2 }">
        <div class="panel-head">
          <div>
            <div class="p-kick">02 · Blind human calibration</div>
            <div class="p-title">Do the judges agree with people?</div>
          </div>
          <span class="p-chip">100 units · 2 annotators</span>
        </div>

        <div class="cal-grid">
          <div class="cal-card">
            <span class="cal-k">Cohen's κ · embed</span>
            <b>{{ c.kappaEmbedLabel }}</b>
            <small>moderate agreement</small>
          </div>
          <div class="cal-card">
            <span class="cal-k">Cohen's κ · TF-IDF</span>
            <b>{{ c.kappaTfidfLabel }}</b>
            <small>moderate agreement</small>
          </div>
          <div class="cal-card hot">
            <span class="cal-k">embed precision</span>
            <b>{{ c.precisionEmbedLabel }}</b>
            <small>~4 in 10 commands it accepts are rejected by humans</small>
          </div>
        </div>

        <div class="micro-note">
          Stratified sample; blinded to model and judge. Annotators agreed on 89/100 units (κ 0.675); 11 disagreements were adjudicated jointly.
        </div>
      </div>
    </div>

    <div class="estimate" :class="{ show: step >= 3 }">
      <div class="est-head">
        <span class="est-kick">03 · Human-estimated accuracy · ALFA test</span>
        <span class="posthoc">post-hoc · wide intervals</span>
      </div>
      <div class="est-body">
        <div class="est-arm curated">
          <span class="arm-k">Curated</span>
          <div class="arm-line">
            <b>{{ c.humanEstimateCurated.toFixed(1) }}%</b>
            <span class="ci">95% CI {{ c.humanCiCurated }}</span>
          </div>
          <small>embed judge: {{ c.judgeCurated.toFixed(1) }}% — over-credits curated</small>
        </div>
        <div class="est-vs">vs</div>
        <div class="est-arm control">
          <span class="arm-k">Control</span>
          <div class="arm-line">
            <b>{{ c.humanEstimateControl.toFixed(1) }}%</b>
            <span class="ci">95% CI {{ c.humanCiControl }}</span>
          </div>
          <small>embed judge: {{ c.judgeControl.toFixed(1) }}%</small>
        </div>
        <div class="takeaway">
          <b>Judges are estimates, not ground truth.</b>
          <small>+{{ c.humanDiff.toFixed(1) }} pp point lead for control is fragile: its post-hoc interval reaches zero, and each annotator alone leaves zero inside the CI. No support for a curated advantage.</small>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.jc {
  margin-top: 4px;
  display: flex;
  flex-direction: column;
  gap: 9px;
}
.top {
  display: grid;
  grid-template-columns: 1.06fr .94fr;
  gap: 11px;
  align-items: stretch;
}
.panel, .estimate {
  border: 1px solid var(--deck-border);
  border-radius: 9px;
  background: var(--deck-card);
  padding: 10px 11px;
  min-width: 0;
  opacity: .18;
  transform: translateY(4px);
  transition: opacity .35s ease, transform .35s ease;
}
.panel.show, .estimate.show { opacity: 1; transform: none; }
.panel { display: flex; flex-direction: column; gap: 7px; }
.panel-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 8px;
}
.p-kick {
  font-family: var(--deck-mono);
  font-size: 7.5px;
  text-transform: uppercase;
  letter-spacing: .055em;
  color: var(--deck-muted);
  font-weight: 700;
}
.p-title {
  font-size: 14px;
  font-weight: 800;
  line-height: 1.15;
  color: var(--deck-fg);
  margin-top: 2px;
}
.p-chip {
  font-family: var(--deck-mono);
  font-size: 7.5px;
  color: var(--deck-muted);
  border: 1px solid var(--deck-border);
  border-radius: 4px;
  padding: 2px 5px;
  white-space: nowrap;
}
.matrix {
  border: 1px solid var(--deck-border);
  border-radius: 6px;
  background: var(--deck-bg);
  overflow: hidden;
}
.m-row {
  display: grid;
  grid-template-columns: 1.4fr 1fr 1fr;
  align-items: center;
  gap: 6px;
  padding: 4px 7px;
  border-top: 1px solid var(--deck-border);
  font-size: 9px;
  color: var(--deck-fg);
}
.m-row:first-child { border-top: none; }
.m-head {
  background: var(--deck-card);
  font-family: var(--deck-mono);
  font-size: 7.5px;
  font-weight: 700;
  color: var(--deck-muted);
  text-transform: uppercase;
  letter-spacing: .04em;
}
.m-label { font-weight: 700; }
.m-label small {
  display: block;
  font-weight: 400;
  font-size: 7.5px;
  color: var(--deck-muted);
  line-height: 1.2;
}
.m-val {
  font-family: var(--deck-mono);
  font-size: 9px;
  color: var(--deck-fg);
  white-space: nowrap;
}
.m-val em {
  font-style: normal;
  color: var(--deck-muted);
  font-size: 8px;
}
.micro-note {
  font-size: 8.5px;
  line-height: 1.35;
  color: var(--deck-muted);
}
.micro-note b { color: var(--deck-fg); }
.cal-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 7px;
}
.cal-card {
  border: 1px solid var(--deck-border);
  border-top: 2px solid var(--deck-accent);
  border-radius: 6px;
  background: var(--deck-bg);
  padding: 7px 8px;
  display: flex;
  flex-direction: column;
  gap: 1px;
}
.cal-card.hot {
  grid-column: 1 / -1;
  border-top-color: var(--deck-bad);
}
.cal-k {
  font-family: var(--deck-mono);
  font-size: 7.5px;
  text-transform: uppercase;
  letter-spacing: .04em;
  color: var(--deck-muted);
}
.cal-card b {
  font-family: var(--deck-mono);
  font-size: 20px;
  line-height: 1.1;
  color: var(--deck-fg);
}
.cal-card.hot b { color: var(--deck-bad); }
.cal-card small { font-size: 8px; line-height: 1.3; color: var(--deck-muted); }
.estimate {
  border-left: 3px solid var(--deck-accent);
  padding: 9px 11px;
}
.est-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 6px;
}
.est-kick {
  font-family: var(--deck-mono);
  font-size: 7.5px;
  text-transform: uppercase;
  letter-spacing: .055em;
  color: var(--deck-accent);
  font-weight: 700;
}
.posthoc {
  font-family: var(--deck-mono);
  font-size: 7.5px;
  text-transform: uppercase;
  letter-spacing: .04em;
  color: var(--deck-bad);
  border: 1px solid currentColor;
  border-radius: 3px;
  padding: 1px 5px;
  white-space: nowrap;
}
.est-body {
  display: grid;
  grid-template-columns: 1fr 24px 1fr 1.45fr;
  gap: 7px;
  align-items: stretch;
}
.est-arm {
  border: 1px solid var(--deck-border);
  border-left: 3px solid var(--deck-accent);
  border-radius: 6px;
  background: var(--deck-bg);
  padding: 6px 8px;
}
.est-arm.control { border-left-color: var(--deck-control); }
.arm-k {
  font-size: 9px;
  font-weight: 800;
  color: var(--deck-fg);
  display: block;
}
.arm-line { display: flex; align-items: baseline; gap: 6px; flex-wrap: wrap; }
.arm-line b {
  font-family: var(--deck-mono);
  font-size: 17px;
  line-height: 1.15;
  color: var(--deck-fg);
}
.est-arm.control .arm-line b { color: var(--deck-control); }
.ci {
  font-family: var(--deck-mono);
  font-size: 7.5px;
  color: var(--deck-muted);
}
.est-arm small {
  display: block;
  font-size: 8px;
  color: var(--deck-muted);
  line-height: 1.3;
  margin-top: 1px;
}
.est-vs {
  display: flex;
  align-items: center;
  justify-content: center;
  font-family: var(--deck-mono);
  font-size: 9px;
  color: var(--deck-muted);
}
.takeaway {
  border: 1px solid var(--deck-accent);
  border-left: 3px solid var(--deck-accent);
  border-radius: 6px;
  background: var(--deck-card-strong);
  padding: 6px 8px;
  display: flex;
  flex-direction: column;
  justify-content: center;
}
.takeaway b {
  font-size: 10px;
  color: var(--deck-fg);
  line-height: 1.25;
}
.takeaway small {
  font-size: 8px;
  color: var(--deck-muted);
  line-height: 1.35;
  margin-top: 2px;
}
@media (prefers-reduced-motion: reduce) {
  .panel, .estimate { transition: none !important; }
}
</style>
