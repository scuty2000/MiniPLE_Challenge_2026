<script setup lang="ts">
/**
 * IFEval prompt-level strict accuracy.
 * step = $clicks:
 *  1 bars for base, curated, control
 *  2 echo floor at 25.0% and verdict
 */
import { ifeval } from '../data/report'

withDefaults(defineProps<{ step?: number }>(), { step: 0 })

const W = 580
const H = 258
const padL = 44
const padR = 18
const padT = 16
const padB = 36
const yMax = 30
const yTicks = [0, 10, 20, 30]
const slot = (W - padL - padR) / 3
const barW = 58

const y = (v: number) => padT + ((yMax - v) / yMax) * (H - padT - padB)
const baseY = y(0)
const cx = (i: number) => padL + (i + 0.5) * slot

const bars = [
  { id: 'base', label: 'Base', value: ifeval.base, raw: ifeval.raw.base },
  { id: 'curated', label: 'Curated', value: ifeval.curated, raw: ifeval.raw.curated },
  { id: 'control', label: 'Control', value: ifeval.control, raw: ifeval.raw.control },
]
const echoY = y(ifeval.echoFloor)
</script>

<template>
  <div class="if">
    <div class="chart-card">
      <div class="chart-head">
        <span class="ch-title">Prompt-level strict accuracy</span>
        <span class="ch-chip">IFEval · {{ ifeval.prompts }} prompts</span>
      </div>
      <svg viewBox="0 0 580 258" class="chart" role="img" aria-label="IFEval prompt-level strict accuracy bars and echo floor">
        <g class="grid">
          <line
            v-for="t in yTicks"
            :key="`gy-${t}`"
            :x1="padL" :x2="W - padR" :y1="y(t)" :y2="y(t)"
          />
        </g>
        <g class="axes">
          <line :x1="padL" :x2="W - padR" :y1="baseY" :y2="baseY" class="axis-line" />
          <line :x1="padL" :x2="padL" :y1="padT" :y2="baseY" class="axis-line" />
          <text
            v-for="t in yTicks"
            :key="`yt-${t}`"
            :x="padL - 7" :y="y(t) + 3"
            text-anchor="end" class="tick"
          >{{ t }}%</text>
          <text :x="padL - 30" :y="(padT + baseY) / 2" text-anchor="middle" class="axis-title" :transform="`rotate(-90 ${padL - 30} ${(padT + baseY) / 2})`">prompt-level strict accuracy</text>
        </g>

        <!-- bars -->
        <g class="bars">
          <g v-for="(b, i) in bars" :key="b.id" class="bar-group">
            <rect
              :x="cx(i) - barW / 2"
              :y="y(b.value)"
              :width="barW"
              :height="baseY - y(b.value)"
              rx="3"
              class="bar"
              :class="[b.id, { show: step >= 1 }]"
              :style="{ transitionDelay: `${i * 80}ms` }"
            />
            <text
              :x="cx(i)" :y="y(b.value) - 8"
              text-anchor="middle"
              class="bar-val"
              :class="[b.id, { show: step >= 1 }]"
              :style="{ transitionDelay: `${i * 80 + 180}ms` }"
            >{{ b.value.toFixed(1) }}%</text>
            <text
              :x="cx(i)" :y="baseY + 16"
              text-anchor="middle"
              class="cat-label"
            >{{ b.label }}</text>
          </g>
        </g>

        <!-- echo floor -->
        <g class="echo" :class="{ show: step >= 2 }">
          <line :x1="padL" :x2="W - padR" :y1="echoY" :y2="echoY" class="echo-line" />
          <rect :x="W - padR - 137" :y="echoY - 19" width="137" height="15" rx="3" class="echo-pill" />
          <text :x="W - padR - 6" :y="echoY - 8" text-anchor="end" class="echo-label">
            echo floor {{ ifeval.echoFloor.toFixed(1) }}%
          </text>
        </g>
      </svg>
    </div>

    <div class="side">
      <div class="context-card" :class="{ show: step >= 1 }">
        <div class="side-k">General instruction following</div>
        <div class="side-title">541 prompts, not Bash tasks</div>
        <div class="side-text">
          Base rarely stops: 481/541 generations hit the 1,280-token limit. SFT models answer 540–541 / 541 prompts with a single command-like line — even for “write an email”.
        </div>
      </div>

      <div class="echo-card" :class="{ show: step >= 2 }">
        <div class="echo-k">Reference floor</div>
        <div class="echo-v">{{ ifeval.echoFloor.toFixed(1) }}% <span>echo of the prompt</span></div>
        <div class="echo-text">Every model is far below the trivial echo baseline.</div>
      </div>

      <div class="verdict" :class="{ show: step >= 2 }">
        <div class="v-k">Takeaway</div>
        <b>Bash specialist, not general instruction follower.</b>
        <small>Fine-tuning and the training prefix “Write a bash command for:” are confounded here; the ALFA gains do not transfer to general instruction following under this protocol.</small>
      </div>
    </div>
  </div>
</template>

<style scoped>
.if {
  --bar-curated: var(--deck-accent);
  --bar-control: var(--deck-control);
  display: grid;
  grid-template-columns: 1fr 282px;
  gap: 12px;
  margin-top: 2px;
  align-items: stretch;
}
.chart-card {
  border: 1px solid var(--deck-border);
  border-radius: 9px;
  background: var(--deck-card);
  padding: 9px 8px 3px;
  min-width: 0;
}
.chart-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 0 4px 2px;
}
.ch-title {
  font-size: 11px;
  font-weight: 800;
  color: var(--deck-fg);
}
.ch-chip {
  font-family: var(--deck-mono);
  font-size: 7.5px;
  text-transform: uppercase;
  letter-spacing: .04em;
  color: var(--deck-muted);
  border: 1px solid var(--deck-border);
  border-radius: 4px;
  padding: 2px 5px;
  white-space: nowrap;
}
.chart { width: 100%; height: auto; display: block; overflow: visible; }
.grid line { stroke: var(--deck-grid); stroke-width: 1; }
.axis-line { stroke: var(--deck-muted); stroke-width: 1.2; }
.tick { fill: var(--deck-muted); font-family: var(--deck-mono); font-size: 9px; }
.axis-title { fill: var(--deck-muted); font-family: var(--deck-mono); font-size: 9px; }
.bar {
  transform-box: fill-box;
  transform-origin: bottom;
  transform: scaleY(0);
  transition: transform .75s cubic-bezier(.22, .7, .2, 1);
}
.bar.show { transform: scaleY(1); }
.bar.base { fill: var(--deck-muted); }
.bar.curated { fill: var(--bar-curated); }
.bar.control { fill: var(--bar-control); }
.bar-val {
  font-family: var(--deck-mono);
  font-size: 11px;
  font-weight: 800;
  opacity: 0;
  transition: opacity .35s ease;
}
.bar-val.show { opacity: 1; }
.bar-val.base { fill: var(--deck-fg); }
.bar-val.curated { fill: var(--bar-curated); }
.bar-val.control { fill: var(--deck-fg); }
.cat-label {
  fill: var(--deck-fg);
  font-family: var(--deck-mono);
  font-size: 9.5px;
  font-weight: 700;
}
.echo { opacity: 0; transition: opacity .4s ease .15s; }
.echo.show { opacity: 1; }
.echo-line {
  stroke: var(--deck-bad);
  stroke-width: 1.6;
  stroke-dasharray: 6 4;
}
.echo-pill { fill: var(--deck-card-strong); stroke: var(--deck-bad); stroke-width: 1; }
.echo-label {
  fill: var(--deck-bad);
  font-family: var(--deck-mono);
  font-size: 8px;
  font-weight: 700;
}
.side {
  display: flex;
  flex-direction: column;
  gap: 7px;
  min-width: 0;
}
.context-card {
  border: 1px solid var(--deck-border);
  border-radius: 8px;
  background: var(--deck-card);
  padding: 9px 10px;
  opacity: .22;
  transform: translateY(3px);
  transition: opacity .35s ease, transform .35s ease;
}
.context-card.show { opacity: 1; transform: none; }
.side-k, .echo-k, .v-k {
  font-family: var(--deck-mono);
  font-size: 7.5px;
  text-transform: uppercase;
  letter-spacing: .05em;
  color: var(--deck-muted);
  font-weight: 700;
}
.side-title {
  font-size: 14px;
  font-weight: 800;
  color: var(--deck-fg);
  line-height: 1.15;
  margin-top: 1px;
}
.side-text {
  font-size: 9px;
  line-height: 1.4;
  color: var(--deck-muted);
  margin-top: 4px;
}
.echo-card {
  border: 1px solid var(--deck-bad);
  border-left: 3px solid var(--deck-bad);
  border-radius: 7px;
  background: var(--deck-bg);
  padding: 7px 9px;
  opacity: 0;
  transform: translateY(3px);
  transition: opacity .35s ease, transform .35s ease;
}
.echo-card.show { opacity: 1; transform: none; }
.echo-k { color: var(--deck-bad); }
.echo-v {
  font-family: var(--deck-mono);
  font-size: 16px;
  font-weight: 800;
  color: var(--deck-fg);
  line-height: 1.2;
}
.echo-v span {
  font-family: inherit;
  font-size: 8.5px;
  font-weight: 400;
  color: var(--deck-muted);
}
.echo-text { font-size: 8.5px; line-height: 1.35; color: var(--deck-muted); }
.verdict {
  border: 1px solid var(--deck-accent);
  border-left: 3px solid var(--deck-accent);
  border-radius: 7px;
  background: var(--deck-card-strong);
  padding: 8px 10px;
  display: flex;
  flex-direction: column;
  gap: 2px;
  margin-top: auto;
  opacity: 0;
  transform: translateY(3px);
  transition: opacity .35s ease, transform .35s ease;
}
.verdict.show { opacity: 1; transform: none; }
.v-k { color: var(--deck-accent); }
.verdict b {
  font-size: 12px;
  line-height: 1.2;
  color: var(--deck-fg);
}
.verdict small {
  font-size: 8.5px;
  line-height: 1.4;
  color: var(--deck-muted);
  margin-top: 2px;
}
@media (prefers-reduced-motion: reduce) {
  .bar, .bar-val, .echo, .context-card, .echo-card, .verdict { transition: none !important; }
}
</style>
