<script setup lang="ts">
/**
 * Five-seed replication of the ALFA embed-judge pass rate.
 * step = $clicks:
 *  1 scatter of per-seed accuracies
 *  2 five-seed mean lines and mean cards
 *  3 difference + Welch 95% CI against a zero line (p = 0.36)
 */
import { seeds } from '../data/report'

withDefaults(defineProps<{ step?: number }>(), { step: 0 })

const W = 600
const H = 292
const padL = 54
const padR = 24
const padT = 16
const padB = 42
const yMin = 19.3
const yMax = 27.9
const yTicks = [20, 22, 24, 26]
const seedLabels = seeds.ids.map(String)
const posX = (i: number) => padL + i * ((W - padL - padR) / (seeds.ids.length - 1))
const posY = (v: number) => padT + ((yMax - v) / (yMax - yMin)) * (H - padT - padB)
const jitter = 9

const curatedPts = seeds.curated.map((v, i) => ({ x: posX(i) - jitter, y: posY(v), v, id: seeds.ids[i] }))
const controlPts = seeds.control.map((v, i) => ({ x: posX(i) + jitter, y: posY(v), v, id: seeds.ids[i] }))
const meanCuratedY = posY(seeds.curatedMean)
const meanControlY = posY(seeds.controlMean)

// Difference inset: -3 to +5 pp, zero line, 95% CI [-1.82, +4.32] and point +1.25
const ciW = 232
const ciPad = 12
const ciMin = -3
const ciMax = 5
const ciX = (v: number) => ciPad + ((v - ciMin) / (ciMax - ciMin)) * (ciW - ciPad * 2)
const zeroX = ciX(0)
const diffX = ciX(seeds.diff)
const loX = ciX(seeds.ci[0])
const hiX = ciX(seeds.ci[1])
const fmtSigned = (v: number) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(2)}`
</script>

<template>
  <div class="sc">
    <div class="chart-card">
      <svg viewBox="0 0 600 292" class="chart" role="img" aria-label="Five-seed ALFA embed judge pass rates for curated and control">
        <g class="grid">
          <line
            v-for="t in yTicks"
            :key="`gy-${t}`"
            :x1="padL" :x2="W - padR" :y1="posY(t)" :y2="posY(t)"
          />
          <line
            v-for="(label, i) in seedLabels"
            :key="`gx-${label}`"
            :x1="posX(i)" :x2="posX(i)" :y1="padT" :y2="posY(yMin)"
          />
        </g>
        <g class="axes">
          <line :x1="padL" :x2="W - padR" :y1="posY(yMin)" :y2="posY(yMin)" class="axis-line" />
          <line :x1="padL" :x2="padL" :y1="padT" :y2="posY(yMin)" class="axis-line" />
          <text
            v-for="t in yTicks"
            :key="`yt-${t}`"
            :x="padL - 7" :y="posY(t) + 3"
            text-anchor="end" class="tick"
          >{{ t }}%</text>
          <text
            v-for="(label, i) in seedLabels"
            :key="`xt-${label}`"
            :x="posX(i)" :y="posY(yMin) + 15"
            text-anchor="middle" class="tick"
          >{{ label }}</text>
          <text :x="(padL + W - padR) / 2" :y="H - 8" text-anchor="middle" class="axis-title">seed</text>
          <text
            x="12" :y="(padT + posY(yMin)) / 2"
            text-anchor="middle" class="axis-title"
            :transform="`rotate(-90 12 ${(padT + posY(yMin)) / 2})`"
          >embed judge pass rate (%)</text>
        </g>

        <!-- paired seeds -->
        <g class="pairs" :class="{ show: step >= 1 }">
          <line
            v-for="(p, i) in curatedPts"
            :key="`pair-${p.id}`"
            :x1="p.x" :y1="p.y" :x2="controlPts[i].x" :y2="controlPts[i].y"
            :style="{ transitionDelay: `${i * 55}ms` }"
          />
        </g>

        <!-- mean lines -->
        <g class="means" :class="{ show: step >= 2 }">
          <line :x1="padL" :x2="W - padR" :y1="meanCuratedY" :y2="meanCuratedY" class="mean-line curated" />
          <line :x1="padL" :x2="W - padR" :y1="meanControlY" :y2="meanControlY" class="mean-line control" />
        </g>

        <!-- points -->
        <g class="points" :class="{ show: step >= 1 }">
          <g
            v-for="(p, i) in curatedPts"
            :key="`c-${p.id}`"
            class="point-group"
            :style="{ transitionDelay: `${i * 55}ms` }"
          >
            <circle :cx="p.x" :cy="p.y" r="5" class="pt curated" />
            <text :x="p.x" :y="p.y + (i === 4 ? 15 : -9)" text-anchor="middle" class="pt-label curated">{{ p.v.toFixed(1) }}%</text>
          </g>
          <g
            v-for="(p, i) in controlPts"
            :key="`k-${p.id}`"
            class="point-group"
            :style="{ transitionDelay: `${i * 55 + 25}ms` }"
          >
            <circle :cx="p.x" :cy="p.y" r="5" class="pt control" />
            <text :x="p.x + (i === 0 ? 5 : i === 4 ? -4 : 0)" :y="p.y + (i === 4 ? -9 : 15)" text-anchor="middle" class="pt-label control">{{ p.v.toFixed(1) }}%</text>
          </g>
        </g>
      </svg>
    </div>

    <div class="side">
      <div class="legend">
        <span><i class="sw curated" /> Curated</span>
        <span><i class="sw control" /> Control</span>
      </div>

      <div class="mean-card curated" :class="{ show: step >= 2 }">
        <div class="mean-k">Curated · 5-seed mean</div>
        <div class="mean-v">{{ seeds.curatedMean.toFixed(2) }}%</div>
        <div class="mean-sub">sd {{ seeds.curatedSd.toFixed(2) }} · seeds 1337–1341</div>
      </div>
      <div class="mean-card control" :class="{ show: step >= 2 }">
        <div class="mean-k">Control · 5-seed mean</div>
        <div class="mean-v">{{ seeds.controlMean.toFixed(2) }}%</div>
        <div class="mean-sub">sd {{ seeds.controlSd.toFixed(2) }} · seeds 1337–1341</div>
      </div>

      <div class="diff-card" :class="{ show: step >= 3 }">
        <div class="diff-k">Curated − control · Welch 95% CI</div>
        <div class="diff-v">+{{ seeds.diff.toFixed(2) }} pp <span>[{{ fmtSigned(seeds.ci[0]) }}, {{ fmtSigned(seeds.ci[1]) }}]</span></div>
        <svg :viewBox="`0 0 ${ciW} 42`" class="ci-plot" aria-label="Difference confidence interval">
          <line :x1="ciPad" :x2="ciW - ciPad" y1="24" y2="24" class="ci-axis" />
          <line :x1="zeroX" :x2="zeroX" y1="5" y2="30" class="zero-line" />
          <text :x="zeroX" y="40" text-anchor="middle" class="zero-label">0</text>
          <line :x1="loX" :x2="hiX" y1="24" y2="24" class="ci-bar" />
          <line :x1="loX" :x2="loX" y1="18" y2="30" class="ci-bar" />
          <line :x1="hiX" :x2="hiX" y1="18" y2="30" class="ci-bar" />
          <circle :cx="diffX" cy="24" r="5.2" class="diff-dot" />
          <text :x="loX" y="12" text-anchor="middle" class="ci-label">{{ fmtSigned(seeds.ci[0]) }}</text>
          <text :x="hiX" y="12" text-anchor="middle" class="ci-label">{{ fmtSigned(seeds.ci[1]) }}</text>
        </svg>
        <div class="diff-verdict">
          CI includes zero · <b>p = {{ seeds.p.toFixed(2) }}</b> → <span>no distinguishable win</span>
        </div>
      </div>

      <div class="seed-note" :class="{ show: step >= 1 }">
        <b>Seed 1337:</b> curated 27.0% vs control 26.4% — fixed by protocol, one draw, not the five-seed result.
      </div>
    </div>
  </div>
</template>

<style scoped>
.sc {
  --curve-curated: var(--deck-accent);
  --curve-control: var(--deck-control);
  display: grid;
  grid-template-columns: 1fr 246px;
  gap: 12px;
  margin-top: 2px;
  align-items: stretch;
}
.chart-card {
  border: 1px solid var(--deck-border);
  border-radius: 9px;
  background: var(--deck-card);
  padding: 7px 6px 3px;
  min-width: 0;
}
.chart { width: 100%; height: auto; display: block; overflow: visible; }
.grid line { stroke: var(--deck-grid); stroke-width: 1; }
.axis-line { stroke: var(--deck-muted); stroke-width: 1.2; }
.tick {
  fill: var(--deck-muted);
  font-family: var(--deck-mono);
  font-size: 9px;
}
.axis-title {
  fill: var(--deck-muted);
  font-family: var(--deck-mono);
  font-size: 9px;
}
.pairs { opacity: 0; transition: opacity .4s ease .15s; }
.pairs.show { opacity: 1; }
.pairs line {
  stroke: var(--deck-muted);
  stroke-width: 1.2;
  stroke-dasharray: 2 3;
  opacity: .55;
}
.points { opacity: 0; transition: opacity .25s ease; }
.points.show { opacity: 1; }
.point-group {
  opacity: 0;
  transition: opacity .35s ease;
}
.points.show .point-group { opacity: 1; }
.pt { stroke: var(--deck-card); stroke-width: 1.5; }
.pt.curated { fill: var(--curve-curated); }
.pt.control { fill: var(--curve-control); }
.pt-label {
  font-family: var(--deck-mono);
  font-size: 7.5px;
  font-weight: 700;
}
.pt-label.curated { fill: var(--curve-curated); }
.pt-label.control { fill: var(--deck-muted); }
.means { opacity: 0; transition: opacity .4s ease; }
.means.show { opacity: 1; }
.mean-line {
  stroke-width: 1.5;
  stroke-dasharray: 6 4;
}
.mean-line.curated { stroke: var(--curve-curated); opacity: .85; }
.mean-line.control { stroke: var(--curve-control); opacity: .9; }
.side {
  display: flex;
  flex-direction: column;
  gap: 6px;
  min-width: 0;
}
.legend {
  display: flex;
  align-items: center;
  gap: 12px;
  font-family: var(--deck-mono);
  font-size: 8px;
  text-transform: uppercase;
  letter-spacing: .04em;
  color: var(--deck-muted);
  padding: 1px 2px;
}
.legend span { display: inline-flex; align-items: center; gap: 5px; }
.sw { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.sw.curated { background: var(--curve-curated); }
.sw.control { background: var(--curve-control); }
.mean-card {
  border: 1px solid var(--deck-border);
  border-left: 3px solid var(--curve-curated);
  border-radius: 7px;
  background: var(--deck-card);
  padding: 6px 9px;
  opacity: .15;
  transform: translateY(3px);
  transition: opacity .35s ease, transform .35s ease;
}
.mean-card.control { border-left-color: var(--curve-control); }
.mean-card.show { opacity: 1; transform: none; }
.mean-k {
  font-family: var(--deck-mono);
  font-size: 7.5px;
  text-transform: uppercase;
  letter-spacing: .04em;
  color: var(--deck-muted);
  font-weight: 700;
}
.mean-v {
  font-family: var(--deck-mono);
  font-size: 20px;
  font-weight: 800;
  line-height: 1.15;
  color: var(--deck-fg);
}
.mean-sub { font-size: 8px; color: var(--deck-muted); }
.diff-card {
  border: 1px solid var(--deck-accent);
  border-radius: 7px;
  background: var(--deck-card-strong);
  padding: 7px 9px 6px;
  opacity: 0;
  transform: translateY(3px);
  transition: opacity .35s ease, transform .35s ease;
}
.diff-card.show { opacity: 1; transform: none; }
.diff-k {
  font-family: var(--deck-mono);
  font-size: 7.5px;
  text-transform: uppercase;
  letter-spacing: .04em;
  color: var(--deck-accent);
  font-weight: 700;
}
.diff-v {
  font-family: var(--deck-mono);
  font-size: 14px;
  font-weight: 800;
  color: var(--deck-fg);
  line-height: 1.25;
}
.diff-v span { font-size: 9px; font-weight: 400; color: var(--deck-muted); }
.ci-plot { width: 100%; height: auto; display: block; margin: 1px 0 1px; overflow: visible; }
.ci-axis { stroke: var(--deck-border); stroke-width: 1.3; }
.zero-line { stroke: var(--deck-bad); stroke-width: 1.4; stroke-dasharray: 3 2; }
.zero-label { fill: var(--deck-bad); font-family: var(--deck-mono); font-size: 8px; font-weight: 700; }
.ci-bar { stroke: var(--deck-accent); stroke-width: 1.8; }
.diff-dot { fill: var(--deck-accent); stroke: var(--deck-card-strong); stroke-width: 1.5; }
.ci-label { fill: var(--deck-muted); font-family: var(--deck-mono); font-size: 7.5px; }
.diff-verdict {
  font-size: 8.5px;
  line-height: 1.3;
  color: var(--deck-muted);
}
.diff-verdict b { color: var(--deck-fg); font-family: var(--deck-mono); }
.diff-verdict span { color: var(--deck-bad); font-weight: 700; }
.seed-note {
  margin-top: auto;
  border-left: 2px solid var(--deck-control);
  padding-left: 7px;
  font-size: 8.5px;
  line-height: 1.35;
  color: var(--deck-muted);
  opacity: .15;
  transition: opacity .35s ease;
}
.seed-note.show { opacity: 1; }
.seed-note b { color: var(--deck-fg); }
@media (prefers-reduced-motion: reduce) {
  .pairs, .points, .point-group, .means, .mean-card, .diff-card, .seed-note { transition: none !important; }
}
</style>
