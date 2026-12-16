<script setup lang="ts">
/**
 * Held-out assistant CE during SFT.
 * step = $clicks:
 *  1 draw curated curve
 *  2 draw control curve
 *  3 highlight persistent gap and final labels
 */
import { devCurves } from '../data/report'

const props = withDefaults(defineProps<{ step?: number }>(), { step: 0 })

const W = 580
const H = 284
const padL = 48
const padR = 16
const padT = 10
const padB = 42
const xMax = 500
const yMin = 0.95
const yMax = 1.76
const xTicks = [0, 100, 200, 300, 400, 500]
const yTicks = [1.0, 1.25, 1.5, 1.75]

const sx = (x: number) => padL + (x / xMax) * (W - padL - padR)
const sy = (y: number) => padT + ((yMax - y) / (yMax - yMin)) * (H - padT - padB)

const linePath = (points: readonly { x: number; ce: number }[]) =>
  points.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.x).toFixed(1)},${sy(p.ce).toFixed(1)}`).join(' ')

const curatedPath = linePath(devCurves.curated)
const controlPath = linePath(devCurves.control)
const curatedLast = devCurves.curated[devCurves.curated.length - 1]
const controlLast = devCurves.control[devCurves.control.length - 1]
const gapX = sx(curatedLast.x) - 13
const gapY1 = sy(curatedLast.ce)
const gapY2 = sy(controlLast.ce)
const gapMid = (gapY1 + gapY2) / 2

// Keep step referenced so Vue re-renders endpoints with the SVG.
void props
</script>

<template>
  <div class="dc">
    <div class="chart-card">
      <svg viewBox="0 0 580 284" class="chart" role="img" aria-label="Held-out assistant cross-entropy for curated and control runs">
        <!-- grid and axes -->
        <g class="grid">
          <line
            v-for="t in yTicks"
            :key="`gy-${t}`"
            :x1="sx(0)" :x2="sx(500)" :y1="sy(t)" :y2="sy(t)"
          />
          <line
            v-for="t in xTicks"
            :key="`gx-${t}`"
            :x1="sx(t)" :x2="sx(t)" :y1="sy(yMax)" :y2="sy(yMin)"
          />
        </g>
        <g class="axis">
          <line :x1="sx(0)" :x2="sx(500)" :y1="sy(yMin)" :y2="sy(yMin)" class="axis-line" />
          <line :x1="sx(0)" :x2="sx(0)" :y1="sy(yMax)" :y2="sy(yMin)" class="axis-line" />
          <text
            v-for="t in yTicks"
            :key="`yt-${t}`"
            :x="sx(0) - 7" :y="sy(t) + 3"
            text-anchor="end" class="tick"
          >{{ t.toFixed(2) }}</text>
          <text
            v-for="t in xTicks"
            :key="`xt-${t}`"
            :x="sx(t)" :y="sy(yMin) + 15"
            text-anchor="middle" class="tick"
          >{{ t === 0 ? '0' : `${t}k` }}</text>
          <text :x="sx(250)" :y="H - 8" text-anchor="middle" class="axis-title">assistant tokens seen</text>
          <text x="12" :y="sy(1.36)" text-anchor="middle" class="axis-title" transform="rotate(-90 12 137)">held-out assistant CE (nats/token)</text>
        </g>

        <!-- curves -->
        <path :d="curatedPath" class="curve curated" :class="{ drawn: step >= 1 }" pathLength="1" />
        <path :d="controlPath" class="curve control" :class="{ drawn: step >= 2 }" pathLength="1" />

        <!-- endpoints -->
        <circle
          :cx="sx(curatedLast.x)" :cy="sy(curatedLast.ce)" r="4.3"
          class="endpoint curated" :class="{ show: step >= 1 }"
        />
        <circle
          :cx="sx(controlLast.x)" :cy="sy(controlLast.ce)" r="4.3"
          class="endpoint control" :class="{ show: step >= 2 }"
        />

        <!-- persistent gap bracket -->
        <g class="gap-mark" :class="{ show: step >= 3 }">
          <line :x1="gapX" :x2="gapX" :y1="gapY1" :y2="gapY2" />
          <line :x1="gapX" :x2="gapX + 5" :y1="gapY1" :y2="gapY1" />
          <line :x1="gapX" :x2="gapX + 5" :y1="gapY2" :y2="gapY2" />
          <text :x="gapX - 5" :y="gapMid + 3" text-anchor="end" class="gap-label">0.067</text>
          <circle
            :cx="sx(curatedLast.x)" :cy="sy(curatedLast.ce)" r="8"
            class="pulse curated-pulse"
          />
          <circle
            :cx="sx(controlLast.x)" :cy="sy(controlLast.ce)" r="8"
            class="pulse control-pulse"
          />
        </g>
      </svg>
    </div>

    <div class="side">
      <div class="metric-card curated" :class="{ show: step >= 1 }">
        <div class="swatch curated" />
        <div class="metric-body">
          <div class="m-kick">Curated · 872 updates</div>
          <div class="m-val">1.027</div>
          <div class="m-sub">final dev CE</div>
        </div>
      </div>

      <div class="metric-card control" :class="{ show: step >= 2 }">
        <div class="swatch control" />
        <div class="metric-body">
          <div class="m-kick">Control · 775 updates</div>
          <div class="m-val">0.960</div>
          <div class="m-sub">final dev CE · lower</div>
        </div>
      </div>

      <div class="gap-card" :class="{ show: step >= 3 }">
        <div class="gap-kicker">Persistent gap</div>
        <div class="gap-value">0.067 nats</div>
        <div class="gap-text">Control stays lower on dev CE throughout SFT. Functional accuracy is a separate question.</div>
      </div>

      <div class="axis-note">
        Shared axes: 0–500k assistant tokens · CE 1.0–1.75.
        <b>Lower is better.</b> Dev CE ranks likelihoods, not functional correctness.
      </div>
    </div>
  </div>
</template>

<style scoped>
.dc {
  --curve-curated: var(--deck-accent);
  --curve-control: var(--deck-control);
  display: grid;
  grid-template-columns: 1fr 252px;
  gap: 15px;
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
  font-size: 9.5px;
}
.axis-title {
  fill: var(--deck-muted);
  font-family: var(--deck-mono);
  font-size: 9.5px;
  letter-spacing: .01em;
}
.curve {
  fill: none;
  stroke-width: 2.8;
  stroke-linecap: round;
  stroke-linejoin: round;
  stroke-dasharray: 1;
  stroke-dashoffset: 1;
  opacity: 0;
  transition: opacity .15s ease;
}
.curve.curated { stroke: var(--curve-curated); }
.curve.control { stroke: var(--curve-control); }
.curve.drawn {
  opacity: 1;
  stroke-dashoffset: 0;
  transition: stroke-dashoffset 1.35s cubic-bezier(.22, .7, .2, 1), opacity .15s ease;
}
.endpoint {
  opacity: 0;
  stroke: var(--deck-card);
  stroke-width: 1.6;
  transition: opacity .35s ease;
}
.endpoint.curated, .pulse.curated-pulse { fill: var(--curve-curated); }
.endpoint.control, .pulse.control-pulse { fill: var(--curve-control); }
.endpoint.show { opacity: 1; }
.gap-mark { opacity: 0; transition: opacity .4s ease; }
.gap-mark.show { opacity: 1; }
.gap-mark line {
  stroke: var(--deck-fg);
  stroke-width: 1.25;
  stroke-dasharray: 2 2;
}
.gap-mark line:nth-child(2), .gap-mark line:nth-child(3) { stroke-dasharray: none; }
.gap-label {
  fill: var(--deck-fg);
  font-family: var(--deck-mono);
  font-size: 9px;
  font-weight: 700;
}
.pulse {
  opacity: 0;
  transform-box: fill-box;
  transform-origin: center;
}
.gap-mark.show .pulse { animation: pulse 1.9s ease-out infinite; opacity: .35; }
.gap-mark.show .control-pulse { animation-delay: .35s; }
@keyframes pulse {
  0% { transform: scale(.55); opacity: .5; }
  70% { transform: scale(1.6); opacity: 0; }
  100% { transform: scale(1.6); opacity: 0; }
}
.side {
  display: flex;
  flex-direction: column;
  gap: 7px;
}
.metric-card {
  display: flex;
  gap: 9px;
  align-items: center;
  border: 1px solid var(--deck-border);
  border-radius: 8px;
  background: var(--deck-card);
  padding: 8px 10px;
  opacity: 0;
  transform: translateY(4px);
  transition: opacity .35s ease, transform .35s ease;
}
.metric-card.show { opacity: 1; transform: none; }
.swatch {
  width: 5px;
  align-self: stretch;
  border-radius: 99px;
  background: var(--curve-curated);
}
.swatch.control { background: var(--curve-control); }
.metric-body { display: flex; flex-direction: column; }
.m-kick {
  font-family: var(--deck-mono);
  font-size: 8px;
  text-transform: uppercase;
  letter-spacing: .05em;
  color: var(--deck-muted);
}
.m-val {
  font-family: var(--deck-mono);
  font-size: 22px;
  font-weight: 800;
  line-height: 1.05;
  color: var(--deck-fg);
  margin-top: 1px;
}
.m-sub { font-size: 9px; color: var(--deck-muted); margin-top: 1px; }
.gap-card {
  border: 1px solid var(--deck-accent);
  border-left: 3px solid var(--deck-accent);
  border-radius: 7px;
  background: var(--deck-card-strong);
  padding: 8px 10px;
  opacity: 0;
  transform: translateY(4px);
  transition: opacity .35s ease, transform .35s ease;
}
.gap-card.show { opacity: 1; transform: none; }
.gap-kicker {
  font-family: var(--deck-mono);
  font-size: 8px;
  text-transform: uppercase;
  letter-spacing: .06em;
  color: var(--deck-accent);
  font-weight: 700;
}
.gap-value { font-size: 17px; font-weight: 800; color: var(--deck-fg); line-height: 1.2; }
.gap-text { font-size: 9.5px; color: var(--deck-muted); line-height: 1.35; margin-top: 2px; }
.axis-note {
  margin-top: auto;
  font-size: 9px;
  line-height: 1.4;
  color: var(--deck-muted);
}
.axis-note b { color: var(--deck-accent); }
@media (prefers-reduced-motion: reduce) {
  .curve { transition: none !important; }
  .curve.drawn { stroke-dashoffset: 0; }
  .pulse { animation: none !important; }
  .metric-card, .gap-card { transition: none !important; }
}
</style>
