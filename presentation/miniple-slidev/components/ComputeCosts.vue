<script setup lang="ts">
/**
 * Compute accounting: updates and GPU-hours for both arms.
 */
import { sft } from '../data/report'

const runs = [
  {
    id: 'curated',
    name: 'Curated',
    updates: sft.curated.updates,
    gpu: sft.curated.gpuHours,
    seconds: 285,
  },
  {
    id: 'control',
    name: 'Control',
    updates: sft.control.updates,
    gpu: sft.control.gpuHours,
    seconds: 221,
  },
]
const maxUpdates = 872
const maxGpu = 0.0793
const fmtGpu = (v: number) => v.toFixed(4)
const updatePct = (n: number) => `${((n / maxUpdates) * 100).toFixed(1)}%`
const gpuPct = (n: number) => `${((n / maxGpu) * 100).toFixed(1)}%`
</script>

<template>
  <div class="rc">
    <div class="runs">
      <div v-for="r in runs" :key="r.id" class="run" :class="r.id">
        <div class="run-head">
          <span class="run-name">{{ r.name }}</span>
        </div>

        <div class="metric">
          <div class="m-head">
            <span>Unique updates</span>
            <b>{{ r.updates }}</b>
          </div>
          <div class="bar"><div class="fill" :style="{ width: updatePct(r.updates) }" /></div>
        </div>

        <div class="metric">
          <div class="m-head">
            <span>Active compute</span>
            <b>{{ fmtGpu(r.gpu) }} <em>GPU-h</em></b>
          </div>
          <div class="bar"><div class="fill" :style="{ width: gpuPct(r.gpu) }" /></div>
        </div>

        <div class="run-foot">≈ {{ r.seconds }} s active on one RTX 3090</div>
      </div>
    </div>

    <div class="callout">
      <div class="c-row">
        <span class="c-tag">budget</span>
        <span><b>Assistant tokens, not wall-clock.</b> Curated has 3,122 more examples and 12.5% more unique updates for the same token budget, so we report its compute cost.</span>
      </div>
    </div>
  </div>
</template>

<style scoped>
.rc {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin-top: 4px;
}
.runs {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
}
.run {
  border: 1px solid var(--deck-border);
  border-top: 3px solid var(--deck-accent);
  border-radius: 8px;
  background: var(--deck-card);
  padding: 10px 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  min-width: 0;
}
.run.control { border-top-color: var(--deck-control); }
.run-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}
.run-name {
  font-size: 15px;
  font-weight: 800;
  color: var(--deck-fg);
  line-height: 1.15;
}
.metric { display: flex; flex-direction: column; gap: 4px; }
.m-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
  font-size: 9.5px;
  color: var(--deck-muted);
}
.m-head b {
  font-family: var(--deck-mono);
  font-size: 14px;
  font-weight: 800;
  color: var(--deck-fg);
}
.m-head em {
  font-style: normal;
  font-size: 8.5px;
  font-weight: 600;
  color: var(--deck-muted);
}
.bar {
  height: 9px;
  border-radius: 2px;
  background: var(--deck-bg);
  border: 1px solid var(--deck-border);
  overflow: hidden;
}
.fill {
  height: 100%;
  border-radius: 1px;
  background: var(--deck-accent);
  transition: width .6s cubic-bezier(.22, .7, .2, 1);
}
.run.control .fill { background: var(--deck-control); }
.run-foot {
  font-family: var(--deck-mono);
  font-size: 8.5px;
  color: var(--deck-muted);
  margin-top: auto;
}
.callout {
  border: 1px solid var(--deck-border);
  border-left: 3px solid var(--deck-accent);
  border-radius: 7px;
  background: var(--deck-card);
  padding: 8px 11px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.c-row {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  font-size: 9.5px;
  line-height: 1.4;
  color: var(--deck-muted);
}
.c-row b { color: var(--deck-fg); }
.c-tag {
  flex: 0 0 auto;
  font-family: var(--deck-mono);
  font-size: 7.5px;
  text-transform: uppercase;
  letter-spacing: .05em;
  font-weight: 700;
  color: var(--deck-accent);
  border: 1px solid currentColor;
  border-radius: 3px;
  padding: 2px 5px;
  white-space: nowrap;
}
@media (prefers-reduced-motion: reduce) {
  .fill { transition: none !important; }
}
</style>
