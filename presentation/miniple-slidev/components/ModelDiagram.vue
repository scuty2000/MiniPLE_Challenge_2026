<script setup lang="ts">
/**
 * Starting point: supplied 50B-token MiniPLE base model and the new SFT stage.
 * step = $clicks:
 *  1 callouts: parameters, layers, context, pretraining budget
 *  2 pipeline: base model → SFT → evaluation
 */
import { model } from '../data/report'

withDefaults(defineProps<{ step?: number }>(), { step: 0 })

const nodes: { x: number; y: number }[] = [
  { x: 130, y: 36 },
  { x: 194, y: 70 },
  { x: 194, y: 134 },
  { x: 130, y: 166 },
  { x: 66, y: 134 },
  { x: 66, y: 70 },
  { x: 130, y: 101 },
]
const edges: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0],
  [0, 6], [1, 6], [2, 6], [3, 6], [4, 6], [5, 6],
]
</script>

<template>
  <div class="md">
    <div class="md-top">
      <div class="md-figure">
        <svg viewBox="0 0 260 202" class="graph" aria-label="MiniPLE model graph">
          <line
            v-for="([a, b], i) in edges"
            :key="i"
            :x1="nodes[a].x" :y1="nodes[a].y" :x2="nodes[b].x" :y2="nodes[b].y"
            class="edge" :class="{ live: step >= 2 }" :style="{ animationDelay: `${i * 40}ms` }"
          />
          <circle
            v-for="(n, i) in nodes"
            :key="i"
            :cx="n.x" :cy="n.y" :r="i === 6 ? 14 : 9"
            class="node" :class="{ center: i === 6 }"
          />
          <text x="130" y="193" text-anchor="middle" class="graph-label">146.5M MiniPLE</text>
        </svg>
      </div>

      <div class="stats" :class="{ show: step >= 1 }">
        <div class="stat">
          <div class="stat-num">{{ model.parametersLabel }}</div>
          <div class="stat-lbl">parameters · full fine-tuning</div>
        </div>
        <div class="stat">
          <div class="stat-num">{{ model.layers }} layers</div>
          <div class="stat-lbl">{{ model.contextLabel }}-token context</div>
        </div>
        <div class="stat wide">
          <div class="stat-num">Pre-trained on {{ model.pretrainingLabel }} tokens</div>
          <div class="stat-lbl">{{ model.pretrainingTokens.toLocaleString('en-US') }} inherited pretraining targets · weights only</div>
        </div>
      </div>
    </div>

    <div class="pipeline" :class="{ show: step >= 2 }">
      <div class="pipe-node base">
        <span class="pipe-kick">START</span>
        <strong>50B base checkpoint</strong>
      </div>
      <div class="pipe-arrow">→</div>
      <div class="pipe-node sft">
        <span class="pipe-kick">STAGE 1</span>
        <strong>Supervised fine-tuning</strong>
      </div>
      <div class="pipe-arrow">→</div>
      <div class="pipe-node eval">
        <span class="pipe-kick">STAGE 2</span>
        <strong>Evaluation</strong>
      </div>
    </div>
  </div>
</template>

<style scoped>
.md {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin-top: 4px;
}
.md-top {
  display: grid;
  grid-template-columns: 260px 1fr;
  gap: 20px;
  align-items: center;
}
.md-figure {
  display: flex;
  justify-content: center;
  align-items: center;
}
.graph {
  width: 250px;
  height: 195px;
  overflow: visible;
}
.edge {
  stroke: var(--deck-border);
  stroke-width: 1.8;
  opacity: .75;
}
.edge.live {
  stroke-dasharray: 5 7;
  animation: dash 8s linear infinite;
}
@keyframes dash { to { stroke-dashoffset: -96; } }
.node {
  fill: var(--deck-card);
  stroke: var(--deck-accent);
  stroke-width: 2;
}
.node.center {
  fill: var(--deck-accent);
  stroke: var(--deck-fg);
}
.graph-label {
  fill: var(--deck-muted);
  font-size: 10px;
  font-family: var(--deck-mono);
  letter-spacing: .02em;
}
.stats {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
  opacity: 0;
  transform: translateY(6px);
  transition: opacity .4s ease, transform .4s ease;
}
.stats.show { opacity: 1; transform: none; }
.stat {
  border: 1px solid var(--deck-border);
  background: var(--deck-card);
  border-radius: 8px;
  padding: 8px 11px;
}
.stat.wide { grid-column: 1 / -1; }
.stat-num {
  font-weight: 800;
  font-size: 15px;
  color: var(--deck-fg);
  line-height: 1.2;
}
.stat-lbl {
  margin-top: 2px;
  font-size: 9.5px;
  color: var(--deck-muted);
  line-height: 1.25;
}
.pipeline {
  display: flex;
  align-items: stretch;
  justify-content: center;
  gap: 9px;
  opacity: 0;
  transform: translateY(6px);
  transition: opacity .4s ease, transform .4s ease;
}
.pipeline.show { opacity: 1; transform: none; }
.pipe-node {
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 2px;
  border: 1px solid var(--deck-border);
  border-left: 3px solid var(--deck-accent);
  background: var(--deck-card);
  border-radius: 6px;
  padding: 7px 10px;
}
.pipe-node.sft { border-left-color: var(--deck-accent); }
.pipe-node.eval { border-left-color: var(--deck-muted); }
.pipe-kick {
  font-family: var(--deck-mono);
  font-size: 8px;
  letter-spacing: .08em;
  color: var(--deck-muted);
}
.pipe-node strong { font-size: 11.5px; color: var(--deck-fg); }
.pipe-arrow {
  display: flex;
  align-items: center;
  color: var(--deck-accent);
  font-family: var(--deck-mono);
  font-size: 16px;
  font-weight: 700;
}
@media (prefers-reduced-motion: reduce) {
  .edge.live { animation: none; }
}
</style>
