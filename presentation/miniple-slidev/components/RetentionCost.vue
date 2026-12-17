<script setup lang="ts">
/**
 * Retention cost: frozen general-text CE, HellaSwag, ARC-Easy and IFEval.
 */
import { sftImpact, ifeval } from '../data/report'

const cePct = (v: number) => `${Math.min(100, (v / 4.2) * 100).toFixed(1)}%`
const hsPct = (v: number) => `${Math.min(100, (v / 50) * 100).toFixed(1)}%`
const arcPct = (v: number) => `${Math.min(100, (v / 70) * 100).toFixed(1)}%`
const fmt2 = (v: number) => v.toFixed(2)
const fmt1 = (v: number) => v.toFixed(1)

const cards = [
  {
    id: 'ce',
    kick: 'Frozen general-text CE',
    title: 'Loss increases',
    tag: 'higher is worse',
    bad: true,
    rows: [
      { label: 'Base', value: sftImpact.base.l2Ce, pct: cePct(sftImpact.base.l2Ce), show: fmt2(sftImpact.base.l2Ce), cls: 'base' },
      { label: 'Curated', value: sftImpact.curated.l2Ce, pct: cePct(sftImpact.curated.l2Ce), show: fmt2(sftImpact.curated.l2Ce), cls: 'curated' },
      { label: 'Control', value: sftImpact.control.l2Ce, pct: cePct(sftImpact.control.l2Ce), show: fmt2(sftImpact.control.l2Ce), cls: 'control' },
    ],
    delta: '+29–33%',
    caption: '2.80 → 3.73 curated / 3.62 control. A loss increase, not a forgetting percentage.',
  },
  {
    id: 'hs',
    kick: 'HellaSwag accuracy',
    title: 'Both arms lose ground',
    tag: 'higher is better',
    bad: false,
    rows: [
      { label: 'Base', value: sftImpact.base.hellaswag, pct: hsPct(sftImpact.base.hellaswag), show: `${fmt1(sftImpact.base.hellaswag)}%`, cls: 'base' },
      { label: 'Curated', value: sftImpact.curated.hellaswag, pct: hsPct(sftImpact.curated.hellaswag), show: `${fmt1(sftImpact.curated.hellaswag)}%`, cls: 'curated' },
      { label: 'Control', value: sftImpact.control.hellaswag, pct: hsPct(sftImpact.control.hellaswag), show: `${fmt1(sftImpact.control.hellaswag)}%`, cls: 'control' },
    ],
    delta: '−3.2 to −3.4 pp',
    caption: '39.1% base → 35.7% curated / 35.9% control.',
  },
  {
    id: 'arc',
    kick: 'ARC-Easy accuracy',
    title: 'Larger drop here',
    tag: 'higher is better',
    bad: false,
    rows: [
      { label: 'Base', value: sftImpact.base.arcEasy, pct: arcPct(sftImpact.base.arcEasy), show: `${fmt1(sftImpact.base.arcEasy)}%`, cls: 'base' },
      { label: 'Curated', value: sftImpact.curated.arcEasy, pct: arcPct(sftImpact.curated.arcEasy), show: `${fmt1(sftImpact.curated.arcEasy)}%`, cls: 'curated' },
      { label: 'Control', value: sftImpact.control.arcEasy, pct: arcPct(sftImpact.control.arcEasy), show: `${fmt1(sftImpact.control.arcEasy)}%`, cls: 'control' },
    ],
    delta: '−6.9 to −9.0 pp',
    caption: '58.4% base → 49.4% curated / 51.4% control.',
  },
]
</script>

<template>
  <div class="rc">
    <div class="cards">
      <div v-for="c in cards" :key="c.id" class="card" :class="c.id">
        <div class="card-head">
          <div>
            <div class="kick">{{ c.kick }}</div>
            <div class="title">{{ c.title }}</div>
          </div>
          <span class="tag" :class="{ bad: c.bad }">{{ c.tag }}</span>
        </div>

        <div class="rows">
          <div v-for="r in c.rows" :key="r.label" class="row">
            <span class="r-label">{{ r.label }}</span>
            <div class="track">
              <div class="fill" :class="r.cls" :style="{ width: r.pct }" />
            </div>
            <b class="r-val">{{ r.show }}</b>
          </div>
        </div>

        <div class="delta" :class="{ bad: c.bad }">{{ c.delta }}</div>
        <div class="caption">{{ c.caption }}</div>
      </div>
    </div>

    <div class="ifeval">
      <span class="if-tag">IFEval</span>
      <span><b>General instruction following does not improve:</b> base {{ fmt1(ifeval.base) }}%, curated {{ fmt1(ifeval.curated) }}%, control {{ fmt1(ifeval.control) }}% prompt-level strict accuracy.</span>
    </div>
  </div>
</template>

<style scoped>
.rc {
  --bar-curated: var(--deck-accent);
  --bar-control: var(--deck-control);
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin-top: 4px;
}
.cards {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 11px;
  align-items: stretch;
}
.card {
  border: 1px solid var(--deck-border);
  border-top: 3px solid var(--deck-border);
  border-radius: 9px;
  background: var(--deck-card);
  padding: 10px 11px;
  display: flex;
  flex-direction: column;
  gap: 7px;
  min-width: 0;
}
.card.ce { border-top-color: var(--deck-bad); }
.card.hs { border-top-color: var(--deck-control); }
.card.arc { border-top-color: var(--deck-control); }
.card-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 6px;
}
.kick {
  font-family: var(--deck-mono);
  font-size: 7.5px;
  text-transform: uppercase;
  letter-spacing: .05em;
  color: var(--deck-muted);
  font-weight: 700;
}
.title {
  font-size: 14px;
  font-weight: 800;
  line-height: 1.15;
  color: var(--deck-fg);
  margin-top: 2px;
}
.tag {
  font-family: var(--deck-mono);
  font-size: 7px;
  text-transform: uppercase;
  letter-spacing: .04em;
  color: var(--deck-muted);
  border: 1px solid var(--deck-border);
  border-radius: 3px;
  padding: 1px 4px;
  white-space: nowrap;
  margin-top: 1px;
}
.tag.bad { color: var(--deck-bad); border-color: currentColor; }
.rows {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 8px;
  border: 1px solid var(--deck-border);
  border-radius: 6px;
  background: var(--deck-bg);
}
.row {
  display: grid;
  grid-template-columns: 42px 1fr 38px;
  align-items: center;
  gap: 5px;
  font-size: 8.5px;
  color: var(--deck-muted);
}
.r-label { white-space: nowrap; }
.track {
  height: 9px;
  border-radius: 2px;
  background: var(--deck-card);
  border: 1px solid var(--deck-border);
  overflow: hidden;
}
.fill { height: 100%; border-radius: 1px; }
.fill.base { background: var(--deck-muted); }
.fill.curated { background: var(--bar-curated); }
.fill.control { background: var(--bar-control); }
.r-val {
  font-family: var(--deck-mono);
  font-size: 8.5px;
  font-weight: 700;
  color: var(--deck-fg);
  text-align: right;
  white-space: nowrap;
}
.delta {
  font-family: var(--deck-mono);
  font-size: 18px;
  font-weight: 800;
  line-height: 1.1;
  color: var(--deck-control);
  margin-top: auto;
}
.delta.bad { color: var(--deck-bad); }
.caption {
  font-size: 8.5px;
  line-height: 1.35;
  color: var(--deck-muted);
}
.ifeval {
  display: flex;
  align-items: center;
  gap: 8px;
  border: 1px solid var(--deck-border);
  border-left: 3px solid var(--deck-accent);
  border-radius: 6px;
  background: var(--deck-card);
  padding: 7px 10px;
  font-size: 9px;
  line-height: 1.35;
  color: var(--deck-muted);
}
.if-tag {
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
.ifeval b { color: var(--deck-fg); }
</style>
