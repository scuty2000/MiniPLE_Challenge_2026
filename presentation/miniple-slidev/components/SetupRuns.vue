<script setup lang="ts">
/**
 * Controlled setup: shared recipe + matched assistant-token budgets.
 */
import { sft } from '../data/report'

const fmt = (n: number) => n.toLocaleString('en-US')

const recipe = [
  { k: 'epochs', v: '1 · no packing' },
  { k: 'batch', v: '32 (micro 8 × accum 4)' },
  { k: 'optimizer', v: 'AdamW 1e-4 · Muon 2e-4' },
  { k: 'schedule', v: 'warmup 50 + linear decay' },
  { k: 'precision / context', v: 'BF16 · max seq 2048' },
  { k: 'seed / hardware', v: '1337 · 1 × RTX 3090' },
]
</script>

<template>
  <div class="sr">
    <div class="recipe">
      <div class="recipe-head">
        <span class="rh-k">Shared recipe</span>
        <span class="rh-tag">identical for both arms</span>
      </div>
      <div class="recipe-grid">
        <div v-for="r in recipe" :key="r.k" class="r-item">
          <span class="r-k">{{ r.k }}</span>
          <span class="r-v">{{ r.v }}</span>
        </div>
      </div>
    </div>

    <div class="arms">
      <div class="arm curated">
        <div class="arm-top">
          <span class="arm-name">Curated</span>
          <span class="arm-ex">{{ fmt(sft.curated.examples) }} examples</span>
        </div>
        <div class="arm-val">{{ fmt(sft.curated.tokens) }} <span>assistant tokens</span></div>
        <div class="arm-sub">four-filter selection from the clean pool · one epoch</div>
      </div>

      <div class="eq">=</div>

      <div class="arm control">
        <div class="arm-top">
          <span class="arm-name">Control</span>
          <span class="arm-ex">{{ fmt(sft.control.examples) }} examples</span>
        </div>
        <div class="arm-val">{{ fmt(sft.control.tokens) }} <span>assistant tokens</span></div>
        <div class="arm-sub">random sample of the same clean pool · one epoch</div>
      </div>
    </div>

    <div class="budget">
      <span class="b-tag">matched budget</span>
      <span>same <b>assistant-token budget</b> · the 9-token difference is sampler residual · only the selected rows differ</span>
    </div>
  </div>
</template>

<style scoped>
.sr {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin-top: 4px;
}
.recipe {
  border: 1px solid var(--deck-border);
  border-radius: 9px;
  background: var(--deck-card);
  padding: 10px 12px;
}
.recipe-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 8px;
}
.rh-k {
  font-family: var(--deck-mono);
  font-size: 8.5px;
  text-transform: uppercase;
  letter-spacing: .07em;
  color: var(--deck-accent);
  font-weight: 700;
}
.rh-tag {
  font-family: var(--deck-mono);
  font-size: 7.5px;
  text-transform: uppercase;
  letter-spacing: .04em;
  color: var(--deck-muted);
  border: 1px solid var(--deck-border);
  border-radius: 3px;
  padding: 2px 5px;
  white-space: nowrap;
}
.recipe-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 7px;
}
.r-item {
  border: 1px solid var(--deck-border);
  border-radius: 6px;
  background: var(--deck-bg);
  padding: 7px 9px;
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}
.r-k {
  font-family: var(--deck-mono);
  font-size: 7.5px;
  text-transform: uppercase;
  letter-spacing: .05em;
  color: var(--deck-muted);
}
.r-v {
  font-family: var(--deck-mono);
  font-size: 9.5px;
  font-weight: 700;
  color: var(--deck-fg);
  white-space: nowrap;
}
.arms {
  display: grid;
  grid-template-columns: 1fr 30px 1fr;
  gap: 8px;
  align-items: stretch;
}
.arm {
  border: 1px solid var(--deck-border);
  border-left: 4px solid var(--deck-accent);
  border-radius: 8px;
  background: var(--deck-card);
  padding: 10px 12px;
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}
.arm.control { border-left-color: var(--deck-control); }
.arm-top {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
}
.arm-name {
  font-size: 15px;
  font-weight: 800;
  color: var(--deck-fg);
  line-height: 1.15;
}
.arm-ex {
  font-family: var(--deck-mono);
  font-size: 9.5px;
  color: var(--deck-muted);
  white-space: nowrap;
}
.arm-val {
  font-family: var(--deck-mono);
  font-size: 23px;
  font-weight: 800;
  letter-spacing: -.02em;
  line-height: 1.1;
  color: var(--deck-fg);
}
.arm.control .arm-val { color: var(--deck-control); }
.arm-val span {
  font-size: 9px;
  font-weight: 600;
  letter-spacing: 0;
  color: var(--deck-muted);
}
.arm-sub {
  font-size: 9px;
  line-height: 1.35;
  color: var(--deck-muted);
}
.eq {
  align-self: center;
  justify-self: center;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  border-radius: 50%;
  border: 1px solid var(--deck-accent);
  background: var(--deck-card-strong);
  color: var(--deck-accent);
  font-family: var(--deck-mono);
  font-size: 15px;
  font-weight: 800;
}
.budget {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  border: 1px solid var(--deck-border);
  border-radius: 6px;
  background: var(--deck-card);
  padding: 7px 10px;
  font-size: 9.5px;
  line-height: 1.35;
  color: var(--deck-muted);
}
.budget b { color: var(--deck-fg); }
.b-tag {
  font-family: var(--deck-mono);
  font-size: 8px;
  text-transform: uppercase;
  letter-spacing: .06em;
  font-weight: 700;
  color: var(--deck-accent);
  border: 1px solid currentColor;
  border-radius: 3px;
  padding: 2px 5px;
  white-space: nowrap;
}
</style>
