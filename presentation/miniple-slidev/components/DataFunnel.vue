<script setup lang="ts">
/**
 * Data pipeline: 48,729 raw rows → 35,661 clean rows → two matched arms.
 * step = $clicks:
 *  1 evaluation barrier removed
 *  2 strict decontamination removed
 *  3 duplicates removed
 *  4 clean pool revealed
 */
import { computed } from 'vue'
import { pipeline } from '../data/report'

withDefaults(defineProps<{ step?: number }>(), { step: 0 })

const removals = computed(() => {
  let remaining = pipeline.rawPool
  return pipeline.removals.map((r, i) => {
    remaining -= r.count
    return { ...r, after: remaining, order: i + 1 }
  })
})
const fmt = (n: number) => n.toLocaleString('en-US')
</script>

<template>
  <div class="df">
    <div class="df-main">
      <div class="funnel">
        <div class="sources">
          <span class="source"><b>NL2Bash</b> {{ fmt(pipeline.nl2bashTrain) }} train</span>
          <span class="plus">+</span>
          <span class="source"><b>InterCode-ALFA</b> {{ fmt(pipeline.alfaTrain) }} train</span>
        </div>

        <div class="pool-row raw">
          <span class="pool-label">Raw training pool</span>
          <span class="pool-val">{{ fmt(pipeline.rawPool) }}</span>
        </div>

        <div
          v-for="r in removals"
          :key="r.id"
          class="remove-row"
          :class="{ show: step >= r.order, active: step === r.order }"
        >
          <span class="minus">−{{ fmt(r.count) }}</span>
          <span class="remove-label">
            <b>{{ r.label }}</b>
            <small>{{ r.note }}</small>
          </span>
          <span class="after">{{ fmt(r.after) }}</span>
        </div>

        <div class="pool-row clean" :class="{ show: step >= 4 }">
          <span class="pool-label">Clean, hashed pool</span>
          <span class="pool-val">{{ fmt(pipeline.cleanPool) }}</span>
        </div>
      </div>
    </div>

    <div class="df-foot" :class="{ show: step >= 4 }">
      <span class="foot-mark">!</span>
      Test set never seen: used neither for training nor for checkpoint selection.
    </div>
  </div>
</template>

<style scoped>
.df {
  display: flex;
  flex-direction: column;
  gap: 7px;
  margin-top: 4px;
}
.df-main { display: block; }
.funnel { display: flex; flex-direction: column; gap: 5px; }
.sources {
  display: flex;
  align-items: center;
  gap: 7px;
  font-size: 10px;
  color: var(--deck-muted);
  margin-bottom: 1px;
}
.source {
  border: 1px solid var(--deck-border);
  background: var(--deck-card);
  border-radius: 4px;
  padding: 3px 7px;
  white-space: nowrap;
}
.source b { color: var(--deck-fg); }
.plus { color: var(--deck-accent); font-weight: 700; }
.pool-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  border: 1px solid var(--deck-border);
  border-radius: 6px;
  padding: 7px 10px;
  background: var(--deck-card);
}
.pool-row.raw { border-left: 3px solid var(--deck-muted); }
.pool-row.clean {
  border-left: 3px solid var(--deck-accent);
  opacity: .22;
  transform: translateY(2px);
  transition: opacity .35s ease, transform .35s ease, background-color .35s ease;
}
.pool-row.clean.show { opacity: 1; transform: none; background: var(--deck-card-strong); }
.pool-label { font-size: 11px; font-weight: 700; color: var(--deck-fg); }
.pool-val { font-family: var(--deck-mono); font-size: 15px; font-weight: 800; color: var(--deck-fg); }
.clean .pool-val { color: var(--deck-accent); }
.remove-row {
  display: flex;
  align-items: center;
  gap: 9px;
  border: 1px solid transparent;
  border-left: 2px solid var(--deck-bad);
  border-radius: 4px;
  padding: 4px 8px;
  background: transparent;
  opacity: .14;
  transform: translateX(-3px);
  transition: opacity .35s ease, transform .35s ease, background-color .35s ease, border-color .35s ease;
}
.remove-row.show { opacity: 1; transform: none; background: var(--deck-card); }
.remove-row.active { border-color: var(--deck-border); border-left-color: var(--deck-bad); }
.minus {
  font-family: var(--deck-mono);
  font-size: 12px;
  font-weight: 800;
  color: var(--deck-bad);
  min-width: 48px;
}
.remove-label { flex: 1; display: flex; flex-direction: column; line-height: 1.2; }
.remove-label b { font-size: 10.5px; color: var(--deck-fg); }
.remove-label small { font-size: 8.5px; color: var(--deck-muted); margin-top: 1px; }
.after {
  font-family: var(--deck-mono);
  font-size: 10px;
  color: var(--deck-muted);
  white-space: nowrap;
}
.df-foot {
  font-size: 10px;
  color: var(--deck-muted);
  display: flex;
  align-items: center;
  gap: 6px;
  opacity: .25;
  transition: opacity .35s ease;
}
.df-foot.show { opacity: 1; }
.foot-mark {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 14px; height: 14px;
  border-radius: 50%;
  background: var(--deck-accent);
  color: var(--deck-bg);
  font-family: var(--deck-mono);
  font-size: 9px;
  font-weight: 800;
}
</style>
