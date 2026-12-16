<script setup lang="ts">
/**
 * Data pipeline: 48,729 raw rows → 35,661 clean rows → two matched arms.
 * step = $clicks:
 *  1 evaluation barrier removed
 *  2 strict decontamination removed
 *  3 duplicates removed
 *  4 clean pool revealed
 *  5 curated and control arms revealed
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

      <div class="arms" :class="{ show: step >= 5 }">
        <div class="arms-head">Two arms · one assistant-token budget</div>
        <div class="arm curated">
          <div class="arm-name">Curated</div>
          <div class="arm-main">{{ pipeline.curated.examplesLabel }} <span>examples</span></div>
          <div class="arm-sub">{{ pipeline.curated.tokensLabel }} assistant tokens</div>
          <div class="arm-note">syntax · placeholders · length · ≤2k/utility</div>
        </div>
        <div class="arm control">
          <div class="arm-name">Control</div>
          <div class="arm-main">{{ pipeline.control.examplesLabel }} <span>examples</span></div>
          <div class="arm-sub">{{ pipeline.control.tokensLabel }} assistant tokens</div>
          <div class="arm-note">random sample of the same clean pool</div>
        </div>
        <div class="arms-shared">same model · tokenizer · template · seed · schedule</div>
      </div>
    </div>

    <div class="df-foot" :class="{ show: step >= 5 }">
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
.df-main {
  display: grid;
  grid-template-columns: 1.16fr .84fr;
  gap: 18px;
  align-items: start;
}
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
.arms {
  border: 1px solid var(--deck-border);
  border-radius: 8px;
  background: var(--deck-card);
  padding: 10px;
  display: flex;
  flex-direction: column;
  gap: 7px;
  opacity: 0;
  transform: translateY(6px);
  transition: opacity .4s ease, transform .4s ease;
}
.arms.show { opacity: 1; transform: none; }
.arms-head {
  font-family: var(--deck-mono);
  font-size: 8.5px;
  text-transform: uppercase;
  letter-spacing: .06em;
  color: var(--deck-muted);
}
.arm {
  border: 1px solid var(--deck-border);
  border-left: 3px solid var(--deck-accent);
  background: var(--deck-bg);
  border-radius: 5px;
  padding: 6px 8px;
}
.arm.control { border-left-color: var(--deck-muted); }
.arm-name { font-size: 10px; font-weight: 800; color: var(--deck-fg); }
.arm-main { font-size: 15px; font-weight: 800; color: var(--deck-fg); line-height: 1.15; margin-top: 1px; }
.arm-main span { font-size: 9px; font-weight: 600; color: var(--deck-muted); }
.arm-sub { font-family: var(--deck-mono); font-size: 9.5px; color: var(--deck-accent); }
.arm.control .arm-sub { color: var(--deck-muted); }
.arm-note { font-size: 8.5px; color: var(--deck-muted); margin-top: 2px; line-height: 1.25; }
.arms-shared { font-size: 8.5px; color: var(--deck-muted); text-align: center; }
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
