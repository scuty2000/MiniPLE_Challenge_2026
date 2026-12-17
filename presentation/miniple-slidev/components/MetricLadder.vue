<script setup lang="ts">
/**
 * Evaluation metric ladder: clicks reveal rungs in three groups.
 * step = $clicks:
 *  1 Exact + Template (static matching)
 *  2 Syntax + Masked CE (parse / likelihood)
 *  3 icalfa (execution) + one-line ladder verdict
 */
import { metrics } from '../data/report'

withDefaults(defineProps<{ step?: number }>(), { step: 0 })

const revealSteps = [1, 1, 2, 2, 3]

const tags: Record<string, string> = {
  exact: 'string',
  template: 'structure',
  syntax: 'parse',
  'masked-ce': 'likelihood',
  icalfa: 'execution',
}
</script>

<template>
  <div class="ml">
    <div class="ladder">
      <div
        v-for="(m, i) in metrics"
        :key="m.id"
        class="rung"
        :class="{
          revealed: step >= revealSteps[i],
          active: step === revealSteps[i],
          execution: m.id === 'icalfa',
        }"
        :style="{ marginTop: `${(4 - i) * 7}px` }"
      >
        <div class="rung-top">
          <span class="rung-num">0{{ i + 1 }}</span>
          <span class="rung-tag">{{ tags[m.id] }}</span>
        </div>
        <div class="rung-name">{{ m.label }}</div>
        <div class="rung-section">
          <div class="sec-label">measures</div>
          <div class="sec-text">{{ m.what }}</div>
        </div>
        <div class="rung-section miss">
          <div class="sec-label">misses</div>
          <div class="sec-text">{{ m.misses }}</div>
        </div>
      </div>
    </div>

    <div class="verdict" :class="{ show: step >= 3 }">
      <span class="verdict-tag">Ladder verdict</span>
      <span class="verdict-flow">static match <b>→</b> execution judge</span>
      <span class="verdict-rest">only <i>icalfa</i> checks whether the command actually does the task.</span>
    </div>
  </div>
</template>

<style scoped>
.ml {
  margin-top: 2px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.ladder {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 7px;
  align-items: start;
}
.rung {
  border: 1px solid var(--deck-border);
  border-top: 3px solid var(--deck-border);
  border-radius: 7px;
  background: var(--deck-card);
  padding: 8px 9px 9px;
  min-height: 204px;
  display: flex;
  flex-direction: column;
  gap: 6px;
  opacity: .24;
  transform: translateY(2px);
  transition: opacity .35s ease, transform .35s ease, border-color .35s ease, background-color .35s ease, box-shadow .35s ease;
}
.rung.revealed {
  opacity: 1;
  transform: none;
  border-top-color: var(--deck-accent);
}
.rung.active {
  border-color: var(--deck-accent);
  background: var(--deck-card-strong);
  box-shadow: 0 0 0 2px color-mix(in srgb, var(--deck-accent) 16%, transparent);
}
.rung.execution {
  border-top-width: 4px;
}
.rung.execution.revealed {
  border-top-color: var(--deck-control);
}
.rung.execution.active {
  border-color: var(--deck-control);
  border-top-color: var(--deck-control);
  box-shadow: 0 0 0 2px color-mix(in srgb, var(--deck-control) 18%, transparent);
}
.rung-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 4px;
}
.rung-num {
  font-family: var(--deck-mono);
  font-size: 9px;
  font-weight: 800;
  color: var(--deck-accent);
  letter-spacing: .03em;
}
.rung.execution .rung-num { color: var(--deck-control); }
.rung-tag {
  font-family: var(--deck-mono);
  font-size: 7.5px;
  text-transform: uppercase;
  letter-spacing: .04em;
  color: var(--deck-muted);
  border: 1px solid var(--deck-border);
  border-radius: 3px;
  padding: 1px 4px;
  white-space: nowrap;
}
.rung-name {
  font-size: 15px;
  font-weight: 800;
  color: var(--deck-fg);
  line-height: 1.15;
}
.rung.execution .rung-name { color: var(--deck-control); }
.rung-section {
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.rung-section.miss { margin-top: 2px; }
.sec-label {
  font-family: var(--deck-mono);
  font-size: 7px;
  text-transform: uppercase;
  letter-spacing: .07em;
  color: var(--deck-muted);
  font-weight: 700;
}
.sec-text {
  font-size: 9.5px;
  line-height: 1.35;
  color: var(--deck-fg);
}
.rung-section.miss .sec-label { color: var(--deck-bad); }
.rung-section.miss .sec-text { color: var(--deck-muted); }
.verdict {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  border: 1px solid var(--deck-accent);
  border-left: 3px solid var(--deck-accent);
  border-radius: 6px;
  background: var(--deck-card-strong);
  padding: 7px 10px;
  opacity: 0;
  transform: translateY(3px);
  transition: opacity .35s ease, transform .35s ease;
}
.verdict.show { opacity: 1; transform: none; }
.verdict-tag {
  font-family: var(--deck-mono);
  font-size: 7.5px;
  text-transform: uppercase;
  letter-spacing: .06em;
  font-weight: 700;
  color: var(--deck-accent);
}
.verdict-flow {
  font-family: var(--deck-mono);
  font-size: 10px;
  font-weight: 800;
  color: var(--deck-fg);
}
.verdict-flow b { color: var(--deck-accent); }
.verdict-rest { font-size: 10px; color: var(--deck-muted); }
.verdict-rest i { font-style: normal; font-family: var(--deck-mono); color: var(--deck-control); font-weight: 700; }
@media (prefers-reduced-motion: reduce) {
  .rung, .verdict { transition: none !important; }
}
</style>
