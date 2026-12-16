<script setup lang="ts">
/**
 * Post-hoc 2×2 factorial: quality filters × utility cap.
 * step = $clicks:
 *  1 arm labels reveal
 *  2 embed and ALFA CE values reveal
 *  3 interactions and verdict reveal
 */
import { factorial } from '../data/report'

withDefaults(defineProps<{ step?: number }>(), { step: 0 })

type Arm = (typeof factorial.arms)[number]
const armMap = Object.fromEntries(factorial.arms.map((a) => [a.id, a])) as Record<string, Arm>

const rows = [
  { quality: false, label: 'No', ids: ['control', 'cap_only'], labelLong: 'Control / Cap-only' },
  { quality: true, label: 'Yes', ids: ['quality_only', 'curated'], labelLong: 'Quality-only / Curated' },
]
const arm = (id: string) => armMap[id]
</script>

<template>
  <div class="fm">
    <div class="fm-top">
      <div class="matrix-card">
        <div class="matrix">
          <div class="corner"><span>quality × cap</span><b>2 × 2</b></div>
          <div class="col-head"><span>Utility cap</span><b>No</b></div>
          <div class="col-head"><span>Utility cap</span><b>Yes</b></div>

          <template v-for="(row, ri) in rows" :key="row.label">
            <div class="row-head"><span>Quality filters</span><b>{{ row.label }}</b></div>
            <div
              v-for="(id, ci) in row.ids"
              :key="id"
              class="cell"
              :class="[id, { labels: step >= 1, values: step >= 2, selected: id === 'curated' || id === 'control' }]"
            >
              <div class="cell-top">
                <span class="cell-id">0{{ ri * 2 + ci + 1 }}</span>
                <span v-if="id === 'curated'" class="cell-badge">full bundle</span>
                <span v-else-if="id === 'control'" class="cell-badge muted">baseline</span>
              </div>
              <div class="cell-name">{{ arm(id).label }}</div>
              <div class="cell-values">
                <div class="val-row"><span>embed</span><b>{{ arm(id).embedLabel }}</b></div>
                <div class="val-row"><span>ALFA CE</span><b>{{ arm(id).alfaCe.toFixed(4) }}</b></div>
              </div>
            </div>
          </template>
        </div>
      </div>

      <div class="interactions" :class="{ show: step >= 3 }">
        <div class="int-head">
          <div>
            <div class="int-kicker">Interaction · quality × cap</div>
            <div class="int-title">Synergy, not a cure-all</div>
          </div>
          <span class="int-chip">post-hoc · 1 seed</span>
        </div>

        <div class="int-list">
          <div
            v-for="(i, idx) in factorial.interactions"
            :key="i.label"
            class="int-row"
            :class="{ crosses: i.crossesZero }"
            :style="{ transitionDelay: `${idx * 70}ms` }"
          >
            <div class="int-main">
              <span class="int-label">{{ i.label }}</span>
              <b>{{ i.delta }}</b>
            </div>
            <div class="int-ci">
              <span>{{ i.ci }}</span>
              <em>{{ i.crossesZero ? 'CI includes 0' : 'CI excludes 0' }}</em>
            </div>
          </div>
        </div>

        <div class="int-note">
          Positive interaction means the combination does better than the two separate effects predict. Embed’s interval includes zero; TF-IDF and ALFA CE exclude zero.
        </div>
      </div>
    </div>

    <div class="verdict" :class="{ show: step >= 3 }">
      <span class="v-tag">Factorial verdict</span>
      <span class="v-main">Combination recovers ALFA function vs components — <b>not a win over control</b>.</span>
      <span class="v-post">post-hoc · 1 seed · not pre-registered</span>
    </div>
  </div>
</template>

<style scoped>
.fm {
  margin-top: 4px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.fm-top {
  display: grid;
  grid-template-columns: 1.36fr 1fr;
  gap: 11px;
  align-items: stretch;
}
.matrix-card {
  border: 1px solid var(--deck-border);
  border-radius: 9px;
  background: var(--deck-card);
  padding: 9px 10px;
  min-width: 0;
}
.matrix {
  display: grid;
  grid-template-columns: 73px 1fr 1fr;
  grid-template-rows: 25px 1fr 1fr;
  gap: 6px;
  height: 100%;
}
.corner, .col-head, .row-head {
  display: flex;
  flex-direction: column;
  justify-content: center;
  font-family: var(--deck-mono);
  color: var(--deck-muted);
}
.corner { align-items: flex-start; padding-left: 2px; }
.corner span, .col-head span, .row-head span {
  font-size: 7px;
  text-transform: uppercase;
  letter-spacing: .05em;
  line-height: 1.25;
}
.corner b, .col-head b, .row-head b {
  font-size: 10px;
  color: var(--deck-fg);
  line-height: 1.2;
}
.col-head { align-items: center; text-align: center; }
.row-head { padding-right: 2px; }
.row-head b { color: var(--deck-accent); }
.cell {
  border: 1px solid var(--deck-border);
  border-top: 3px solid var(--deck-border);
  border-radius: 7px;
  background: var(--deck-bg);
  padding: 6px 8px;
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-height: 93px;
  opacity: .38;
  transition: opacity .35s ease, border-color .35s ease, background-color .35s ease;
}
.cell.labels { opacity: 1; border-top-color: var(--deck-accent); }
.cell.control.labels { border-top-color: var(--deck-muted); }
.cell.curated.labels {
  border-color: var(--deck-accent);
  border-top-color: var(--deck-accent);
  background: var(--deck-card-strong);
}
.cell.cap_only.labels, .cell.quality_only.labels { border-top-color: var(--deck-accent); opacity: .88; }
.cell-top { display: flex; align-items: center; justify-content: space-between; gap: 4px; min-height: 12px; }
.cell-id {
  font-family: var(--deck-mono);
  font-size: 7.5px;
  font-weight: 800;
  color: var(--deck-accent);
  letter-spacing: .04em;
}
.cell.control .cell-id { color: var(--deck-muted); }
.cell-badge {
  font-family: var(--deck-mono);
  font-size: 7px;
  text-transform: uppercase;
  letter-spacing: .04em;
  color: var(--deck-accent);
  border: 1px solid currentColor;
  border-radius: 3px;
  padding: 1px 4px;
  white-space: nowrap;
}
.cell-badge.muted { color: var(--deck-muted); }
.cell-name {
  font-size: 14px;
  font-weight: 800;
  line-height: 1.15;
  color: var(--deck-fg);
  opacity: .18;
  transition: opacity .35s ease;
}
.cell.labels .cell-name { opacity: 1; }
.cell.curated .cell-name { color: var(--deck-accent); }
.cell-values {
  margin-top: auto;
  display: flex;
  flex-direction: column;
  gap: 2px;
  opacity: .14;
  transform: translateY(2px);
  transition: opacity .35s ease, transform .35s ease;
}
.cell.values .cell-values { opacity: 1; transform: none; }
.val-row {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 6px;
  border-top: 1px solid var(--deck-border);
  padding-top: 2px;
}
.val-row span {
  font-family: var(--deck-mono);
  font-size: 7.5px;
  text-transform: uppercase;
  letter-spacing: .03em;
  color: var(--deck-muted);
}
.val-row b {
  font-family: var(--deck-mono);
  font-size: 10.5px;
  color: var(--deck-fg);
  white-space: nowrap;
}
.cell.curated .val-row:first-child b { color: var(--deck-accent); }
.interactions {
  border: 1px solid var(--deck-border);
  border-radius: 9px;
  background: var(--deck-card);
  padding: 9px 10px;
  display: flex;
  flex-direction: column;
  gap: 7px;
  opacity: .15;
  transform: translateY(3px);
  transition: opacity .35s ease, transform .35s ease;
}
.interactions.show { opacity: 1; transform: none; }
.int-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 6px;
}
.int-kicker {
  font-family: var(--deck-mono);
  font-size: 7.5px;
  text-transform: uppercase;
  letter-spacing: .05em;
  color: var(--deck-muted);
  font-weight: 700;
}
.int-title {
  font-size: 13.5px;
  font-weight: 800;
  color: var(--deck-fg);
  line-height: 1.15;
  margin-top: 1px;
}
.int-chip {
  font-family: var(--deck-mono);
  font-size: 7px;
  color: var(--deck-muted);
  border: 1px solid var(--deck-border);
  border-radius: 3px;
  padding: 1px 4px;
  white-space: nowrap;
}
.int-list { display: flex; flex-direction: column; gap: 5px; }
.int-row {
  border: 1px solid var(--deck-border);
  border-left: 3px solid var(--deck-accent);
  border-radius: 5px;
  background: var(--deck-bg);
  padding: 5px 7px;
  display: flex;
  flex-direction: column;
  gap: 1px;
}
.int-row.crosses { border-left-color: var(--deck-bad); }
.int-main {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 6px;
}
.int-label {
  font-size: 9.5px;
  font-weight: 800;
  color: var(--deck-fg);
}
.int-main b {
  font-family: var(--deck-mono);
  font-size: 11px;
  color: var(--deck-fg);
  white-space: nowrap;
}
.int-ci {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 6px;
  font-family: var(--deck-mono);
  font-size: 7.5px;
  color: var(--deck-muted);
}
.int-ci em {
  font-style: normal;
  font-size: 7px;
  text-transform: uppercase;
  letter-spacing: .03em;
  color: var(--deck-accent);
  white-space: nowrap;
}
.int-row.crosses .int-ci em { color: var(--deck-bad); }
.int-note {
  margin-top: auto;
  font-size: 8px;
  line-height: 1.35;
  color: var(--deck-muted);
}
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
.v-tag {
  font-family: var(--deck-mono);
  font-size: 7.5px;
  text-transform: uppercase;
  letter-spacing: .06em;
  font-weight: 700;
  color: var(--deck-accent);
}
.v-main { font-size: 10.5px; color: var(--deck-fg); }
.v-main b { color: var(--deck-accent); }
.v-post {
  margin-left: auto;
  font-family: var(--deck-mono);
  font-size: 7.5px;
  text-transform: uppercase;
  letter-spacing: .04em;
  color: var(--deck-bad);
  white-space: nowrap;
}
@media (prefers-reduced-motion: reduce) {
  .cell, .cell-name, .cell-values, .interactions, .verdict { transition: none !important; }
}
</style>
