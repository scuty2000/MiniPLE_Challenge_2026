<script setup lang="ts">
/**
 * Three conclusions, one click each.
 * step = $clicks:
 *  1 SFT works
 *  2 curated vs control: tie / no win (core result)
 *  3 specialization costs retention
 */
import { conclusions } from '../data/report'

withDefaults(defineProps<{ step?: number }>(), { step: 0 })

const meta: Record<string, {
  tag: string
  status: string
  statusLabel: string
  kind: 'ok' | 'bad'
  points: { icon: string; kind: 'ok' | 'bad' | 'neutral'; text: string }[]
}> = {
  sft: {
    tag: 'Result 01',
    status: '✓',
    statusLabel: 'SFT works',
    kind: 'ok',
    points: [
      { icon: '✓', kind: 'ok', text: 'Large functional gain over the 50B base checkpoint' },
      { icon: '≈', kind: 'neutral', text: 'Seed 1337 is 27.0% vs 26.4% — show both scopes' },
    ],
  },
  curation: {
    tag: 'Core result',
    status: '✗',
    statusLabel: 'No curated win',
    kind: 'bad',
    points: [
      { icon: '=', kind: 'neutral', text: 'No significant functional difference; control has lower CE' },
      { icon: '✗', kind: 'bad', text: 'No support for a curated advantage' },
    ],
  },
  retention: {
    tag: 'Cost',
    status: '✗',
    statusLabel: 'Retention cost',
    kind: 'bad',
    points: [
      { icon: '✗', kind: 'bad', text: 'HellaSwag 39.1% → ~36%; IFEval does not improve' },
      { icon: '✓', kind: 'ok', text: 'Bash-like outputs: ~96–98% syntax valid' },
    ],
  },
}
</script>

<template>
  <div class="cc">
    <div
      v-for="(c, i) in conclusions"
      :key="c.id"
      class="cc-card"
      :class="[c.id, { show: step >= i + 1, core: c.id === 'curation' }]"
    >
      <div class="cc-top">
        <span class="cc-tag">{{ meta[c.id].tag }}</span>
        <span class="cc-status-wrap" :class="meta[c.id].kind">
          <span class="cc-status">{{ meta[c.id].status }}</span>
          <span class="cc-status-label">{{ meta[c.id].statusLabel }}</span>
        </span>
      </div>

      <div class="cc-title">{{ c.title }}</div>
      <div class="cc-hero">{{ c.hero }}</div>
      <div class="cc-sub">{{ c.heroSub }}</div>

      <div class="cc-rule" />
      <div class="cc-points">
        <div
          v-for="p in meta[c.id].points"
          :key="p.text"
          class="cc-point"
          :class="p.kind"
        >
          <span class="p-icon">{{ p.icon }}</span>
          <span>{{ p.text }}</span>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.cc {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 11px;
  margin-top: 6px;
  align-items: stretch;
}
.cc-card {
  border: 1px solid var(--deck-border);
  border-top: 3px solid var(--deck-border);
  border-radius: 9px;
  background: var(--deck-card);
  padding: 11px 12px;
  display: flex;
  flex-direction: column;
  min-height: 286px;
  opacity: .18;
  transform: translateY(5px);
  transition: opacity .4s ease, transform .4s ease, border-color .35s ease, background-color .35s ease;
}
.cc-card.show { opacity: 1; transform: none; }
.cc-card.sft { border-top-color: var(--deck-ok); }
.cc-card.retention { border-top-color: var(--deck-bad); }
.cc-card.core {
  border: 2px solid var(--deck-accent);
  border-top-width: 4px;
  background: var(--deck-card-strong);
  box-shadow: 0 2px 12px color-mix(in srgb, var(--deck-accent) 14%, transparent);
}
.cc-top {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 6px;
  margin-bottom: 8px;
}
.cc-tag {
  font-family: var(--deck-mono);
  font-size: 8px;
  text-transform: uppercase;
  letter-spacing: .07em;
  font-weight: 700;
  color: var(--deck-muted);
}
.cc-card.core .cc-tag { color: var(--deck-accent); }
.cc-status-wrap {
  display: flex;
  align-items: center;
  gap: 4px;
  font-family: var(--deck-mono);
  font-size: 7.5px;
  text-transform: uppercase;
  letter-spacing: .04em;
  font-weight: 700;
  white-space: nowrap;
}
.cc-status-wrap.ok { color: var(--deck-ok); }
.cc-status-wrap.bad { color: var(--deck-bad); }
.cc-status {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 17px;
  height: 17px;
  border-radius: 50%;
  border: 1px solid currentColor;
  font-family: var(--deck-mono);
  font-size: 10px;
  line-height: 1;
}
.cc-title {
  font-size: 14px;
  font-weight: 800;
  line-height: 1.2;
  color: var(--deck-fg);
  min-height: 33px;
}
.cc-hero {
  font-family: var(--deck-mono);
  font-size: 27px;
  font-weight: 800;
  line-height: 1.08;
  color: var(--deck-fg);
  letter-spacing: -.02em;
  margin-top: 2px;
}
.cc-card.core .cc-hero { color: var(--deck-accent); }
.cc-sub {
  margin-top: 5px;
  font-size: 9px;
  line-height: 1.35;
  color: var(--deck-muted);
  min-height: 26px;
}
.cc-rule {
  height: 1px;
  background: var(--deck-border);
  margin: 9px 0 8px;
}
.cc-points {
  display: flex;
  flex-direction: column;
  gap: 7px;
  margin-top: auto;
}
.cc-point {
  display: flex;
  align-items: flex-start;
  gap: 6px;
  font-size: 9.5px;
  line-height: 1.35;
  color: var(--deck-fg);
}
.p-icon {
  flex: 0 0 14px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 14px;
  height: 14px;
  border-radius: 3px;
  font-family: var(--deck-mono);
  font-size: 9px;
  font-weight: 800;
  margin-top: 1px;
}
.cc-point.ok .p-icon { color: var(--deck-ok); border: 1px solid currentColor; }
.cc-point.bad .p-icon { color: var(--deck-bad); border: 1px solid currentColor; }
.cc-point.neutral .p-icon { color: var(--deck-muted); border: 1px solid var(--deck-border); }
@media (prefers-reduced-motion: reduce) {
  .cc-card { transition: none !important; }
}
</style>
