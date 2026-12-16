<script setup lang="ts">
/**
 * SFT summary: functional gain, five-seed tie, and retention cost.
 * step = $clicks:
 *  1 seed-1337 functional bars appear
 *  2 five-seed means and CI appear
 *  3 retention panel (general-text CE and HellaSwag) appears
 */
import { sftImpact, seeds } from '../data/report'

withDefaults(defineProps<{ step?: number }>(), { step: 0 })

const pct = (value: number, max = 32) => `${Math.min(100, (value / max) * 100).toFixed(1)}%`
const cePct = (value: number) => `${Math.min(100, (value / 4.2) * 100).toFixed(1)}%`
const hsPct = (value: number) => `${Math.min(100, (value / 50) * 100).toFixed(1)}%`
const fmt2 = (v: number) => v.toFixed(2)
const fmt1 = (v: number) => v.toFixed(1)
const fmtSigned = (v: number) => `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(2)}`
</script>

<template>
  <div class="ss">
    <div class="panel func">
      <div class="panel-head">
        <div>
          <div class="p-kick">ALFA test · 300 tasks · embed judge</div>
          <div class="p-title">Functional pass rate</div>
        </div>
        <div class="p-note">one seed · 1337</div>
      </div>

      <div class="bars">
        <div class="bar-row">
          <span class="bar-label">Base</span>
          <div class="track">
            <div class="fill base" :style="{ width: step >= 1 ? pct(sftImpact.base.embed) : '0%' }" />
          </div>
          <span class="bar-val" :class="{ show: step >= 1 }">{{ sftImpact.base.embed.toFixed(1) }}%</span>
          <span class="bar-raw" :class="{ show: step >= 1 }">{{ sftImpact.base.embedRaw }}</span>
        </div>
        <div class="bar-row">
          <span class="bar-label">Curated</span>
          <div class="track">
            <div class="fill curated" :style="{ width: step >= 1 ? pct(sftImpact.curated.embedSeed1337) : '0%' }" />
          </div>
          <span class="bar-val" :class="{ show: step >= 1 }">{{ fmt1(sftImpact.curated.embedSeed1337) }}%</span>
          <span class="bar-raw" :class="{ show: step >= 1 }">{{ sftImpact.curated.embedSeed1337Raw }}</span>
        </div>
        <div class="bar-row">
          <span class="bar-label">Control</span>
          <div class="track">
            <div class="fill control" :style="{ width: step >= 1 ? pct(sftImpact.control.embedSeed1337) : '0%' }" />
          </div>
          <span class="bar-val" :class="{ show: step >= 1 }">{{ fmt1(sftImpact.control.embedSeed1337) }}%</span>
          <span class="bar-raw" :class="{ show: step >= 1 }">{{ sftImpact.control.embedSeed1337Raw }}</span>
        </div>
      </div>

      <div class="seed-row" :class="{ show: step >= 2 }">
        <div class="seed-head">
          <span class="seed-kick">Five seeds · pre-registered replication</span>
          <span class="seed-ci">Δ +{{ seeds.diff.toFixed(2) }} pp · 95% CI [{{ fmtSigned(seeds.ci[0]) }}, {{ fmtSigned(seeds.ci[1]) }}] · includes zero → tie</span>
        </div>
        <div class="seed-cards">
          <div class="seed-card curated">
            <span>Curated mean</span>
            <b>{{ fmt1(seeds.curatedMean) }}%</b>
            <small>sd {{ fmt2(seeds.curatedSd) }} · seed 1337 is {{ fmt1(sftImpact.curated.embedSeed1337) }}</small>
          </div>
          <div class="seed-card control">
            <span>Control mean</span>
            <b>{{ fmt1(seeds.controlMean) }}%</b>
            <small>sd {{ fmt2(seeds.controlSd) }} · seed 1337 is {{ fmt1(sftImpact.control.embedSeed1337) }}</small>
          </div>
          <div class="seed-take">
            <b>No functional win</b>
            <small>Seed 1337 is +0.6 pp; five seeds: +1.25 pp, CI includes zero.</small>
          </div>
        </div>
      </div>
    </div>

    <div class="panel retention" :class="{ show: step >= 3 }">
      <div class="panel-head">
        <div>
          <div class="p-kick">Retention check · both arms</div>
          <div class="p-title">Specialization costs general ability</div>
        </div>
      </div>

      <div class="ret-block">
        <div class="ret-row-head">
          <span>Frozen general-text CE</span>
          <span class="ret-tag bad">higher is worse</span>
        </div>
        <div class="mini-bars">
          <div class="mini-row">
            <span>Base</span>
            <div class="mini-track">
              <div class="mini-fill base" :style="{ width: step >= 3 ? cePct(sftImpact.base.l2Ce) : '0%' }" />
            </div>
            <b>{{ fmt2(sftImpact.base.l2Ce) }}</b>
          </div>
          <div class="mini-row">
            <span>Curated</span>
            <div class="mini-track">
              <div class="mini-fill curated" :style="{ width: step >= 3 ? cePct(sftImpact.curated.l2Ce) : '0%' }" />
            </div>
            <b>{{ fmt2(sftImpact.curated.l2Ce) }}</b>
          </div>
          <div class="mini-row">
            <span>Control</span>
            <div class="mini-track">
              <div class="mini-fill control" :style="{ width: step >= 3 ? cePct(sftImpact.control.l2Ce) : '0%' }" />
            </div>
            <b>{{ fmt2(sftImpact.control.l2Ce) }}</b>
          </div>
        </div>
        <div class="ret-caption">
          2.80 → <b>3.73 / 3.62</b> · CE rises <b>+{{ fmt1(sftImpact.curated.l2IncreasePct) }}% / +{{ fmt1(sftImpact.control.l2IncreasePct) }}%</b> (+29–33%) — a loss increase, not a forgetting percentage.
        </div>
      </div>

      <div class="ret-block">
        <div class="ret-row-head">
          <span>HellaSwag accuracy</span>
          <span class="ret-tag">higher is better</span>
        </div>
        <div class="mini-bars">
          <div class="mini-row">
            <span>Base</span>
            <div class="mini-track">
              <div class="mini-fill base" :style="{ width: step >= 3 ? hsPct(sftImpact.base.hellaswag) : '0%' }" />
            </div>
            <b>{{ fmt1(sftImpact.base.hellaswag) }}%</b>
          </div>
          <div class="mini-row">
            <span>Curated</span>
            <div class="mini-track">
              <div class="mini-fill curated" :style="{ width: step >= 3 ? hsPct(sftImpact.curated.hellaswag) : '0%' }" />
            </div>
            <b>{{ fmt1(sftImpact.curated.hellaswag) }}%</b>
          </div>
          <div class="mini-row">
            <span>Control</span>
            <div class="mini-track">
              <div class="mini-fill control" :style="{ width: step >= 3 ? hsPct(sftImpact.control.hellaswag) : '0%' }" />
            </div>
            <b>{{ fmt1(sftImpact.control.hellaswag) }}%</b>
          </div>
        </div>
        <div class="ret-caption">
          Both arms lose <b>≈3.2–3.4 pp</b> relative to the base model.
        </div>
      </div>

      <div class="ret-foot">
        The same direction appears on ARC-Easy and the frozen L2 loss; the retention cost is real in both runs.
      </div>
    </div>
  </div>
</template>

<style scoped>
.ss {
  --bar-curated: var(--deck-accent);
  --bar-control: var(--deck-control);
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 12px;
  margin-top: 4px;
  align-items: stretch;
}
.panel {
  border: 1px solid var(--deck-border);
  border-radius: 9px;
  background: var(--deck-card);
  padding: 11px 12px;
  min-width: 0;
}
.panel-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 10px;
}
.p-kick {
  font-family: var(--deck-mono);
  font-size: 8px;
  text-transform: uppercase;
  letter-spacing: .055em;
  color: var(--deck-muted);
  font-weight: 700;
}
.p-title {
  font-size: 15.5px;
  font-weight: 800;
  line-height: 1.15;
  color: var(--deck-fg);
  margin-top: 2px;
}
.p-note {
  font-family: var(--deck-mono);
  font-size: 8.5px;
  color: var(--deck-muted);
  border: 1px solid var(--deck-border);
  border-radius: 4px;
  padding: 2px 6px;
  white-space: nowrap;
}
.bars {
  display: flex;
  flex-direction: column;
  gap: 7px;
  padding: 8px 9px;
  border: 1px solid var(--deck-border);
  border-radius: 7px;
  background: var(--deck-bg);
}
.bar-row {
  display: grid;
  grid-template-columns: 53px 1fr 47px 45px;
  align-items: center;
  gap: 7px;
}
.bar-label {
  font-size: 10.5px;
  font-weight: 700;
  color: var(--deck-fg);
}
.track {
  height: 15px;
  border-radius: 3px;
  background: var(--deck-card);
  border: 1px solid var(--deck-border);
  overflow: hidden;
}
.fill {
  height: 100%;
  border-radius: 2px;
  transition: width .7s cubic-bezier(.22, .7, .2, 1);
}
.fill.base { background: var(--deck-muted); }
.fill.curated { background: var(--bar-curated); }
.fill.control { background: var(--bar-control); }
.bar-val {
  font-family: var(--deck-mono);
  font-size: 11.5px;
  font-weight: 800;
  color: var(--deck-fg);
  text-align: right;
  opacity: .18;
  transition: opacity .35s ease;
}
.bar-raw {
  font-family: var(--deck-mono);
  font-size: 8.5px;
  color: var(--deck-muted);
  text-align: right;
  opacity: .18;
  transition: opacity .35s ease;
}
.bar-val.show, .bar-raw.show { opacity: 1; }
.seed-row {
  margin-top: 9px;
  opacity: .16;
  transform: translateY(3px);
  transition: opacity .4s ease, transform .4s ease;
}
.seed-row.show { opacity: 1; transform: none; }
.seed-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 6px;
  margin-bottom: 5px;
}
.seed-kick {
  font-family: var(--deck-mono);
  font-size: 8px;
  text-transform: uppercase;
  letter-spacing: .05em;
  color: var(--deck-accent);
  font-weight: 700;
}
.seed-ci {
  font-family: var(--deck-mono);
  font-size: 8.5px;
  color: var(--deck-fg);
}
.seed-cards {
  display: grid;
  grid-template-columns: 1fr 1fr 1.05fr;
  gap: 6px;
}
.seed-card, .seed-take {
  border: 1px solid var(--deck-border);
  border-radius: 6px;
  background: var(--deck-bg);
  padding: 6px 7px;
}
.seed-card {
  border-top: 2px solid var(--bar-curated);
}
.seed-card.control { border-top-color: var(--bar-control); }
.seed-card span {
  display: block;
  font-family: var(--deck-mono);
  font-size: 7.5px;
  text-transform: uppercase;
  letter-spacing: .04em;
  color: var(--deck-muted);
}
.seed-card b {
  display: block;
  font-family: var(--deck-mono);
  font-size: 15px;
  color: var(--deck-fg);
  line-height: 1.2;
}
.seed-card small { display: block; font-size: 7.5px; color: var(--deck-muted); line-height: 1.25; }
.seed-take {
  border-left: 3px solid var(--deck-ok);
  display: flex;
  flex-direction: column;
  justify-content: center;
}
.seed-take b { font-size: 10.5px; color: var(--deck-fg); line-height: 1.2; }
.seed-take small { font-size: 8px; color: var(--deck-muted); line-height: 1.3; margin-top: 2px; }

.retention {
  display: flex;
  flex-direction: column;
  gap: 9px;
  opacity: 0;
  transform: translateY(5px);
  transition: opacity .4s ease, transform .4s ease;
}
.retention.show { opacity: 1; transform: none; }
.ret-block {
  border: 1px solid var(--deck-border);
  border-radius: 7px;
  background: var(--deck-bg);
  padding: 7px 9px;
}
.ret-row-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 10.5px;
  font-weight: 700;
  color: var(--deck-fg);
  margin-bottom: 5px;
}
.ret-tag {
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
.ret-tag.bad { color: var(--deck-bad); border-color: currentColor; }
.mini-bars { display: flex; flex-direction: column; gap: 4px; }
.mini-row {
  display: grid;
  grid-template-columns: 45px 1fr 42px;
  align-items: center;
  gap: 6px;
  font-size: 9px;
  color: var(--deck-muted);
}
.mini-row b {
  font-family: var(--deck-mono);
  font-size: 9px;
  color: var(--deck-fg);
  text-align: right;
}
.mini-track {
  height: 9px;
  border-radius: 2px;
  background: var(--deck-card);
  overflow: hidden;
}
.mini-fill {
  height: 100%;
  border-radius: 2px;
  transition: width .7s cubic-bezier(.22, .7, .2, 1);
}
.mini-fill.base { background: var(--deck-muted); }
.mini-fill.curated { background: var(--bar-curated); }
.mini-fill.control { background: var(--bar-control); }
.ret-caption {
  margin-top: 6px;
  font-size: 9px;
  line-height: 1.35;
  color: var(--deck-muted);
}
.ret-caption b { color: var(--deck-fg); }
.ret-foot {
  margin-top: auto;
  border-left: 2px solid var(--deck-accent);
  padding-left: 8px;
  font-size: 9px;
  line-height: 1.35;
  color: var(--deck-muted);
}
@media (prefers-reduced-motion: reduce) {
  .fill, .mini-fill, .bar-val, .bar-raw, .seed-row, .retention { transition: none !important; }
}
</style>
