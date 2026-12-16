<script setup lang="ts">
/**
 * Assistant-only shifted loss.
 * step = $clicks:
 *  1 prompt and control tokens are masked out
 *  2 assistant command + assistant_end are highlighted as the only loss targets
 *  3 training settings and per-run cost appear
 */
import { sft } from '../data/report'

withDefaults(defineProps<{ step?: number }>(), { step: 0 })
</script>

<template>
  <div class="cm">
    <div class="template-card">
      <div class="line prompt-line" :class="{ dimmed: step >= 1 }">
        <div class="line-head">
          <span class="line-label">prompt</span>
          <span class="mask-tag muted" :class="{ show: step >= 1 }">mask = 0 · ignored</span>
        </div>
        <div class="tokens">
          <span class="tok ctrl">&lt;|bos|&gt;</span>
          <span class="tok ctrl">&lt;|user_start|&gt;</span>
          <span class="tok prompt">Write a bash command for: "find all files larger than 10 MB"</span>
          <span class="tok ctrl">&lt;|user_end|&gt;</span>
        </div>
      </div>

      <div class="line answer-line" :class="{ active: step >= 2 }">
        <div class="line-head">
          <span class="line-label">answer</span>
          <span class="mask-tag hot" :class="{ show: step >= 2 }">mask = 1 · loss computed here</span>
        </div>
        <div class="tokens">
          <span class="tok ctrl">&lt;|assistant_start|&gt;</span>
          <span class="tok answer">find . -type f -size +10M</span>
          <span class="tok answer end">&lt;|assistant_end|&gt;</span>
        </div>
      </div>
    </div>

    <div class="explain">
      <div class="ex-box muted" :class="{ show: step >= 1 }">
        <span class="mask-bit">0</span>
        <div><b>Prompt + control tokens</b><small>BOS, role delimiters, request, padding: never targets</small></div>
      </div>
      <div class="ex-box hot" :class="{ show: step >= 2 }">
        <span class="mask-bit">1</span>
        <div><b>Command + &lt;|assistant_end|&gt;</b><small>hidden states selected before CE; shifted by one position</small></div>
      </div>
    </div>

    <div class="settings" :class="{ show: step >= 3 }">
      <span v-for="s in sft.settings" :key="s" class="setting">{{ s }}</span>
      <span class="cost">{{ sft.costLabel }}</span>
    </div>
  </div>
</template>

<style scoped>
.cm {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin-top: 4px;
}
.template-card {
  border: 1px solid var(--deck-border);
  border-radius: 9px;
  background: var(--deck-card);
  padding: 10px 12px;
  display: flex;
  flex-direction: column;
  gap: 9px;
}
.line {
  border: 1px solid transparent;
  border-radius: 6px;
  padding: 6px 8px 7px;
  background: var(--deck-bg);
  transition: opacity .35s ease, border-color .35s ease, box-shadow .35s ease, background-color .35s ease;
}
.prompt-line.dimmed { opacity: .5; }
.answer-line { border-color: var(--deck-border); }
.answer-line.active {
  border-color: var(--deck-accent);
  box-shadow: 0 0 0 2px color-mix(in srgb, var(--deck-accent) 18%, transparent);
  background: var(--deck-card-strong);
}
.line-head {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 5px;
}
.line-label {
  font-family: var(--deck-mono);
  font-size: 8.5px;
  text-transform: uppercase;
  letter-spacing: .08em;
  color: var(--deck-muted);
  font-weight: 700;
}
.mask-tag {
  font-family: var(--deck-mono);
  font-size: 8.5px;
  font-weight: 700;
  padding: 1px 5px;
  border-radius: 3px;
  opacity: 0;
  transform: translateY(-2px);
  transition: opacity .35s ease, transform .35s ease;
}
.mask-tag.show { opacity: 1; transform: none; }
.mask-tag.muted { color: var(--deck-muted); border: 1px solid var(--deck-border); }
.mask-tag.hot { color: var(--deck-ok); border: 1px solid currentColor; }
.tokens {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  align-items: center;
}
.tok {
  font-family: var(--deck-mono);
  font-size: 10px;
  line-height: 1.35;
  padding: 3px 6px;
  border-radius: 4px;
  border: 1px solid var(--deck-border);
  background: var(--deck-card);
  color: var(--deck-fg);
  white-space: normal;
}
.tok.ctrl { color: var(--deck-muted); font-size: 9px; }
.tok.prompt { max-width: 100%; }
.tok.answer {
  border-color: var(--deck-accent);
  color: var(--deck-fg);
  background: color-mix(in srgb, var(--deck-accent) 12%, transparent);
  font-weight: 700;
}
.tok.answer.end { font-size: 9px; }
.explain {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
}
.ex-box {
  display: flex;
  align-items: center;
  gap: 8px;
  border: 1px solid var(--deck-border);
  border-radius: 7px;
  padding: 7px 9px;
  background: var(--deck-card);
  opacity: .18;
  transform: translateY(3px);
  transition: opacity .35s ease, transform .35s ease, border-color .35s ease;
}
.ex-box.show { opacity: 1; transform: none; }
.ex-box.hot { border-color: var(--deck-accent); }
.mask-bit {
  width: 21px; height: 21px;
  flex: 0 0 21px;
  display: inline-flex; align-items: center; justify-content: center;
  border-radius: 4px;
  font-family: var(--deck-mono);
  font-size: 12px;
  font-weight: 800;
  background: var(--deck-border);
  color: var(--deck-fg);
}
.ex-box.hot .mask-bit { background: var(--deck-accent); color: var(--deck-bg); }
.ex-box b { display: block; font-size: 10px; color: var(--deck-fg); }
.ex-box small { display: block; font-size: 8.5px; color: var(--deck-muted); margin-top: 1px; line-height: 1.25; }
.settings {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  align-items: center;
  opacity: 0;
  transform: translateY(3px);
  transition: opacity .35s ease, transform .35s ease;
}
.settings.show { opacity: 1; transform: none; }
.setting {
  font-family: var(--deck-mono);
  font-size: 8.5px;
  padding: 3px 6px;
  border: 1px solid var(--deck-border);
  border-radius: 3px;
  color: var(--deck-muted);
  background: var(--deck-card);
  white-space: nowrap;
}
.cost {
  margin-left: auto;
  font-family: var(--deck-mono);
  font-size: 9px;
  font-weight: 700;
  color: var(--deck-accent);
  border: 1px solid var(--deck-accent);
  border-radius: 4px;
  padding: 3px 7px;
  white-space: nowrap;
}
</style>
