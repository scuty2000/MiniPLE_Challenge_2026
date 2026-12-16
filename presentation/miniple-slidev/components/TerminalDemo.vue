<script setup lang="ts">
/**
 * From natural language to a working command.
 * step = $clicks:
 *  1 two valid alternatives appear
 *  2 a plausible but wrong command is exposed
 *  3 execution-based checking is introduced
 */
withDefaults(defineProps<{ step?: number }>(), { step: 0 })
</script>

<template>
  <div class="td">
    <div class="term">
      <div class="term-bar">
        <span class="dot r" /><span class="dot y" /><span class="dot g" />
        <span class="term-title">TTY1 // NL → BASH</span>
        <span class="term-meta">UTF-8 · /bin/bash</span>
      </div>

      <div class="request">
        <span class="tag">request</span>
        <code>"find all files larger than 10 MB in the current directory"<span class="caret" :class="{ blink: step === 0 }">▌</span></code>
      </div>

      <div class="cmds">
        <div class="cmd ok" :class="{ show: step >= 1, focus: step >= 3 }">
          <span class="badge">valid A</span>
          <code>find . -type f -size +10M</code>
          <span class="verdict">✓</span>
        </div>
        <div class="cmd ok" :class="{ show: step >= 1 }">
          <span class="badge">valid B</span>
          <code>ls -lhR | awk '$5 ~ /M$/ && $5+0 > 10 {print $9}'</code>
          <span class="verdict">✓</span>
        </div>
        <div class="cmd bad" :class="{ show: step >= 2, dimmed: step >= 3 }">
          <span class="badge">wrong here</span>
          <code>du -ah . | sort -hr | head -n 20</code>
          <span class="verdict">✗</span>
        </div>
      </div>

      <div class="exec" :class="{ show: step >= 3 }">
        <span class="exec-mark">▶</span>
        <div>
          <strong>InterCode-ALFA runs it in Docker</strong>
          <span>and compares filesystem state and output with the reference — 300 hand-verified tasks.</span>
        </div>
      </div>
    </div>

    <div class="hint" :class="{ show: step >= 1 }">
      Multiple commands can be valid; only execution tells us whether the result matches.
    </div>
  </div>
</template>

<style scoped>
.td {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin-top: 4px;
  color: var(--deck-fg);
}
.term {
  background: var(--deck-code-bg);
  color: var(--deck-code-fg);
  border: 1px solid var(--deck-border);
  border-radius: 9px;
  overflow: hidden;
  box-shadow: 0 2px 10px rgba(15, 42, 68, .10);
}
.term-bar {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 7px 12px;
  border-bottom: 1px solid rgba(255, 255, 255, .11);
  font-family: var(--deck-mono);
  font-size: 10px;
  letter-spacing: .02em;
  color: var(--deck-muted);
  background: rgba(255, 255, 255, .04);
}
.dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; opacity: .8; }
.dot.r { background: #ff6b6b; } .dot.y { background: #fbbf24; } .dot.g { background: #34d399; }
.term-title { margin-left: 6px; font-weight: 700; color: var(--deck-code-fg); }
.term-meta { margin-left: auto; }
.request {
  display: flex;
  align-items: baseline;
  gap: 10px;
  padding: 10px 13px 8px;
  font-size: 12px;
}
.tag, .badge {
  font-family: var(--deck-mono);
  font-size: 9px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: .05em;
  color: var(--deck-accent);
  border: 1px solid currentColor;
  border-radius: 3px;
  padding: 2px 5px;
  white-space: nowrap;
}
.request code {
  font-family: var(--deck-mono);
  font-size: 12px;
  line-height: 1.35;
  background: transparent !important;
  padding: 0 !important;
  color: var(--deck-code-fg) !important;
  white-space: normal;
}
.caret { color: var(--deck-accent); margin-left: 2px; opacity: .6; }
.caret.blink { animation: blink 1.15s steps(2, start) infinite; opacity: 1; }
@keyframes blink { 50% { opacity: 0; } }
.cmds {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px;
  padding: 2px 12px 10px;
}
.cmd {
  display: flex;
  align-items: center;
  gap: 8px;
  min-height: 31px;
  padding: 5px 8px;
  border-radius: 5px;
  border: 1px solid rgba(255, 255, 255, .12);
  background: rgba(255, 255, 255, .04);
  opacity: 0;
  transform: translateY(4px);
  transition: opacity .35s ease, transform .35s ease, border-color .35s ease, background-color .35s ease;
}
.cmd.show { opacity: 1; transform: none; }
.cmd.dimmed { opacity: .42; }
.cmd.focus { border-color: var(--deck-accent); background: rgba(51, 255, 102, .08); opacity: 1; }
.cmd:nth-child(3) { grid-column: 1 / -1; }
.cmd code {
  flex: 1;
  font-family: var(--deck-mono);
  font-size: 11px;
  line-height: 1.3;
  color: var(--deck-code-fg) !important;
  background: transparent !important;
  padding: 0 !important;
  border-radius: 0 !important;
  overflow-wrap: anywhere;
}
.badge { font-size: 8px; padding: 1px 4px; opacity: .8; }
.cmd.ok .badge, .cmd.ok .verdict { color: var(--deck-ok); }
.cmd.bad .badge, .cmd.bad .verdict { color: var(--deck-bad); }
.verdict { font-family: var(--deck-mono); font-size: 14px; font-weight: 700; }
.exec {
  display: flex;
  align-items: center;
  gap: 9px;
  margin: 0 12px 11px;
  padding: 8px 10px;
  border-top: 1px solid rgba(255, 255, 255, .13);
  border-radius: 5px;
  background: rgba(255, 255, 255, .07);
  font-size: 10.5px;
  line-height: 1.35;
  opacity: 0;
  transform: translateY(4px);
  transition: opacity .35s ease, transform .35s ease;
}
.exec.show { opacity: 1; transform: none; }
.exec strong { display: block; color: var(--deck-code-fg); font-size: 11px; }
.exec span { color: var(--deck-muted); }
.exec-mark { color: var(--deck-accent); font-family: var(--deck-mono); font-size: 12px; }
.hint {
  font-size: 11px;
  color: var(--deck-muted);
  text-align: center;
  opacity: 0;
  transition: opacity .35s ease;
}
.hint.show { opacity: 1; }
@media (prefers-reduced-motion: reduce) {
  .caret.blink { animation: none; }
}
</style>
