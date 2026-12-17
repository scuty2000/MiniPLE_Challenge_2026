<script setup lang="ts">
/**
 * Cover terminal animation: a natural-language request typed at the prompt is
 * translated into a bash command; the shell completes it with a tab-style
 * suggestion, then prints the command output. Plays once on every slide enter
 * (reduced motion jumps straight to the final state).
 */
import { computed, ref } from 'vue'
import { onSlideEnter, onSlideLeave } from '@slidev/client'

const REQUEST = 'print the system disk usage'
const BASH = 'df'
const COMPLETION = ' -h'
const OUTPUT = [
  'Filesystem      Size  Used Avail Use% Mounted on',
  '/dev/nvme0n1p2  471G  214G   233G  48% /',
  'tmpfs            16G     0    16G   0% /dev/shm',
  '/dev/nvme1n1p1  1.8T  1.1T   603G  65% /data',
]

const typedCount = ref(0)
const typingRequest = ref(false)
const genVisible = ref(false)
const genDone = ref(false)
const dots = ref(1)
const cmdTyped = ref(0)
const tab = ref<0 | 1 | 2>(0)
const outCount = ref(0)
const finalPrompt = ref(false)

const typedRequest = computed(() => REQUEST.slice(0, typedCount.value))
const typedCmd = computed(() => BASH.slice(0, cmdTyped.value))
const cmdVisible = computed(() => cmdTyped.value > 0 || tab.value > 0)
const typingCmd = computed(() => cmdTyped.value > 0 && tab.value === 0)

let timers: ReturnType<typeof setTimeout>[] = []
let dotTimer: ReturnType<typeof setInterval> | undefined

function clearTimers() {
  for (const t of timers) clearTimeout(t)
  timers = []
  if (dotTimer !== undefined) clearInterval(dotTimer)
  dotTimer = undefined
}

function at(ms: number, fn: () => void) {
  timers.push(setTimeout(fn, ms))
}

function reset() {
  typedCount.value = 0
  typingRequest.value = true
  genVisible.value = false
  genDone.value = false
  dots.value = 1
  cmdTyped.value = 0
  tab.value = 0
  outCount.value = 0
  finalPrompt.value = false
}

function showFinal() {
  clearTimers()
  typedCount.value = REQUEST.length
  typingRequest.value = false
  genVisible.value = true
  genDone.value = true
  dots.value = 3
  cmdTyped.value = BASH.length
  tab.value = 2
  outCount.value = OUTPUT.length
  finalPrompt.value = true
}

function start() {
  clearTimers()
  const reduce = typeof window !== 'undefined'
    && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
  if (reduce) {
    showFinal()
    return
  }
  reset()

  const t0 = 450
  for (let i = 1; i <= REQUEST.length; i++) {
    at(t0 + i * 30, () => { typedCount.value = i })
  }
  const tReq = t0 + REQUEST.length * 30

  at(tReq + 80, () => { typingRequest.value = false })
  at(tReq + 250, () => {
    genVisible.value = true
    dotTimer = setInterval(() => { dots.value = (dots.value % 3) + 1 }, 320)
  })

  const tCmd = tReq + 1150
  at(tCmd, () => {
    if (dotTimer !== undefined) clearInterval(dotTimer)
    dotTimer = undefined
    dots.value = 3
    genDone.value = true
  })
  at(tCmd + 80, () => { cmdTyped.value = 1 })
  at(tCmd + 170, () => { cmdTyped.value = 2 })

  const tGhost = tCmd + 650
  at(tGhost, () => { tab.value = 1 })

  const tAccept = tGhost + 1050
  at(tAccept, () => { tab.value = 2 })

  const tOut = tAccept + 420
  for (let i = 0; i < OUTPUT.length; i++) {
    at(tOut + i * 130, () => { outCount.value = i + 1 })
  }

  at(tOut + OUTPUT.length * 130 + 260, () => { finalPrompt.value = true })
}

onSlideEnter(() => start())
onSlideLeave(() => clearTimers())
</script>

<template>
  <div
    class="cover-term"
    role="img"
    aria-label="Terminal demo: the request 'print the system disk usage' is translated to the bash command df -h, followed by the disk usage table."
  >
    <div class="ct-win">
      <div class="ct-bar">
        <span class="ct-dot r" /><span class="ct-dot y" /><span class="ct-dot g" />
        <span class="ct-title">miniple@lab: ~</span>
        <span class="ct-tab">bash</span>
      </div>
      <div class="ct-body">
        <div class="ct-line">
          <span class="ct-user">miniple@lab</span><span class="ct-dim">:</span><span class="ct-path">~</span><span class="ct-prompt">$</span>
          <span class="ct-nl">{{ typedRequest }}</span><span v-if="typingRequest" class="ct-caret blink">▌</span>
        </div>
        <div class="ct-line ct-gen" :class="{ show: genVisible }">
          <span class="ct-arrow">↳</span>
          <span class="ct-gen-txt">{{ genDone ? 'generated 1 command' : 'translating to bash' + '.'.repeat(dots) }}</span>
        </div>
        <div class="ct-line ct-cmd" :class="{ show: cmdVisible }">
          <span class="ct-prompt">$</span>
          <span class="ct-cmd-txt">{{ typedCmd }}</span>
          <span class="ct-suffix" :class="{ ghost: tab === 1, accepted: tab === 2 }">{{ COMPLETION }}</span>
          <span class="ct-key" :class="{ show: tab === 1 }">⇥ tab</span>
          <span v-if="typingCmd" class="ct-caret blink">▌</span>
        </div>
        <div class="ct-out">
          <div v-for="(line, i) in OUTPUT" :key="i" class="ct-out-line" :class="{ show: i < outCount }">{{ line }}</div>
        </div>
        <div class="ct-line ct-final" :class="{ show: finalPrompt }">
          <span class="ct-user">miniple@lab</span><span class="ct-dim">:</span><span class="ct-path">~</span><span class="ct-prompt">$</span>
          <span class="ct-caret blink">▌</span>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.cover-term {
  font-family: var(--deck-mono);
  color: var(--deck-code-fg);
}
.ct-win {
  background: #050d08;
  border: 1px solid var(--deck-border);
  border-radius: 9px;
  overflow: hidden;
  box-shadow: 0 16px 36px rgba(0, 0, 0, .55), 0 0 24px rgba(51, 255, 102, .07);
}
.ct-bar {
  display: flex;
  align-items: center;
  gap: 5px;
  height: 26px;
  padding: 0 10px;
  background: linear-gradient(#0d1f12, #09150d);
  border-bottom: 1px solid #1c4029;
  font-size: 9px;
}
.ct-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.ct-dot.r { background: #ff5f57; } .ct-dot.y { background: #febc2e; } .ct-dot.g { background: #28c840; }
.ct-title { margin: 0 auto; color: var(--deck-muted); letter-spacing: .03em; }
.ct-tab {
  color: var(--deck-accent);
  border: 1px solid var(--deck-border);
  border-radius: 3px;
  padding: 1px 5px;
  font-size: 8px;
  letter-spacing: .04em;
}
.ct-body {
  padding: 11px 13px 12px;
  font-size: 11px;
  line-height: 1.6;
}
.ct-line { white-space: pre; display: flex; align-items: baseline; }
.ct-user { color: var(--deck-accent); font-weight: 700; }
.ct-dim { color: var(--deck-muted); }
.ct-path { color: #9fe8b5; }
.ct-prompt { color: var(--deck-accent); margin: 0 6px 0 2px; font-weight: 700; }
.ct-nl { color: var(--deck-fg); }
.ct-caret { color: var(--deck-accent); margin-left: 1px; }
.blink { animation: ct-blink 1.1s steps(2, start) infinite; }
@keyframes ct-blink { 50% { opacity: 0; } }

.ct-gen {
  color: var(--deck-muted);
  font-size: 9.4px;
  gap: 6px;
  opacity: 0;
  transform: translateY(-2px);
  transition: opacity .3s ease, transform .3s ease;
}
.ct-gen.show { opacity: 1; transform: none; }
.ct-arrow { color: var(--deck-accent); }
.ct-gen-txt { font-style: italic; }

.ct-cmd {
  opacity: 0;
  transform: translateY(-2px);
  transition: opacity .2s ease, transform .2s ease;
}
.ct-cmd.show { opacity: 1; transform: none; }
.ct-cmd-txt { color: var(--deck-fg); }
.ct-suffix {
  white-space: pre;
  opacity: 0;
  transition: opacity .25s ease, color .35s ease;
}
.ct-suffix.ghost { opacity: 1; color: #4f9e68; }
.ct-suffix.accepted { opacity: 1; color: var(--deck-fg); }
.ct-key {
  margin-left: 7px;
  font-size: 8px;
  letter-spacing: .03em;
  color: var(--deck-accent);
  border: 1px solid var(--deck-accent);
  border-radius: 3px;
  padding: 0 4px;
  opacity: 0;
  transition: opacity .2s ease;
}
.ct-key.show { opacity: .95; animation: ct-pulse .9s ease-in-out infinite; }
@keyframes ct-pulse { 50% { box-shadow: 0 0 0 2px rgba(51, 255, 102, .14); } }

.ct-out {
  min-height: calc(4 * 1.6em);
  padding: 2px 0 1px;
}
.ct-out-line {
  white-space: pre;
  color: #b9e8c8;
  opacity: 0;
  transform: translateY(2px);
  transition: opacity .25s ease, transform .25s ease;
}
.ct-out-line.show { opacity: 1; transform: none; }

.ct-final {
  opacity: 0;
  transition: opacity .25s ease;
}
.ct-final.show { opacity: 1; }

@media (prefers-reduced-motion: reduce) {
  .blink, .ct-key.show { animation: none; }
  .ct-gen, .ct-cmd, .ct-out-line, .ct-final, .ct-suffix, .ct-key { transition: none; }
}
</style>
