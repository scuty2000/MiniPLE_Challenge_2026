<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from 'vue'

type Theme = 'light' | 'dark' | 'terminal'
const THEMES: { id: Theme; label: string }[] = [
  { id: 'light', label: 'HLC Light' },
  { id: 'dark', label: 'HLC Dark' },
  { id: 'terminal', label: 'Terminal' },
]
const STORAGE_KEY = 'miniple-theme'

const theme = ref<Theme>('light')
let observer: MutationObserver | undefined

function isTheme(value: unknown): value is Theme {
  return value === 'light' || value === 'dark' || value === 'terminal'
}

function readQueryTheme(): Theme | null {
  try {
    const fromSearch = new URLSearchParams(window.location.search).get('theme')
    if (isTheme(fromSearch)) return fromSearch
    const hash = window.location.hash || ''
    const q = hash.indexOf('?')
    if (q >= 0) {
      const fromHash = new URLSearchParams(hash.slice(q + 1)).get('theme')
      if (isTheme(fromHash)) return fromHash
    }
  } catch {}
  return null
}

function readStoredTheme(): Theme | null {
  try {
    const value = window.localStorage.getItem(STORAGE_KEY)
    return isTheme(value) ? value : null
  } catch {
    return null
  }
}

function currentDomTheme(): Theme {
  const html = document.documentElement
  if (html.classList.contains('theme-terminal')) return 'terminal'
  if (html.classList.contains('dark')) return 'dark'
  return 'light'
}

function persistTheme(next: Theme) {
  try { window.localStorage.setItem(STORAGE_KEY, next) } catch {}
}

function applyTheme(next: Theme, persist = true) {
  theme.value = next
  const html = document.documentElement
  html.classList.remove('dark', 'theme-terminal')
  if (next === 'dark') html.classList.add('dark')
  if (next === 'terminal') html.classList.add('theme-terminal')
  if (persist) persistTheme(next)
}

function cycleTheme() {
  const order: Theme[] = ['light', 'dark', 'terminal']
  const next = order[(order.indexOf(theme.value) + 1) % order.length]
  applyTheme(next)
}

function onKeydown(event: KeyboardEvent) {
  if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return
  const target = event.target as HTMLElement | null
  if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT' || target.isContentEditable)) return
  const key = event.key.toLowerCase()
  if (key === 't') {
    if (event.repeat) return
    event.preventDefault()
    cycleTheme()
    return
  }
  // Slidev's native `d` toggles HLC Light/Dark. From Terminal, make it exit to
  // HLC Dark instead of leaving a mixed `theme-terminal dark` state.
  if (key === 'd' && theme.value === 'terminal') {
    if (event.repeat) return
    event.preventDefault()
    event.stopImmediatePropagation()
    applyTheme('dark')
  }
}

onMounted(() => {
  const initial = readQueryTheme() ?? readStoredTheme() ?? currentDomTheme()
  applyTheme(initial, readQueryTheme() === null)
  observer = new MutationObserver(() => {
    const dom = currentDomTheme()
    theme.value = dom
    // Persist native `d` toggles too, so a reload keeps the chosen HLC mode.
    persistTheme(dom)
  })
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] })
  window.addEventListener('keydown', onKeydown, true)
})

onBeforeUnmount(() => {
  observer?.disconnect()
  window.removeEventListener('keydown', onKeydown, true)
})
</script>

<template>
  <div class="theme-switch" role="group" aria-label="Presentation theme">
    <button
      v-for="item in THEMES"
      :key="item.id"
      type="button"
      :class="{ active: theme === item.id }"
      :aria-pressed="theme === item.id"
      @click="applyTheme(item.id)"
    >
      {{ item.label }}
    </button>
  </div>
</template>

<style scoped>
.theme-switch {
  position: fixed;
  top: 8px;
  right: 44px;
  z-index: 9999;
  display: flex;
  align-items: center;
  gap: 2px;
  padding: 2px;
  border: 1px solid var(--deck-border);
  border-radius: 999px;
  background: var(--switch-bg);
  color: var(--switch-fg);
  font-family: var(--deck-serif);
  font-size: 10px;
  line-height: 1;
  opacity: .9;
  transition: opacity .18s ease, background-color .25s ease, border-color .25s ease;
  backdrop-filter: blur(4px);
  user-select: none;
}
.theme-switch:hover,
.theme-switch:focus-within {
  opacity: 1;
}
.theme-switch button {
  appearance: none;
  border: 0;
  border-radius: 999px;
  background: transparent;
  color: inherit;
  font: inherit;
  font-weight: 600;
  padding: 4px 8px;
  cursor: pointer;
  white-space: nowrap;
  transition: background-color .18s ease, color .18s ease;
}
.theme-switch button:hover {
  color: var(--deck-fg);
}
.theme-switch button.active {
  background: var(--switch-active-bg);
  color: var(--switch-active-fg);
}
:global(html.theme-terminal) .theme-switch {
  font-family: var(--deck-mono);
  letter-spacing: .02em;
}
@media print {
  .theme-switch {
    display: none !important;
  }
}
</style>
