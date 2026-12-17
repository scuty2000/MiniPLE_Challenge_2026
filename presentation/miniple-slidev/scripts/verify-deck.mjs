#!/usr/bin/env node
/**
 * Verify the Slidev deck in Chromium.
 *
 * Usage:
 *   node scripts/verify-deck.mjs --slides 1,4,8 --clicks 99
 *   node scripts/verify-deck.mjs --all --out /tmp/opencode/miniple-slidev-shots
 *   node scripts/verify-deck.mjs --all --url http://localhost:4173   (serve dist/ separately)
 */
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const deckDir = path.resolve(__dirname, '..')

function parseArgs(argv) {
  const args = {
    slides: '1',
    all: false,
    clicks: 99,
    out: '/tmp/opencode/miniple-slidev-shots',
    port: 3051,
    url: null,
  }
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a === '--all') args.all = true
    else if (a === '--slides') args.slides = argv[++i]
    else if (a === '--clicks') args.clicks = Number(argv[++i])
    else if (a === '--out') args.out = argv[++i]
    else if (a === '--port') args.port = Number(argv[++i])
    else if (a === '--url') args.url = argv[++i].replace(/\/$/, '')
    else throw new Error(`Unknown argument: ${a}`)
  }
  return args
}

function findChromium() {
  const candidates = [
    process.env.CHROMIUM_PATH,
    '/home/scutigliani/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',
    '/home/scutigliani/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
    '/usr/bin/google-chrome',
  ].filter(Boolean)
  const found = candidates.find(p => existsSync(p))
  if (!found) throw new Error(`Chromium not found; set CHROMIUM_PATH. Tried:\n${candidates.join('\n')}`)
  return found
}

async function portInUse(port) {
  const net = await import('node:net')
  return new Promise((resolve) => {
    const sock = net.connect({ port, host: 'localhost' })
    sock.once('connect', () => { sock.destroy(); resolve(true) })
    sock.once('error', () => resolve(false))
    sock.setTimeout(500, () => { sock.destroy(); resolve(false) })
  })
}

async function waitForServer(url, timeoutMs = 60000) {
  const start = Date.now()
  let lastErr
  while (Date.now() - start < timeoutMs) {
    try {
      const res = await fetch(url, { signal: AbortSignal.timeout(2000) })
      if (res.ok) return
    } catch (err) {
      lastErr = err
    }
    await new Promise(r => setTimeout(r, 500))
  }
  throw new Error(`Slidev server did not become ready at ${url}: ${lastErr?.message ?? 'timeout'}`)
}

async function main() {
  const args = parseArgs(process.argv.slice(2))
  mkdirSync(args.out, { recursive: true })
  const baseUrl = args.url ?? `http://localhost:${args.port}`
  const slideNumbers = args.all ? Array.from({ length: 20 }, (_, i) => i + 1) : args.slides.split(',').map(s => Number(s.trim())).filter(Boolean)

  let server
  let browser
  let serverLog = ''
  let shuttingDown = false
  try {
    if (!args.url) {
      if (await portInUse(args.port)) {
        throw new Error(`Port ${args.port} is already in use. Stop the existing Slidev server or pass --port/--url.`)
      }
      serverLog = path.join(args.out, 'slidev-server.log')
      const fd = await import('node:fs').then(fs => fs.openSync(serverLog, 'w'))
      const bin = path.join(deckDir, 'node_modules', '.bin', 'slidev')
      server = spawn(bin, ['slides.md', '--port', String(args.port)], {
        cwd: deckDir,
        env: { ...process.env, BROWSER: 'none' },
        stdio: ['ignore', fd, fd],
        detached: true,
      })
      server.on('exit', (code) => {
        if (!shuttingDown && code && code !== 0) console.warn(`Slidev exited with code ${code}`)
      })
      await waitForServer(baseUrl)
    }

    browser = await chromium.launch({
      executablePath: findChromium(),
      headless: true,
      args: ['--disable-dev-shm-usage'],
    })
    const context = await browser.newContext({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1, reducedMotion: 'reduce' })
    const page = await context.newPage()
    const pageErrors = []
    page.on('pageerror', err => pageErrors.push(String(err)))
    page.on('console', msg => {
      if (msg.type() === 'error') pageErrors.push(`console: ${msg.text()}`)
    })

    const failures = []
    for (const n of slideNumbers) {
        pageErrors.length = 0
        const url = `${baseUrl}/${n}?clicks=${args.clicks}`
        await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 })
        await page.locator('.slidev-layout:visible').first().waitFor({ state: 'visible', timeout: 60000 })
        await page.evaluate(() => document.fonts.ready)
        await page.waitForTimeout(600)

        const audit = await page.evaluate(() => {
          const vw = window.innerWidth
          const vh = window.innerHeight
          const overflowX = document.documentElement.scrollWidth > document.documentElement.clientWidth + 1
          const overflowY = document.documentElement.scrollHeight > document.documentElement.clientHeight + 1
          const bad = []
          const skip = '.slidev-nav-controls, .slidev-presenter, [data-print]'
          for (const el of document.querySelectorAll('body *')) {
            if (el.closest(skip)) continue
            const style = getComputedStyle(el)
            if (style.display === 'none' || style.visibility === 'hidden' || Number(style.opacity) === 0) continue
            const r = el.getBoundingClientRect()
            if (r.width <= 0 || r.height <= 0) continue
            if (r.right > vw + 2 || r.left < -2) {
              const cls = (typeof el.className === 'string' ? el.className : '').slice(0, 80)
              bad.push(`${el.tagName.toLowerCase()}.${cls} rect=(${r.left.toFixed(1)},${r.top.toFixed(1)},${r.right.toFixed(1)},${r.bottom.toFixed(1)})`)
            }
          }
          return { vw, vh, overflowX, overflowY, bad: bad.slice(0, 12), badCount: bad.length }
        })

        if (pageErrors.length) failures.push(`slide ${n}: page errors: ${pageErrors.join(' | ')}`)
        if (audit.overflowX) failures.push(`slide ${n}: document horizontal overflow`)
        if (audit.overflowY) failures.push(`slide ${n}: document vertical overflow`)
        if (audit.badCount) failures.push(`slide ${n}: ${audit.badCount} element(s) outside viewport: ${audit.bad.join('; ')}`)

        const shot = path.join(args.out, `s${String(n).padStart(2, '0')}.png`)
        await page.screenshot({ path: shot })
        console.log(`captured slide ${n} -> ${shot}`)
    }

    if (failures.length) {
      console.error(`\nFAILED (${failures.length}):\n- ${failures.join('\n- ')}`)
      process.exitCode = 1
    } else {
      console.log(`\nOK: ${slideNumbers.length} captures, no overflow/page errors`)
    }
  } catch (err) {
    console.error(err?.stack ?? String(err))
    if (serverLog && existsSync(serverLog)) {
      const log = await import('node:fs').then(fs => fs.readFileSync(serverLog, 'utf8'))
      console.error(`\n--- slidev server log tail ---\n${log.slice(-3000)}`)
    }
    process.exitCode = 1
  } finally {
    if (browser) await browser.close().catch(() => {})
    if (server && server.pid) {
      shuttingDown = true
      try { process.kill(-server.pid, 'SIGTERM') } catch {}
      await new Promise(r => setTimeout(r, 600))
      try { process.kill(-server.pid, 'SIGKILL') } catch {}
    }
  }
}

main()
