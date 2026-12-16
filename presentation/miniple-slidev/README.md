# MiniPLE Challenge — Slidev presentation

HTML version of `MiniPLE-Challenge-2026.pptx`, built with Slidev and the
[hlc-slidev](https://github.com/DanieleSavino/hlc-slidev) HLC Lab / Sapienza
theme (upstream commit `0f9d033`). The original PPTX and the frozen workbook
references are left untouched.

## Commands

```bash
npm install
npm run dev       # live presentation at http://localhost:3030
npm run build     # static HTML build in dist/
npm run verify    # browser checks and screenshots
```

## Deck structure (21 slides)

The talk runs in three parts, followed by conclusions and limits:

1. Cover + roadmap
2. **Part 1 — Task & Data** (slides 3–8): execution example, 50B base model,
   curated vs control hypothesis, data funnel, assistant-only chat mask
3. **Part 2 — SFT** (slides 9–12): controlled setup, dev CE curves, functional
   pass rate and retention summary
4. **Part 3 — Evaluation** (slides 13–18): metric ladder, judge validation and
   human calibration, five-seed replication, post-hoc factorial, IFEval
5. **Closing** (slides 19–21): conclusion cards, limits & next steps, thank you

Animated figures are Vue components in `components/` driven by click steps
(`:step="$clicks"`); speaker notes include matching `[click]` cues. The
presentation is driven with clicks, arrow keys or Space; press `o` for the
overview and `p` for presenter mode. The 2-epoch runs in `runs/` are
preliminary pilots and are explicitly labelled as such on slide 20.

Report numbers are centralised in `data/report.ts` and consumed by the figures;
a few display strings (CI bounds, rounded percentages) are still inlined in
components and kept in sync with the same sources. Sources:
`docs/sft/report.md` (including Tables XX–XXII for the factorial),
`docs/sft/experiment-ledger.md`, `docs/sft/eval/seed_summary.json`,
`docs/sft/eval/proxy_rescore.json` (primary proxy re-score used by the
factorial slide), and `eval_nl2bash/results/`. `docs/sft/factorial/results.json`
holds the legacy-endpoint numbers and is cited only as the earlier run.

## Themes

The deck ships with three selectable themes:

- **HLC Light** (default) — official HLC / Sapienza light theme;
- **HLC Dark** — HLC theme in dark mode;
- **MiniPLE Terminal** — the original dark-green terminal identity.

Use the small switcher in the top-right corner, press `t` to cycle, or add
`?theme=light`, `?theme=dark`, or `?theme=terminal` to the URL. The native
`d` shortcut toggles HLC Light / HLC Dark and, from Terminal, exits to HLC
Dark; the choice is persisted across reloads. The switcher is hidden in
print/export.

## Verification

`scripts/verify-deck.mjs` starts Slidev and uses `playwright-core` with an
existing Chromium build. It checks page errors, horizontal overflow and
viewport clipping and writes screenshots. The local Chromium executable is
`/home/scutigliani/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome`
(with a fallback to Chromium 1248); override it with `CHROMIUM_PATH` if needed.

```bash
node scripts/verify-deck.mjs --all --themes light,dark,terminal --clicks 99 --out /tmp/opencode/miniple-slidev-shots
node scripts/verify-deck.mjs --slides 1,4,11 --themes light,dark,terminal --clicks 99
node scripts/verify-deck.mjs --slides 1 --check-theme
```

`--clicks N` sets the animation step for the capture (default 99 shows every
slide at its final state); `--all` expects the full 21-slide deck. `--check-theme`
exercises the theme switcher, `?theme=` query override, reload persistence,
native `d` behavior and localStorage; pass `--url` to target an already-running
server with SPA fallback.
For the final static build, the audit was `npm run build`, a smoke test of
`dist/` served with `python3 -m http.server 4173 --directory dist` on `/` and
`/?theme=terminal` (layout present, no page errors, terminal class applied),
and `--all` producing 63 screenshots (21 slides × 3 themes) with no overflow
or page errors.

`dist/` must be served over HTTP: opening `dist/index.html` directly with
`file://` fails because the built asset URLs are absolute and browser file
rules block them. `python3 -m http.server` has no SPA fallback, so use a
server with history fallback if you need deep links to individual slides.

## PDF export limitation

`npx slidev export slides.md --format pdf --output /tmp/opencode/miniple-slidev.pdf`
does not run in this environment: Slidev's exporter is powered by Playwright
and fails with `The exporting for Slidev is powered by Playwright, please
install it via npm i -D playwright-chromium`. Only `playwright-core` (used by
the verification script) and a Chromium binary are installed. The static HTML
build in `dist/` is the deliverable; PDF export can be enabled by installing
`playwright-chromium` and rerunning the command (the theme switcher is hidden
in print/export, and the HLC footer is hidden on cover, section and end slides).
