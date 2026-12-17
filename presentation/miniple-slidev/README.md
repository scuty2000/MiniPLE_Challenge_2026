# MiniPLE Challenge — Slidev presentation

HTML version of `MiniPLE-Challenge-2026.pptx`, built with
[Slidev](https://sli.dev) and a custom dark terminal theme (dark green on
black, monospace). The original PPTX and the frozen workbook references are
left untouched.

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
2. **Part 1 — Task & Data** (slides 3–7): execution example, 50B base model,
   curated vs control hypothesis, data funnel
3. **Part 2 — SFT** (slides 8–12): training format and assistant-only chat
   mask, controlled setup, dev CE curves, functional pass rate and retention
   summary
4. **Part 3 — Evaluation** (slides 13–18): metric ladder, judge validation and
   human calibration, five-seed replication, post-hoc factorial, IFEval
5. **Closing** (slides 19–21): conclusion cards, limits & next steps, thank you

## Presenter split (7 / 7 / 7)

The deck is divided into three equal speaker blocks for the three presenters:

- **Segment 1 — slides 1–7**: cover, roadmap and Part 1 (Task & Data);
- **Segment 2 — slides 8–14**: Part 2 (training format, controlled setup, dev
  curves, summary) plus the Part 3 opener with the metric ladder;
- **Segment 3 — slides 15–21**: judge validation, five-seed replication,
  post-hoc factorial, IFEval, conclusions, limits and thank-you.

Animated figures are Vue components in `components/` driven by click steps
(`:step="$clicks"`); speaker notes include matching `[click]` cues. The cover
also plays a self-running terminal window (`components/CoverTerminal.vue`):
30 natural-language requests from the dataset are queued in a continuous
scrolling log — each request is typed at the prompt, translated to a bash
command (shown with a tab-completion suggestion) and followed by a short
illustrative output. The sequence restarts every time slide 1 becomes active
and jumps straight to the first completed example under reduced motion. The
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

## Theme

The deck uses a single dark terminal theme (dark green on black, monospace
headings, grid background). There is no theme switcher and no theme query
parameter. Press `d` only if you want Slidev's native light/dark color schema;
the deck's own styling stays terminal.

## Verification

`scripts/verify-deck.mjs` starts Slidev and uses `playwright-core` with an
existing Chromium build. It checks page errors, horizontal overflow and
viewport clipping and writes screenshots. The local Chromium executable is
`/home/scutigliani/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome`
(with a fallback to Chromium 1248); override it with `CHROMIUM_PATH` if needed.

```bash
node scripts/verify-deck.mjs --all --clicks 99 --out /tmp/opencode/miniple-slidev-shots
node scripts/verify-deck.mjs --slides 1,4,11 --clicks 99
```

`--clicks N` sets the animation step for the capture (default 99 shows every
slide at its final state); `--all` expects the full 21-slide deck; pass
`--url` to target an already-running server with SPA fallback. Captures run
with `prefers-reduced-motion: reduce`, so the cover terminal is captured in
its final state.
For the final static build, the audit was `npm run build`, a smoke test of
`dist/` served with `python3 -m http.server 4173 --directory dist` on `/`
(layout present, no page errors), and `--all` producing 21 screenshots with no
overflow or page errors.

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
`playwright-chromium` and rerunning the command (the footer is hidden on
cover, section and end slides).
