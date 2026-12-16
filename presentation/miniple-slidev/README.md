# MiniPLE Challenge — Slidev presentation

HTML version of `MiniPLE-Challenge-2026.pptx`, built with Slidev and the
[hlc-slidev](https://github.com/DanieleSavino/hlc-slidev) HLC Lab / Sapienza
theme (upstream commit `0f9d033`).

## Commands

```bash
npm install
npm run dev       # live presentation at http://localhost:3030
npm run build     # static HTML build in dist/
npm run verify    # browser checks and screenshots
```

## Themes

The deck ships with three selectable themes:

- **HLC Light** (default) — official HLC / Sapienza light theme;
- **HLC Dark** — HLC theme in dark mode;
- **MiniPLE Terminal** — the original dark-green terminal identity.

Use the small switcher in the top-right corner, press `t` to cycle, or add
`?theme=light`, `?theme=dark`, or `?theme=terminal` to the URL. The native
`d` shortcut still toggles HLC Light / HLC Dark. The switcher is hidden in
print/export.

## Verification

`scripts/verify-deck.mjs` starts Slidev and uses `playwright-core` with an
existing Chromium build (override with `CHROMIUM_PATH`). It checks page errors
and horizontal overflow and writes screenshots:

```bash
node scripts/verify-deck.mjs --all --themes light,dark,terminal --clicks 99 --out /tmp/opencode/miniple-slidev-shots
```

The deck is based on `docs/sft/report.md` and the experiment ledger; the
original `presentation/MiniPLE-Challenge-2026.pptx` is left untouched.
