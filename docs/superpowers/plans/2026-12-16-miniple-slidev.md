# MiniPLE Slidev Deck Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the 21-slide, three-theme HTML Slidev version of the MiniPLE Challenge presentation in `presentation/miniple-slidev/`, with animated Vue figures and verified scientific wording.

**Architecture:** A Slidev deck using copied `hlc-slidev` theme assets, a small theme-switching layer (HLC Light, HLC Dark via `html.dark`, MiniPLE Terminal via `html.theme-terminal`), semantic CSS variables shared by all animated Vue components, and a TypeScript data module holding the report numbers. Static `dist/` is generated locally and verified with Playwright/Chromium screenshots.

**Tech Stack:** Slidev (`@slidev/cli`, `@slidev/theme-default`), Vue 3 SFCs, TypeScript, CSS custom properties, Node/npm, `playwright-core` with existing Chromium for verification.

**Spec:** `docs/superpowers/specs/2026-12-16-miniple-slidev-design.md`

## Global Constraints

- Work only inside `presentation/miniple-slidev/` plus the design/plan docs and deck README; never modify `presentation/MiniPLE-Challenge-2026.pptx`, `baselines/`, data, checkpoints, report or ledger.
- Presentation content is in English; speaker notes include one `[click]` line per animation step.
- Exactly 21 slides, three sections: Task & Data / SFT / Evaluation.
- Themes: HLC Light default, HLC Dark via `html.dark`, MiniPLE Terminal via `html.theme-terminal`; toggle plus `t` key plus `?theme=light|dark|terminal`; hidden in print.
- Scientific wording must follow the approved spec: seed 1337 separate from five-seed means; general-text CE +29–33%, not “30–34% forgetting”; factorial is post-hoc, one seed, embed interaction CI includes zero; human judge calibration caveats; judge metrics are estimates.
- Never commit `node_modules/` or `dist/`; never use `git add -A` because unrelated untracked files exist.
- Verify each task by building and/or screenshotting the affected slides in all three themes with Chromium at `/home/scutigliani/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome` (fallback `chromium-1248`).

## Review Focus

- Changing theme while on an animated slide must keep the current click step and all figure colors/contrast; test every theme on slides with tables and SVG labels.
- Query-string theme selection must override localStorage on first load so screenshot/export is deterministic.
- Print/export must not show the theme-switch control and must still render terminal-theme colors when selected.
- Numbers must never drift between slides or themes; all figures import one `data/report.ts` source.
- Long tokens and negative margins in terminal-inspired framing must not clip content or footer; check overflow programmatically and visually.

---

### Task 1: Scaffold Slidev deck and verification harness

**Files:**
- Create: `presentation/miniple-slidev/package.json`
- Create: `presentation/miniple-slidev/.gitignore`
- Create: `presentation/miniple-slidev/slides.md` (temporary starter)
- Create: `presentation/miniple-slidev/README.md`
- Copy via `hlc-slidev/scripts/new-deck.sh`: `style.css`, `global-bottom.vue`, `public/*` into `presentation/miniple-slidev/`
- Create: `presentation/miniple-slidev/scripts/verify-deck.mjs`

**Interfaces:**
- Produces npm scripts: `dev`, `build`, `verify`; deck entry `slides.md`; verification CLI accepts `--slides 1,4,8` or `--all`, `--themes light,dark,terminal`, `--clicks N`, `--out /tmp/opencode/miniple-slidev-shots`.
- Produces `verify-deck.mjs` helper exports/arguments used by later tasks: launches `npx slidev slides.md --port 3051`, connects with `playwright-core` and Chromium executable, captures screenshots, fails on page errors or horizontal overflow.

- [ ] **Step 1: Copy HLC theme assets and scaffold package**

Run from repo root:
```bash
mkdir -p presentation/miniple-slidev
bash /tmp/opencode/hlc-slidev/scripts/new-deck.sh presentation/miniple-slidev slides.md
```
Record `git -C /tmp/opencode/hlc-slidev rev-parse --short HEAD` in `README.md` provenance.

- [ ] **Step 2: Write package.json and .gitignore**

`package.json` includes scripts:
```json
{
  "scripts": {
    "dev": "slidev slides.md",
    "build": "slidev build slides.md",
    "verify": "node scripts/verify-deck.mjs"
  },
  "devDependencies": {
    "@slidev/cli": "latest",
    "@slidev/theme-default": "latest",
    "playwright-core": "latest"
  }
}
```
`.gitignore` ignores `node_modules/`, `dist/`, `.slidev/`, `*.log`.

- [ ] **Step 3: Write initial verification script**

`scripts/verify-deck.mjs` must:
- find Chromium via `CHROMIUM_PATH` env or the two cache paths above;
- spawn `npx slidev slides.md --port 3051` in deck dir, wait for `http://127.0.0.1:3051`;
- map each slide URL as `/{slide}?theme={theme}&clicks={clicks}`;
- wait for `.slidev-layout`, assert no `pageerror`, assert document horizontal overflow (`scrollWidth <= clientWidth + 1`) and no element with `getBoundingClientRect().right > viewportWidth + 2` or `.left < -2` outside hidden/print nodes;
- save screenshots named `{theme}-s{NN}.png` and optional contact sheets not required;
- terminate server/browser cleanly even on failure.

- [ ] **Step 4: Verify build and starter capture**

Run:
```bash
cd presentation/miniple-slidev
npm install
npm run build
node scripts/verify-deck.mjs --slides 1 --themes light,dark,terminal --out /tmp/opencode/miniple-slidev-shots
```
Expected: build exits 0; three PNGs exist; no overflow/page errors.

- [ ] **Step 5: Commit scaffold only**

```bash
git add presentation/miniple-slidev docs/superpowers/specs/2026-12-16-miniple-slidev-design.md docs/superpowers/plans/2026-12-16-miniple-slidev.md
git commit -m "chore: scaffold three-theme Slidev deck"
```

---

### Task 2: Implement three-theme system and toggle

**Files:**
- Modify: `presentation/miniple-slidev/style.css`
- Create: `presentation/miniple-slidev/global-top.vue`
- Create: `presentation/miniple-slidev/components/ThemeSwitch.vue`
- Modify: `presentation/miniple-slidev/global-bottom.vue` only if needed for terminal footer variant

**Interfaces:**
- Theme values: `'light' | 'dark' | 'terminal'`.
- `ThemeSwitch.vue` exposes no props; applies classes on `document.documentElement`: light = neither `dark` nor `theme-terminal`; dark = `dark`; terminal = `theme-terminal` (remove `dark`).
- URL query `theme` wins on load; otherwise localStorage key `miniple-theme`; default `light`.
- Keyboard `t` cycles light → dark → terminal; buttons are clickable with labels `HLC Light`, `HLC Dark`, `Terminal`; print hides `.theme-switch`; sync active button if native `d` toggles `html.dark` via MutationObserver.

- [ ] **Step 1: Add semantic CSS variables and terminal overrides**

Extend `style.css` with `--deck-bg`, `--deck-fg`, `--deck-muted`, `--deck-card`, `--deck-border`, `--deck-accent`, `--deck-accent-2`, `--deck-ok`, `--deck-bad`, `--deck-mono`; keep HLC official light/dark values. Under `html.theme-terminal` set background `#040A06`, foreground `#ecfdf3`, muted `#8fb39a`, card `#0A1A0F`, border `#2D6B43`, accent `#33FF66`, accent2 `#2D6B43`, ok `#33FF66`, bad `#ff6b6b`, mono font stack. Override `.slidev-layout`, `.hlc-cover`, footer `.hlc-footer`, `.cite`, `.card`, `.banner` for terminal theme and ensure cover stripes/logos remain visible.

- [ ] **Step 2: Implement ThemeSwitch and global mounting**

Create `global-top.vue` rendering `<ThemeSwitch />`; create `components/ThemeSwitch.vue` with a compact top-right pill (height ≤ 24px, does not overlap content), `aria-label`, print hiding, query/localStorage logic, keydown listener with cleanup, MutationObserver cleanup. Use CSS variables for colors so all three themes style the pill.

- [ ] **Step 3: Add a theme verification slide check**

Add temporary/test content slide to `slides.md` with a title and card; run verification for that slide in all three themes. Add a small browser assertion in `verify-deck.mjs` (`--check-theme`) that loads `?theme=terminal`, checks `html.classList.contains('theme-terminal')`, clicks `HLC Dark` and checks `dark`, then sends `t` and checks cycle. Run:
```bash
node scripts/verify-deck.mjs --slides 2 --themes light,dark,terminal --check-theme
```
Expected: assertions pass and three screenshots show distinct palettes with readable text.

- [ ] **Step 4: Commit theme system**

```bash
git add presentation/miniple-slidev/style.css presentation/miniple-slidev/global-top.vue presentation/miniple-slidev/components/ThemeSwitch.vue presentation/miniple-slidev/global-bottom.vue presentation/miniple-slidev/scripts/verify-deck.mjs presentation/miniple-slidev/slides.md
git commit -m "feat: add HLC light/dark and terminal theme switch"
```

---

### Task 3: Create report data module and Part 1 slides

**Files:**
- Create: `presentation/miniple-slidev/data/report.ts`
- Create: `presentation/miniple-slidev/components/TerminalDemo.vue`
- Create: `presentation/miniple-slidev/components/ModelDiagram.vue`
- Create: `presentation/miniple-slidev/components/DataFunnel.vue`
- Create: `presentation/miniple-slidev/components/ChatMask.vue`
- Modify: `presentation/miniple-slidev/slides.md` (slides 1–8)

**Interfaces:**
- `data/report.ts` exports `model`, `pipeline`, `sft`, `devCurves`, `sftImpact`, `metrics`, `judge`, `seeds`, `factorial`, `ifeval` with exact report values.
- All figure components accept `withDefaults(defineProps<{ step?: number }>(), { step: 0 })` and use unscoped CSS variable blocks plus scoped layout, following `hlc-slidev` conventions.

- [ ] **Step 1: Populate data/report.ts from canonical results**

Include:
- model: 146,496,016 params; 18 layers; 2048 context; 49,999,872,000 pretraining tokens.
- pipeline: NL2Bash train 8,090; ALFA train 40,639; raw 48,729; eval barrier 6,894; strict decontamination 1,449; duplicates 4,725; clean 35,661; curated 27,899 / 489,884 tokens; control 24,777 / 489,875 tokens; ALFA test 300.
- devCurves seed 1337 points (assistant-token thousands, CE): curated `[49.7,1.683721], [106.4,1.402362], [162.1,1.261347], [217.6,1.206791], [274.7,1.167443], [331.3,1.104573], [388.4,1.063435], [443.9,1.034364], [488.9,1.026832]`; control `[56.5,1.440212], [120.3,1.277096], [183.7,1.168689], [247.3,1.102366], [311.0,1.042002], [374.0,0.998567], [436.2,0.967883], [487.3,0.959905]`.
- sftImpact: base embed 2.0%, curated seed1337 27.0%, control seed1337 26.4%; 5-seed means 25.20% / 23.95%; L2 CE base 2.79965, curated 3.73441, control 3.61988; HellaSwag base 39.07, curated 35.69, control 35.94.
- metrics rows: Exact, Template, Syntax, Masked CE, icalfa with `what` and `misses` text from spec.
- judge: gold 299/300; embed bash2 255/300, rotated 10/300; tfidf bash2 197/300, rotated 2/300; calibration n=100, κ embed 0.539, tfidf 0.552, precision embed 58.4%, human estimates curated 19.1 / control 28.3.
- seeds: curated `[27.00,26.00,23.67,24.67,24.67]`, control `[26.42,20.00,23.67,24.00,25.67]`, means 25.20/23.95, diff +1.25 pp CI [-1.82,+4.32], p=.36.
- factorial arms embed/ALFA CE: control 26.42/0.9026, cap-only 24.00/0.9336, quality-only 24.00/0.8874, curated 27.00/0.9407; interactions embed +5.35 [-2.34,+13.04], tfidf +9.69 [+3.11,+16.61], CE +0.0250 [+0.0046,+0.0459].
- ifeval: base 13.5, curated 13.0, control 13.3, echo floor 25.0.

- [ ] **Step 2: Implement TerminalDemo.vue**

`clicks: 3`. Step 0 shows request `"find all files larger than 10 MB in the current directory"` in terminal card; click 1 reveals two valid alternatives; click 2 reveals incorrect `du` attempt marked ✗; click 3 shows Docker execution comparison panel with gold/valid-alternative check. Draw command text monospace; animate cursor/reveal only on active step; stable layout.

- [ ] **Step 3: Implement ModelDiagram.vue**

`clicks: 2`. Step 0 shows central model node; click 1 reveals callouts 146,496,016 parameters / 18 layers / 2,048-token context / pre-trained on 50B tokens (49,999,872,000); click 2 reveals pipeline SFT → Evaluation. Use exact data from module.

- [ ] **Step 4: Implement DataFunnel.vue**

`clicks: 5`. Steps reveal sources (NL2Bash 8,090 + InterCode-ALFA 40,639 → 48,729), eval barrier −6,894, strict decontamination −1,449, duplicates −4,725, clean pool 35,661, then two arms 27,899 / 489,884 vs 24,777 / 489,875. Final note: tests never used for training or selection.

- [ ] **Step 5: Implement ChatMask.vue**

`clicks: 3`. Render token chips for `<|bos|><|user_start|>Write a bash command for: {natural_language_request}<|user_end|><|assistant_start|>{command}<|assistant_end|>`. Click 1 dims prompt/control tokens; click 2 highlights assistant command tokens and `<|assistant_end|>` as supervised; click 3 reveals training settings summary (1 epoch, batch 32, AdamW 1e-4 / Muon 2e-4, BF16, RTX 3090, ~0.06–0.08 GPU-h/run).

- [ ] **Step 6: Write slides 1–8 in slides.md**

Cover (layout cover, HLC assets, authors `Simone Mazzi – Luca Scutigliani – Alessio Marini`, English title), roadmap, divider Part 1 · Task & Data, 4 content slides, all with `kicker`, claim title, component, `.cite` and English speaker notes with `[click]` lines.

- [ ] **Step 7: Verify Part 1 in three themes**

Run:
```bash
npm run build
node scripts/verify-deck.mjs --slides 1,2,3,4,5,6,7,8 --themes light,dark,terminal --clicks 99
```
Expected: build passes; no overflow; inspect screenshots for legibility/contrast; fix before commit.

- [ ] **Step 8: Commit Part 1**

```bash
git add presentation/miniple-slidev/data/report.ts presentation/miniple-slidev/components/TerminalDemo.vue presentation/miniple-slidev/components/ModelDiagram.vue presentation/miniple-slidev/components/DataFunnel.vue presentation/miniple-slidev/components/ChatMask.vue presentation/miniple-slidev/slides.md
git commit -m "feat: add task and data section with animated figures"
```

---

### Task 4: Build Part 2 SFT slides and figures

**Files:**
- Create: `presentation/miniple-slidev/components/DevCurves.vue`
- Create: `presentation/miniple-slidev/components/SftSummary.vue`
- Modify: `presentation/miniple-slidev/slides.md` (slides 9–12)

**Interfaces:**
- Both components consume `devCurves` / `sftImpact` from `data/report.ts`.
- `DevCurves.vue` `clicks: 3`; `SftSummary.vue` `clicks: 3`.

- [ ] **Step 1: Implement DevCurves.vue**

SVG path chart with shared axes (x 0–500k assistant tokens, y 1.0–1.75 CE). Step 1 draws curated curve, step 2 draws control curve, step 3 highlights the persistent gap and final labels `Curated 1.027`, `Control 0.960`; use CSS `d`/dash animation that starts only when active and respects reduced motion. Include axis labels and lower-is-better note.

- [ ] **Step 2: Implement SftSummary.vue**

Bar comparison base 2.0%, curated 27.0%, control 26.4% (seed 1337); click 1 bars, click 2 five-seed means 25.2% / 24.0% and CI note, click 3 forgetting panel: frozen general-text CE 2.80 → 3.62–3.73 (+29–33%) and HellaSwag 39.1% → ~36%. Do not label this “30–34% forgetting”.

- [ ] **Step 3: Write slides 9–12**

Divider Part 2 · SFT; controlled setup slide (curated 872 updates / 0.079 GPU-h; control 775 / 0.061 GPU-h; same hyperparams/seed; replay 20 updates in notes/footnote); DevCurves slide; SftSummary slide. Add speaker notes and cite footer lines.

- [ ] **Step 4: Verify Part 2**

Run:
```bash
npm run build
node scripts/verify-deck.mjs --slides 9,10,11,12 --themes light,dark,terminal --clicks 99
```
Expected: curves/labels do not clip; text stays within margins; all themes readable.

- [ ] **Step 5: Commit Part 2**

```bash
git add presentation/miniple-slidev/components/DevCurves.vue presentation/miniple-slidev/components/SftSummary.vue presentation/miniple-slidev/slides.md
git commit -m "feat: add SFT section with animated training and retention charts"
```

---

### Task 5: Build Evaluation metrics and judge-calibration slides

**Files:**
- Create: `presentation/miniple-slidev/components/MetricLadder.vue`
- Create: `presentation/miniple-slidev/components/JudgeCalibration.vue`
- Modify: `presentation/miniple-slidev/slides.md` (slides 13–15)

**Interfaces:**
- Both consume `metrics` / `judge` from `data/report.ts`.
- `MetricLadder.vue` `clicks: 5`; `JudgeCalibration.vue` `clicks: 3`.

- [ ] **Step 1: Implement MetricLadder.vue**

Five click-driven cards (Exact, Template, Syntax, Masked CE, icalfa), each showing what it measures and what it misses; dim not-yet-revealed cards; step 5 shows a one-line ladder verdict: static match → execution judge.

- [ ] **Step 2: Implement JudgeCalibration.vue**

Click 1 shows oracle validation matrix from Linux reference: gold 299/300 for both; `bash2` embed 255/300 vs TF-IDF 197/300; rotated embed 10/300 vs TF-IDF 2/300. Click 2 shows human calibration 100 cases, 2 annotators, κ 0.54 embed / 0.55 TF-IDF, precision embed 58.4%. Click 3 shows human-estimated accuracy curated 19.1% vs control 28.3% (post-hoc, wide intervals) and the takeaway “judges are estimates, not ground truth”.

- [ ] **Step 3: Write slides 13–15**

Divider Part 3 · Evaluation; MetricLadder slide; JudgeCalibration slide; notes per click, cites.

- [ ] **Step 4: Verify Evaluation part 1**

Run:
```bash
npm run build
node scripts/verify-deck.mjs --slides 13,14,15 --themes light,dark,terminal --clicks 99
```
Expected: table/cards fit; no clipped text in terminal theme; contrast passes.

- [ ] **Step 5: Commit evaluation metrics/judge**

```bash
git add presentation/miniple-slidev/components/MetricLadder.vue presentation/miniple-slidev/components/JudgeCalibration.vue presentation/miniple-slidev/slides.md
git commit -m "feat: add evaluation metrics and judge calibration slides"
```

---

### Task 6: Build Evaluation seeds, factorial and IFEval slides

**Files:**
- Create: `presentation/miniple-slidev/components/SeedScatter.vue`
- Create: `presentation/miniple-slidev/components/FactorialMatrix.vue`
- Create: `presentation/miniple-slidev/components/IfEvalChart.vue`
- Modify: `presentation/miniple-slidev/slides.md` (slides 16–18)

**Interfaces:**
- Consume `seeds`, `factorial`, `ifeval` from `data/report.ts`.
- `SeedScatter.vue` `clicks: 3`; `FactorialMatrix.vue` `clicks: 3`; `IfEvalChart.vue` `clicks: 2`.

- [ ] **Step 1: Implement SeedScatter.vue**

Plot five seed accuracies per arm, step 1 scatter, step 2 means 25.20% vs 23.95%, step 3 bracket `+1.25 pp [−1.82, +4.32]` and zero line `p = 0.36`, with note `seed 1337: 27.0% vs 26.4%`; do not imply a win.

- [ ] **Step 2: Implement FactorialMatrix.vue**

2×2 grid columns utility cap No/Yes, rows quality filters No/Yes with cells Control / Cap-only / Quality-only / Curated; click 1 reveal labels, click 2 reveal embed and ALFA CE values, click 3 reveal interactions (embed +5.4 pp [−2.3,+13.0]; TF-IDF +9.7 pp [+3.1,+16.6]) and verdict “combination recovers ALFA function vs components; not a win over control; post-hoc, 1 seed”.

- [ ] **Step 3: Implement IfEvalChart.vue**

Click 1 bars base 13.5%, curated 13.0%, control 13.3%; click 2 dashed echo floor 25.0% and verdict “Bash specialist, not general instruction follower”.

- [ ] **Step 4: Write slides 16–18**

Add slides with claim titles, components, speaker notes, cites.

- [ ] **Step 5: Verify Evaluation part 2**

Run:
```bash
npm run build
node scripts/verify-deck.mjs --slides 16,17,18 --themes light,dark,terminal --clicks 99
```
Expected: scatter/CI labels do not overlap, matrix text readable in all themes, IFEval labels fit.

- [ ] **Step 6: Commit evaluation results**

```bash
git add presentation/miniple-slidev/components/SeedScatter.vue presentation/miniple-slidev/components/FactorialMatrix.vue presentation/miniple-slidev/components/IfEvalChart.vue presentation/miniple-slidev/slides.md
git commit -m "feat: add seed, factorial and IFEval evaluation slides"
```

---

### Task 7: Closing slides, conclusion cards and notes audit

**Files:**
- Create: `presentation/miniple-slidev/components/ConclusionCards.vue`
- Modify: `presentation/miniple-slidev/slides.md` (slides 19–21)
- Modify: `presentation/miniple-slidev/README.md`

**Interfaces:**
- `ConclusionCards.vue` `clicks: 3`; closes on slide 19; slides 20–21 static future/thank-you.

- [ ] **Step 1: Implement ConclusionCards.vue**

Three cards revealed one click each: (1) SFT works: 2% → ~24–27% across 5 seeds/arms; (2) curated vs control: no significant functional difference, final diff +1.25 pp CI crosses zero; (3) specialization costs retention: general-text CE +29–33%, HellaSwag lower. Accent border on main contribution; use status ✓/✗ semantically.

- [ ] **Step 2: Write slides 19–21**

Conclusions; Limits and next steps (public tests, lexical-only decontamination, judge moderate human agreement, post-hoc 1-seed factorial; reasoning-before-command, more epochs/seeds, learned reranker; label 2-epoch runs preliminary); Thank you slide with end layout. Add English speaker notes for all 21 slides and ensure every `clicks:` frontmatter matches number of animations.

- [ ] **Step 3: Audit notes and slide count**

Run a local check that `slides.md` contains 21 `---` slide separators (22 boundary delimiters or parse via Slidev), every slide has notes except cover/end optional, and frontmatter `clicks` matches component steps. Verify:
```bash
node scripts/verify-deck.mjs --all --themes light,dark,terminal --clicks 99
```
Expected: 63 screenshots, zero page errors/overflow.

- [ ] **Step 4: Commit closing slides**

```bash
git add presentation/miniple-slidev/components/ConclusionCards.vue presentation/miniple-slidev/slides.md presentation/miniple-slidev/README.md
git commit -m "feat: add conclusions, limits and closing slides"
```

---

### Task 8: Final verification, static build and documentation

**Files:**
- Modify: `presentation/miniple-slidev/README.md`
- Modify: `docs/superpowers/specs/2026-12-16-miniple-slidev-design.md` status line to implemented
- Create: `presentation/miniple-slidev/dist/` (ignored build artifact)

**Interfaces:**
- README documents `npm install`, `npm run dev`, `npm run build`, theme switch (buttons / `t` / `?theme=`), verification script, Chromium path note, and source `hlc-slidev` commit.

- [ ] **Step 1: Generate final static build**

Run:
```bash
cd presentation/miniple-slidev
npm run build
```
Expected: `dist/index.html` and assets exist; build exit 0.

- [ ] **Step 2: Serve and smoke-test built HTML**

Serve `dist/` with `python3 -m http.server 4173` in background; use Playwright/Chromium to load `/` and `/?theme=terminal`, assert layout `.slidev-layout` appears, no page errors, theme class applied; stop server.

- [ ] **Step 3: Run full screenshot audit and inspect contact sheets**

Run:
```bash
node scripts/verify-deck.mjs --all --themes light,dark,terminal --clicks 99 --out /tmp/opencode/miniple-slidev-shots
```
Build contact sheets for each theme and visually inspect: no clipped text, no footer overlap, no theme-switch overlap, consistent colors; fix any issue found and rerun.

- [ ] **Step 4: Attempt PDF export or document limitation**

If Chromium/Playwright integration permits, export PDF to `/tmp/opencode/miniple-slidev.pdf` with `npx slidev export slides.md --format pdf --output /tmp/opencode/miniple-slidev.pdf` (or a Playwright print wrapper) and verify pages exist. If unavailable in this environment, document exact limitation in README; static HTML remains the deliverable.

- [ ] **Step 5: Commit final docs**

```bash
git add presentation/miniple-slidev/README.md docs/superpowers/specs/2026-12-16-miniple-slidev-design.md
git commit -m "docs: document Slidev deck themes and verification"
```
