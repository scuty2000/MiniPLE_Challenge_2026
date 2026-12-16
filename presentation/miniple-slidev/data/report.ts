/**
 * Numbers and labels shown in the deck. Source of truth:
 *   docs/sft/report.md (Tables III, VIII, IX, XI–XIV-i, XX–XXII)
 *   docs/sft/experiment-ledger.md
 *   docs/sft/eval/seed_summary.json
 *   docs/sft/eval/proxy_rescore.json (primary factorial proxy re-score)
 *   eval_nl2bash/results/phase1/ and results/calibration/
 * docs/sft/factorial/results.json contains the legacy-endpoint factorial
 * numbers, not the primary proxy re-score used on the slides.
 * Keep presentation rounding here so slides and figures cannot drift apart.
 */

export const model = {
  parameters: 146_496_016,
  parametersLabel: '146,496,016',
  layers: 18,
  contextTokens: 2048,
  contextLabel: '2,048',
  pretrainingTokens: 49_999_872_000,
  pretrainingLabel: '50B',
} as const

export const pipeline = {
  nl2bashTrain: 8090,
  alfaTrain: 40639,
  rawPool: 48729,
  removals: [
    { id: 'barrier', label: 'Evaluation barrier', count: 6894, note: 'retired validation + exclusion ids and near copies' },
    { id: 'strict', label: 'Strict decontamination', count: 1449, note: 'exact/near prompt and command matches against tests' },
    { id: 'dupes', label: 'Duplicates', count: 4725, note: 'same normalized pair across sources' },
  ],
  cleanPool: 35661,
  curated: { label: 'Curated', examples: 27899, examplesLabel: '27,899', tokens: 489884, tokensLabel: '489,884' },
  control: { label: 'Control', examples: 24777, examplesLabel: '24,777', tokens: 489875, tokensLabel: '489,875' },
  alfaTestTasks: 300,
} as const

export const sft = {
  format: [
    { text: '<|bos|>', role: 'control' },
    { text: '<|user_start|>', role: 'control' },
    { text: 'Write a bash command for: {request}', role: 'prompt' },
    { text: '<|user_end|>', role: 'control' },
    { text: '<|assistant_start|>', role: 'control' },
    { text: '{command}', role: 'answer' },
    { text: '<|assistant_end|>', role: 'answer' },
  ],
  settings: [
    '1 epoch; no packing',
    'batch 32 (micro 8 × accum 4)',
    'AdamW 1e-4 · Muon 2e-4',
    'BF16 · RTX 3090',
  ],
  costLabel: '~0.06–0.08 GPU-h per run',
  curated: { updates: 872, executed: 892, replayUpdates: 20, gpuHours: 0.0793, examples: 27899, tokens: 489884 },
  control: { updates: 775, executed: 775, replayUpdates: 0, gpuHours: 0.0614, examples: 24777, tokens: 489875 },
  seed: 1337,
} as const

export const devCurves = {
  // x = assistant tokens seen (thousands), y = held-out masked assistant CE
  curated: [
    { x: 49.7, ce: 1.683721 },
    { x: 106.4, ce: 1.402362 },
    { x: 162.1, ce: 1.261347 },
    { x: 217.6, ce: 1.206791 },
    { x: 274.7, ce: 1.167443 },
    { x: 331.3, ce: 1.104573 },
    { x: 388.4, ce: 1.063435 },
    { x: 443.9, ce: 1.034364 },
    { x: 488.9, ce: 1.026832 },
  ],
  control: [
    { x: 56.5, ce: 1.440212 },
    { x: 120.3, ce: 1.277096 },
    { x: 183.7, ce: 1.168689 },
    { x: 247.3, ce: 1.102366 },
    { x: 311.0, ce: 1.042002 },
    { x: 374.0, ce: 0.998567 },
    { x: 436.2, ce: 0.967883 },
    { x: 487.3, ce: 0.959905 },
  ],
  finalCurated: 1.027,
  finalControl: 0.960,
} as const

export const sftImpact = {
  base: {
    embed: 2.0,
    embedRaw: '6/300',
    l2Ce: 2.79965,
    hellaswag: 39.07,
  },
  curated: {
    embedSeed1337: 27.0,
    embedSeed1337Raw: '81/300',
    embedFiveSeed: 25.20,
    embedFiveSeedSd: 1.30,
    l2Ce: 3.73441,
    l2IncreasePct: 33.39,
    hellaswag: 35.69,
  },
  control: {
    embedSeed1337: 26.42,
    embedSeed1337Label: '26.4%',
    embedSeed1337Raw: '79/299',
    embedFiveSeed: 23.95,
    embedFiveSeedSd: 2.49,
    l2Ce: 3.61988,
    l2IncreasePct: 29.30,
    hellaswag: 35.94,
  },
} as const

export const metrics = [
  {
    id: 'exact',
    label: 'Exact',
    what: 'The command is identical to the gold answer',
    misses: 'Correct commands written differently',
  },
  {
    id: 'template',
    label: 'Template',
    what: 'Same bashlint syntactic tree (args ignored)',
    misses: 'Wrong arguments; utilities outside the grammar (51/300 gold)',
  },
  {
    id: 'syntax',
    label: 'Syntax',
    what: 'Bash can parse the command',
    misses: 'Whether the command does the right thing',
  },
  {
    id: 'masked-ce',
    label: 'Masked CE',
    what: 'Assistant-token loss on held-out tasks',
    misses: 'Functional correctness; judges likelihood, not execution',
  },
  {
    id: 'icalfa',
    label: 'icalfa',
    what: 'Runs the command in Docker and compares filesystem state and output with gold',
    misses: 'Formulation differences; judge noise and errors',
  },
] as const

export const judge = {
  oracle: {
    gold: { embed: '299/300', tfidf: '299/300' },
    alt: { embed: '255/300', tfidf: '197/300', embedLabel: '85.0%', tfidfLabel: '65.7%' },
    rotated: { embed: '10/300', tfidf: '2/300', embedLabel: '3.3%', tfidfLabel: '0.7%' },
  },
  calibration: {
    units: 100,
    annotators: 2,
    kappaEmbed: 0.539,
    kappaTfidf: 0.552,
    kappaEmbedLabel: '0.54',
    kappaTfidfLabel: '0.55',
    precisionEmbed: 58.4,
    precisionEmbedLabel: '58.4%',
    humanEstimateCurated: 19.1,
    humanEstimateControl: 28.3,
    humanCiCurated: '[11.0, 27.4]',
    humanCiControl: '[19.0, 39.3]',
    humanDiff: 9.2,
    judgeCurated: 27.0,
    judgeControl: 26.4,
  },
} as const

export const seeds = {
  ids: [1337, 1338, 1339, 1340, 1341],
  curated: [27.0, 26.0, 23.67, 24.67, 24.67],
  control: [26.42, 20.0, 23.67, 24.0, 25.67],
  curatedMean: 25.20,
  controlMean: 23.95,
  curatedSd: 1.30,
  controlSd: 2.49,
  diff: 1.25,
  ci: [-1.82, 4.32] as [number, number],
  p: 0.36,
  seed1337Curated: 27.0,
  seed1337Control: 26.4,
} as const

export const factorial = {
  arms: [
    { id: 'control', label: 'Control', quality: false, cap: false, embed: 26.42, embedLabel: '26.4%', alfaCe: 0.9026 },
    { id: 'cap_only', label: 'Cap-only', quality: false, cap: true, embed: 24.0, embedLabel: '24.0%', alfaCe: 0.9336 },
    { id: 'quality_only', label: 'Quality-only', quality: true, cap: false, embed: 24.0, embedLabel: '24.0%', alfaCe: 0.8874 },
    { id: 'curated', label: 'Curated', quality: true, cap: true, embed: 27.0, embedLabel: '27.0%', alfaCe: 0.9407 },
  ],
  interactions: [
    { label: 'Embed', delta: '+5.4 pp', ci: '[-2.3, +13.0]', crossesZero: true },
    { label: 'TF-IDF', delta: '+9.7 pp', ci: '[+3.1, +16.6]', crossesZero: false },
    { label: 'ALFA CE', delta: '+0.0250', ci: '[+0.0046, +0.0459]', crossesZero: false },
  ],
  note: 'Post-hoc · 1 seed · interaction (quality × cap)',
} as const

export const ifeval = {
  base: 13.5,
  curated: 13.0,
  control: 13.3,
  echoFloor: 25.0,
  prompts: 541,
  raw: { base: 13.49, curated: 13.01, control: 13.31, echo: 24.95 },
} as const

export const conclusions = [
  {
    id: 'sft',
    title: 'SFT works on NL→Bash',
    hero: '2% → ~24–27%',
    heroSub: 'embed judge: base 2.0%; five-seed means 25.2% curated / 24.0% control',
    ok: 'Large functional gain over the 50B base checkpoint',
    bad: 'Seed 1337 alone is 27.0% vs 26.4% — show both scopes',
    accent: true,
  },
  {
    id: 'curation',
    title: 'Curated vs control',
    hero: 'Tie',
    heroSub: '+1.25 pp across 5 seeds · 95% CI [−1.82, +4.32]',
    ok: 'No significant functional difference; control has lower CE',
    bad: 'No support for a curated advantage',
    accent: false,
  },
  {
    id: 'retention',
    title: 'Specialization costs retention',
    hero: '+29–33%',
    heroSub: 'frozen general-text CE 2.80 → 3.62 / 3.73',
    ok: 'Bash-like outputs: ~96–98% syntax valid',
    bad: 'HellaSwag 39.1% → ~36%; IFEval does not improve',
    accent: false,
  },
] as const
