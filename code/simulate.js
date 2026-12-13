// Bandit simulation on the Upworthy headline tests, following Section 4.3 of
// Ye, Yoganarasimhan & Zheng (2025).
//
// Algorithms: Explore & Commit (E&C), UCB, pure predictor (greedy), LOLA (LLM-2UCBs),
// and "UCB with priors" (U2 only).
//
// The default predictor is a hashed bag-of-words model. Pass a prediction file
// from qwen_predictor.py to run with the Qwen LoRA scores instead.
//
// node code/simulate.js --split-only
// node code/simulate.js [reps=3] [pred.csv]
const fs = require('fs');
const path = require('path');

const DATA = path.join(__dirname, '..', 'data');
const SPLIT_ONLY = process.argv[2] === '--split-only';
const REPS = SPLIT_ONLY ? 1 : Number(process.argv[2] || 3);
if (!Number.isSafeInteger(REPS) || REPS < 1 || process.argv.length > (SPLIT_ONLY ? 3 : 4))
  throw new Error('Usage: node code/simulate.js --split-only | [positive_reps] [pred.csv]');
const GAMMAS = [50, 100, 200, 400, 600, 800, 1000];

// ---------- helpers ----------
function parseCSV(text) {
  const rows = []; let row = [], f = '', q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) { if (c === '"') { if (text[i + 1] === '"') { f += '"'; i++; } else q = false; } else f += c; }
    else if (c === '"') q = true;
    else if (c === ',') { row.push(f); f = ''; }
    else if (c === '\n') { row.push(f); rows.push(row); row = []; f = ''; }
    else if (c !== '\r') f += c;
  }
  if (f || row.length) { row.push(f); rows.push(row); }
  return rows;
}
function mulberry32(a) {
  return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function shuffle(a, rng) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
// Two-sided p-value from a z statistic (normal approximation; n is in the thousands).
function pNormal(z) {
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const d = 0.3989423 * Math.exp(-z * z / 2);
  const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
  return 2 * p;
}
const stars = p => p < 1e-4 ? '****' : p < 1e-3 ? '***' : p < 0.01 ? '**' : p < 0.05 ? '*' : '';

// ---------- data and 70/10/20 split by test ----------
const [header, ...rows] = parseCSV(fs.readFileSync(path.join(DATA, 'headline_tests.csv'), 'utf8'));
const col = Object.fromEntries(header.map((h, i) => [h, i]));
const byTest = new Map();
for (const r of rows) {
  if (r.length < header.length) continue;
  const id = r[col.test_id];
  if (!byTest.has(id)) byTest.set(id, []);
  const imp = +r[col.impressions], clk = +r[col.clicks];
  byTest.get(id).push({ headline: r[col.headline], ctr: imp > 0 ? clk / imp : 0 });
}
const ids = shuffle([...byTest.keys()].sort(), mulberry32(2025));
const nTr = Math.round(0.7 * ids.length), nVa = Math.round(0.1 * ids.length);
const split = { train: ids.slice(0, nTr), val: ids.slice(nTr, nTr + nVa), test: ids.slice(nTr + nVa) };
// Paper, endnote 4: drop val/test tests whose headlines all appear in training (Upworthy re-ran the
// same headlines under new test IDs), to avoid leakage. They are kept in splits.csv as val_dup/test_dup.
const trainHeadlines = new Set(split.train.flatMap(id => byTest.get(id).map(p => p.headline)));
const isDup = id => byTest.get(id).every(p => trainHeadlines.has(p.headline));
for (const s of ['val', 'test']) { split[s + '_dup'] = split[s].filter(isDup); split[s] = split[s].filter(id => !isDup(id)); }
console.log(`tests: train ${split.train.length}, val ${split.val.length}, test ${split.test.length} ` +
  `(dropped as duplicates of train: val ${split.val_dup.length}, test ${split.test_dup.length})`);
// Export the split so external predictors (e.g. code/qwen_predictor.py) train on the same tests.
fs.writeFileSync(path.join(DATA, 'splits.csv'), 'test_id,split\n' +
  Object.entries(split).flatMap(([s, list]) => list.map(id => `${id},${s}`)).join('\n') + '\n');
if (SPLIT_ONLY) process.exit(0);
if (!split.train.length || !split.val.length || !split.test.length)
  throw new Error('Empty split after filtering duplicate headlines');
// Stricter subset of held-out tests with no headline in common with training.
const cleanTest = split.test.filter(id => byTest.get(id).every(p => !trainHeadlines.has(p.headline)));

// ---------- hashed unigram + bigram linear CTR baseline ----------
function fitBaseline() {
  const DIM = 1 << 18;
  function features(h) {
    const w = h.toLowerCase().replace(/[^a-z0-9' ]+/g, ' ').split(/\s+/).filter(Boolean);
    const toks = [...w, ...w.slice(1).map((x, i) => w[i] + '_' + x),
      'len' + Math.min(w.length, 25), h.includes('?') ? '#q' : '#nq', /\d/.test(h) ? '#num' : '#nonum'];
    return toks.map(t => { let x = 2166136261; for (let i = 0; i < t.length; i++) x = Math.imul(x ^ t.charCodeAt(i), 16777619); return (x >>> 0) % DIM; });
  }
  const W = new Float64Array(DIM);
  const train = split.train.flatMap(id => byTest.get(id)).map(p => ({ f: features(p.headline), y: p.ctr }));
  const bias = train.reduce((s, p) => s + p.y, 0) / train.length;
  {
    const rng = mulberry32(7), lr = 0.02, l2 = 1e-4;
    for (let ep = 0; ep < 8; ep++) {
      for (const p of shuffle(train, rng)) {
        let yhat = bias; for (const j of p.f) yhat += W[j];
        const g = (yhat - p.y) / p.f.length;
        for (const j of p.f) W[j] -= lr * (g + l2 * W[j]);
      }
    }
  }
  const predict = h => { let y = bias; for (const j of features(h)) y += W[j]; return Math.max(y, 1e-4); };
  for (const id of byTest.keys()) for (const p of byTest.get(id)) p.pred = predict(p.headline);

}
// Optional external predictions: CSV with columns test_id,idx,pred, where idx is the 0-based
// position of the headline within its test in data/headline_tests.csv. Overrides the bag-of-words model.
const PRED_FILE = process.argv[3];
const TAG = PRED_FILE ? path.basename(PRED_FILE, '.csv').replace(/^pred_/, '') : 'bow';
if (PRED_FILE) {
  const [ph, ...pr] = parseCSV(fs.readFileSync(PRED_FILE, 'utf8'));
  const pc = Object.fromEntries(ph.map((h, i) => [h, i]));
  let n = 0;
  for (const r of pr) {
    if (r.length < ph.length) continue;
    const idx = Number(r[pc.idx]);
    const p = byTest.get(r[pc.test_id])?.[idx];
    const pred = Number(r[pc.pred]);
    if (!p || !Number.isSafeInteger(idx) || !r[pc.idx].trim() || p.pred !== undefined ||
        !r[pc.pred]?.trim() || !Number.isFinite(pred))
      throw new Error('Unknown, duplicate or invalid prediction at CSV row ' + (n + 2));
    p.pred = Math.max(pred, 1e-4);
    n++;
  }
  const total = [...byTest.values()].reduce((s, ps) => s + ps.length, 0);
  if (n !== total) throw new Error(`prediction file covers ${n} of ${total} headlines`);
  console.log(`loaded predictions from ${PRED_FILE}`);
} else {
  fitBaseline();
}

function accuracy(set) {
  let hit = 0, rand = 0;
  for (const id of set) {
    const ps = byTest.get(id);
    const best = ps.reduce((b, p, i) => p.ctr > ps[b].ctr ? i : b, 0);
    const pick = ps.reduce((b, p, i) => p.pred > ps[b].pred ? i : b, 0);
    hit += best === pick; rand += 1 / ps.length;
  }
  return [hit / set.length, rand / set.length];
}
const [accTest, randTest] = accuracy(split.test);
const [accClean, randClean] = accuracy(cleanTest);
const cleanSummary = cleanTest.length
  ? " On " + cleanTest.length + " tests sharing no headlines with training, accuracy was " +
    (100 * accClean).toFixed(2) + "% (random " + (100 * randClean).toFixed(2) + "%)."
  : "";
console.log(TAG, 'top-1 accuracy', (100 * accTest).toFixed(2) + '%' + cleanSummary);

// ---------- bandit algorithms ----------
// Each returns total clicks over horizon T for one test. ctr: true CTRs, pred: predicted CTRs.
function runEC(ctr, T, rng, { explore }) {
  const K = ctr.length, n = new Array(K).fill(0), s = new Array(K).fill(0);
  const E = Math.floor(explore * T); let clicks = 0, best = -1;
  for (let t = 0; t < T; t++) {
    let k;
    if (t < E) k = t % K;
    else { if (best < 0) best = s.reduce((b, v, i) => (n[i] ? v / n[i] : 0) > (n[b] ? s[b] / n[b] : 0) ? i : b, 0); k = best; }
    const r = rng() < ctr[k] ? 1 : 0; n[k]++; s[k] += r; clicks += r;
  }
  return clicks;
}
function runGreedy(ctr, T, rng, { pred }) {
  const k = pred.reduce((b, v, i) => v > pred[b] ? i : b, 0);
  let clicks = 0; for (let t = 0; t < T; t++) clicks += rng() < ctr[k] ? 1 : 0;
  return clicks;
}
// mode: 'ucb' (U1 only), 'u2' (U2 only), 'lola' (min of U1, U2)
function runUCB(ctr, T, rng, { alpha, naux = 0, pred, mode }) {
  const K = ctr.length, n = new Array(K).fill(0), s = new Array(K).fill(0);
  let clicks = 0;
  for (let t = 1; t <= T; t++) {
    const lt = Math.log(t);
    let k = 0, bestU = -Infinity;
    for (let i = 0; i < K; i++) {
      const u1 = n[i] === 0 ? Infinity : s[i] / n[i] + alpha * Math.sqrt(lt / n[i]);
      let u;
      if (mode === 'ucb') u = u1;
      else {
        const u2 = (pred[i] * naux + s[i]) / (n[i] + naux) + alpha * Math.sqrt(lt / (n[i] + naux));
        u = mode === 'u2' ? u2 : Math.min(u1, u2);
      }
      if (u > bestU || (u === bestU && rng() < 0.5)) { bestU = u; k = i; }
    }
    const r = rng() < ctr[k] ? 1 : 0; n[k]++; s[k] += r; clicks += r;
  }
  return clicks;
}

// Average clicks per test per period, per the paper's Figure 5 metric: clicks / gamma.
function evaluate(set, gamma, algo, params, reps, seed) {
  const out = new Float64Array(set.length);
  for (let r = 0; r < reps; r++) {
    const rng = mulberry32(seed + 1000 * r);
    set.forEach((id, j) => {
      const ps = byTest.get(id), ctr = ps.map(p => p.ctr), pred = ps.map(p => p.pred);
      out[j] += algo(ctr, gamma * ps.length, rng, { ...params, pred }) / gamma / reps;
    });
  }
  return out;
}
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;

// ---------- hyperparameter tuning on the 10% validation split (total reward over all gammas) ----------
function tune(name, algo, grid) {
  let best = null;
  for (const params of grid) {
    const score = GAMMAS.reduce((s, g) => s + mean(evaluate(split.val, g, algo, params, 1, 99)), 0);
    if (!best || score > best.score) best = { params, score };
  }
  console.log(`tuned ${name}: ${JSON.stringify(best.params)}`);
  return best.params;
}
const alphas = [0.02, 0.04, 0.06, 0.08, 0.10];
const pEC = tune('E&C', runEC, [0.1, 0.2, 0.3, 0.4, 0.5].map(explore => ({ explore })));
const pUCB = tune('UCB', runUCB, alphas.map(alpha => ({ alpha, mode: 'ucb' })));
const pLOLA = tune('LOLA', runUCB, alphas.flatMap(alpha => [600, 800, 1000, 1200, 1400].map(naux => ({ alpha, naux, mode: 'lola' }))));
const pU2 = { ...pLOLA, mode: 'u2' };

// ---------- evaluation on the 20% test split ----------
const ALGOS = {
  'E&C': [runEC, pEC], UCB: [runUCB, pUCB], 'Pure predictor': [runGreedy, {}],
  LOLA: [runUCB, pLOLA], 'UCB w/ priors (U2)': [runUCB, pU2],
};
const PAIRS = [['LOLA', 'UCB w/ priors (U2)'], ['LOLA', 'UCB'], ['LOLA', 'Pure predictor'], ['LOLA', 'E&C'],
  ['UCB', 'Pure predictor'], ['UCB', 'E&C'], ['Pure predictor', 'E&C']];
const results = {};
const lines = [];
const log = (...ss) => { for (const s of ss) { console.log(s); lines.push(s); } };

log('# Bandit simulation on Upworthy headline tests', '');
log(`Test split: ${split.test.length} tests (after dropping ${split.test_dup.length} duplicates of training tests, as in the paper), ${REPS} simulation runs each. Each simulated click uses the observed CTR as its Bernoulli probability.`);
log(TAG + ' top-1 accuracy was ' + (100 * accTest).toFixed(2) + '% (random ' + (100 * randTest).toFixed(2) + '%).' + cleanSummary);
log('Validation settings for E&C, UCB and LOLA were ' + [pEC, pUCB, pLOLA].map(p => JSON.stringify(p)).join(', ') + '.');
log('', '## Average clicks per test per period', '');
log('| gamma | ' + Object.keys(ALGOS).join(' | ') + ' |');
log('| ---: | ' + Object.keys(ALGOS).map(() => '---:').join(' | ') + ' |');
for (const g of GAMMAS) {
  results[g] = {};
  for (const [name, [algo, params]] of Object.entries(ALGOS)) results[g][name] = evaluate(split.test, g, algo, params, REPS, 12345 + g);
  log(`| ${g} | ` + Object.keys(ALGOS).map(n => mean(results[g][n]).toFixed(5)).join(' | ') + ' |');
}
log('', '## Percentage improvement in clicks (paired z-test over tests), cf. paper Table 7', '');
log('| gamma | ' + PAIRS.map(([a, b]) => `${a} vs ${b}`).join(' | ') + ' |');
log('| ---: | ' + PAIRS.map(() => '---:').join(' | ') + ' |');
for (const g of GAMMAS) {
  const cells = PAIRS.map(([a, b]) => {
    const A = results[g][a], B = results[g][b], d = A.map((v, i) => v - B[i]);
    const md = mean(d), sd = Math.sqrt(d.reduce((s, v) => s + (v - md) ** 2, 0) / (d.length - 1));
    const p = sd > 0 ? pNormal(md / (sd / Math.sqrt(d.length))) : 1;
    return `${(100 * (mean(A) / mean(B) - 1)).toFixed(2)}${stars(p)}`;
  });
  log(`| ${g} | ${cells.join(' | ')} |`);
}
log('', '\\* p<0.05, \\*\\* p<0.01, \\*\\*\\* p<0.001, \\*\\*\\*\\* p<0.0001.');
fs.writeFileSync(path.join(DATA, `simulation_results_${TAG}.md`), lines.join('\n') + '\n');
fs.writeFileSync(path.join(DATA, `simulation_results_${TAG}.json`), JSON.stringify(
  Object.fromEntries(GAMMAS.map(g => [g, Object.fromEntries(Object.keys(ALGOS).map(n => [n, mean(results[g][n])]))])), null, 1));
