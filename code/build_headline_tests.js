// Build the LOLA headline-test sample from the Upworthy Research Archive.
// Compare sample counts to Table 2 (panel B) and Table 3 in Ye et al. (2025).
//
// Rule: split each deployed test by image (eyecatcher_id); a (test, image) group is one
// headline test if its image id is non-empty and its packages have more than one headline.
//
// Usage: node code/build_headline_tests.js [archive_directory]
const fs = require('fs');
const path = require('path');

const DATA = path.join(__dirname, '..', 'data');
const ARCHIVE = process.argv[2] || DATA;
fs.mkdirSync(DATA, { recursive: true });
const FILES = ['exploratory', 'confirmatory', 'holdout']
  .map(s => path.join(ARCHIVE, `upworthy-archive-${s}-packages-03.12.2020.csv`));

// Minimal RFC 4180 parser (fields may contain quotes, commas and newlines).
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
const csvCell = v => /[",\n]/.test(v) ? `"${String(v).replace(/"/g, '""')}"` : String(v);
const fmt = n => n.toLocaleString('en-US');

// Load all deployed packages.
const packages = [];
for (const file of FILES) {
  const [header, ...rows] = parseCSV(fs.readFileSync(file, 'utf8'));
  for (const r of rows) {
    if (r.length < header.length) continue;
    const o = {}; header.forEach((h, i) => { o[h] = r[i]; });
    o.impressions = +o.impressions; o.clicks = +o.clicks;
    packages.push(o);
  }
}

// Group by (test, image) and keep headline tests.
const groups = new Map();
for (const p of packages) {
  const key = `${p.clickability_test_id}_${p.eyecatcher_id}`;
  if (!groups.has(key)) groups.set(key, []);
  groups.get(key).push(p);
}
const kept = [...groups.entries()].filter(([, ps]) =>
  ps[0].eyecatcher_id !== '' && new Set(ps.map(p => p.headline)).size > 1);

// Write the filtered sample.
const out = ['test_id,clickability_test_id,eyecatcher_id,created_at,headline,impressions,clicks'];
for (const [key, ps] of kept)
  for (const p of ps)
    out.push([key, p.clickability_test_id, p.eyecatcher_id, p.created_at, p.headline, p.impressions, p.clicks].map(csvCell).join(','));
fs.writeFileSync(path.join(DATA, 'headline_tests.csv'), out.join('\n') + '\n');

// Summary statistics.
const sum = (ps, k) => ps.reduce((s, p) => s + p[k], 0);
const allTests = new Set(packages.map(p => p.clickability_test_id)).size;
const keptPkgs = kept.flatMap(([, ps]) => ps);
const imp = sum(keptPkgs, 'impressions'), clk = sum(keptPkgs, 'clicks');
const dist = {}; for (const [, ps] of kept) { const k = Math.min(ps.length, 7); dist[k] = (dist[k] || 0) + 1; }
const testImps = kept.map(([, ps]) => sum(ps, 'impressions') / ps.length).sort((a, b) => a - b);
const q = p => testImps[Math.floor(p * (testImps.length - 1))];

const lines = [
  '# Upworthy headline tests: reproduced summary statistics', '',
  '| Statistic | Ours | Paper |', '| --- | ---: | ---: |',
  `| Original tests | ${fmt(allTests)} | 32,487 |`,
  `| Original packages | ${fmt(packages.length)} | 150,817 |`,
  `| Original impressions | ${fmt(sum(packages, 'impressions'))} | 538,272,878 |`,
  `| Original clicks | ${fmt(sum(packages, 'clicks'))} | 8,182,674 |`,
  `| Headline tests | ${fmt(kept.length)} | 17,681 |`,
  `| Headline packages | ${fmt(keptPkgs.length)} | 77,245 |`,
  `| Headline-test impressions | ${fmt(imp)} | 277,338,713 |`,
  `| Headline-test clicks | ${fmt(clk)} | 3,741,517 |`,
  `| Headlines per test (mean) | ${(keptPkgs.length / kept.length).toFixed(2)} | 4.37 |`,
  `| Pooled CTR | ${(100 * clk / imp).toFixed(2)}% | — |`, '',
  '## Table 3: headlines per test', '',
  '| Headlines | Tests | % | Paper tests | Paper % |', '| --- | ---: | ---: | ---: | ---: |',
  ...[[2, 1619, 9.16], [3, 939, 5.31], [4, 8836, 49.97], [5, 2964, 16.76], [6, 2685, 15.19], [7, 638, 3.61]]
    .map(([k, pt, pp]) => `| ${k === 7 ? '7 or more' : k} | ${fmt(dist[k] || 0)} | ${(100 * (dist[k] || 0) / kept.length).toFixed(2)} | ${fmt(pt)} | ${pp} |`),
  '', `Per-headline impressions within a test: Q1 ${fmt(Math.round(q(0.25)))}, median ${fmt(Math.round(q(0.5)))}, Q3 ${fmt(Math.round(q(0.75)))}.`,
];
fs.writeFileSync(path.join(DATA, 'headline_tests_summary.md'), lines.join('\n') + '\n');
console.log(lines.join('\n'));
