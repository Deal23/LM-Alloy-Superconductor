const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

// A second classic script can use the lexical binding without a browser, a
// CommonJS loader, a network client or a mocked document in the context.
const context = vm.createContext({});
const script = path.join(__dirname, '../app/static/sample-report.js');
vm.runInContext(fs.readFileSync(script, 'utf8'), context, { filename: script });
const report = vm.runInContext('SampleReport', context);

const sample = (row, tc_k, formula = 'Lu1Ru1B2') => ({
  row, formula, tc_k, composition: [{ element: 'B', fraction: 0.5 }, { element: 'Lu', fraction: 0.25 }, { element: 'Ru', fraction: 0.25 }],
});
const visible = svg => svg.replace(/<desc\b[^>]*>[\s\S]*?<\/desc>/, '');
const groups = svg => [...svg.matchAll(/<g class="sample-row">([\s\S]*?)<\/g>/g)].map(m => m[1]);
const rects = (svg, name) => (svg.match(/<rect\b[^>]*>/g) || []).filter(tag => tag.includes(`class="${name}"`));
function coordinate(tag, key) {
  const match = tag.match(new RegExp(`\\s${key}="([^"]+)"`));
  assert.ok(match, `missing ${key} on ${tag}`);
  const value = Number(match[1]);
  assert.ok(Number.isFinite(value), `non-finite ${key}: ${match[1]}`);
  return value;
}
function spans(group, name) {
  const block = group.match(new RegExp(`<text class="${name}"[^>]*>([\\s\\S]*?)<\\/text>`))[1];
  return [...block.matchAll(/(<tspan\b[^>]*>)([^<]*)<\/tspan>/g)].map(m => ({ tag: m[1], text: m[2] }));
}

test('both formats keep each CSV row, its own value, atomic fractions, and citable provenance', () => {
  const records = [sample(103, 9.99), sample(7, 8.25)];
  const svg = report.toSvg(records), text = report.toText(records);
  const rows = groups(svg);
  assert.equal(rows.length, 2);
  for (const [i, r] of records.entries()) {
    assert.ok(rows[i].includes(`CSV 第 ${r.row} 行`));
    assert.ok(rows[i].includes(`>${r.tc_k} K</text>`));
    assert.ok(rows[i].includes('>Lu1Ru1B2</tspan>'));
    assert.ok(rows[i].includes('B 0.5 · Lu 0.25 · Ru 0.25'));
    assert.ok(text.includes(`CSV 第 ${r.row} 行｜${r.formula}｜Tc：${r.tc_k} K`));
  }
  assert.ok(text.indexOf('CSV 第 103 行') < text.indexOf('CSV 第 7 行'));
  for (const output of [visible(svg), text]) {
    for (const fact of ['原子分数', 'B 0.5 · Lu 0.25 · Ru 0.25', '数据集记录值，非模型预测', 'LM-based-SC 冻结数据',
      'data/superconductors.csv / Tc_K', '条件可能不同', '多条记录', 'https://github.com/Deal23/LM-Alloy-Superconductor']) {
      assert.ok(output.includes(fact), `missing ${fact}`);
    }
  }
  assert.match(svg, /^<svg xmlns="http:\/\/www\.w3\.org\/2000\/svg"/);
  assert.doesNotMatch(svg, /<(?:script|image|a|foreignObject)\b|\b(?:href|on\w+)\s*=|@(?:import|font-face)|url\s*\(/i);
});

test('dynamic text escapes all five XML metacharacters and replaces illegal XML code points', () => {
  const records = [{ row: '2" onload="x', tc_k: '3" onload="x', formula: `Fe<&>"'𝛽\0\uD800`,
    composition: [{ element: `</text><script>&"'`, fraction: 0.4 }] }];
  const svg = report.toSvg(records), text = report.toText(records);
  assert.ok(visible(svg).includes('Fe&lt;&amp;&gt;&quot;&apos;𝛽��'));
  assert.ok(visible(svg).includes('&lt;/text&gt;&lt;script&gt;&amp;&quot;&apos; 0.4'));
  assert.doesNotMatch(svg, /<script\b|\bonload\s*=|\0|\uD800/u);
  assert.ok(text.includes(`Fe<&>"'𝛽��`));
  assert.ok(text.includes(`</text><script>&"' 0.4`));
});

test('bars share a zero origin and one linear scale, including sub-kelvin values', () => {
  const values = [0.125, 0, 0.5, 0.375];
  const svg = report.toSvg(values.map((v, i) => sample(i + 2, v)));
  const bars = rects(svg, 'tc-bar'), tracks = rects(svg, 'tc-track');
  assert.equal(bars.length, 4);
  const origin = coordinate(tracks[0], 'x'), extent = coordinate(tracks[0], 'width');
  assert.ok(extent > 0);
  values.forEach((v, i) => {
    assert.equal(coordinate(bars[i], 'x'), origin);
    assert.equal(coordinate(bars[i], 'width'), (v / 0.5) * extent);
    assert.ok(groups(svg)[i].includes(`>${v} K</text>`));
  });
});

test('all-zero selections retain the 0 K measurements without positive bars or a fictitious maximum', () => {
  const records = [sample(4, '0'), sample(3, 0)];
  const svg = report.toSvg(records);
  assert.deepEqual(rects(svg, 'tc-bar').map(tag => coordinate(tag, 'width')), [0, 0]);
  assert.ok(visible(svg).includes('有效记录均为 0 K'));
  assert.doesNotMatch(svg, /\b(?:NaN|Infinity)\b/);
  assert.equal((report.toText(records).match(/Tc：0 K/g) || []).length, 2);
});

test('invalid readings are not treated as zero; even extreme finite readings have finite geometry', () => {
  for (const invalid of [null, undefined, '', ' ', true, -1, NaN, Infinity, '1e999']) {
    const records = [{ row: 1.5, formula: 'Ga', tc_k: invalid, composition: [{ element: 'Ga', fraction: invalid }] }];
    const svg = report.toSvg(records), text = report.toText(records);
    assert.equal(rects(svg, 'tc-bar').length, 0);
    assert.match(text, /CSV 行号未提供｜Ga｜Tc：无有效值/);
    assert.match(text, /Ga —/);
    assert.doesNotMatch(svg, /\b(?:NaN|Infinity)\b/);
  }
  const extremes = report.toSvg([sample(5, Number.MAX_VALUE / 2), sample(6, Number.MAX_VALUE)]);
  const [half, full] = rects(extremes, 'tc-bar').map(tag => coordinate(tag, 'width'));
  assert.ok(full > 0);
  assert.equal(half, full / 2);
});

test('long formulas remain fully visible in their own column, with room for following rows', () => {
  const formula = 'Zr0.400Cu0.261Nb0.036Al0.246Ni0.057'.repeat(8) + 'Fe' + '2'.repeat(80);
  const records = [2, 3, 4, 5].map(row => sample(row, row / 2, formula));
  const svg = report.toSvg(records), root = svg.match(/^<svg\b[^>]*>/)[0];
  assert.ok(coordinate(root, 'width') > coordinate(root, 'height'));
  const rows = groups(svg);
  assert.equal(rows.length, 4);
  let previousBottom = 0;
  for (const row of rows) {
    const lines = spans(row, 'formula'), composition = spans(row, 'composition');
    const size = coordinate(row.match(/<text class="formula"[^>]*>/)[0], 'font-size');
    const plotX = coordinate(rects(row, 'tc-bar')[0], 'x');
    assert.ok(lines.length > 1);
    assert.equal(lines.map(line => line.text).join(''), formula);
    for (const { tag, text } of lines) {
      assert.ok(coordinate(tag, 'y') > previousBottom);
      assert.ok(coordinate(tag, 'x') + text.length * size * 0.62 < plotX);
      previousBottom = coordinate(tag, 'y');
    }
    assert.ok(coordinate(composition[0].tag, 'y') > previousBottom);
    previousBottom = coordinate(composition[composition.length - 1].tag, 'y');
  }
  assert.ok(report.toText(records).includes(formula));
});

test('an empty selection is explicit; more than four rows are not silently truncated', () => {
  assert.ok(report.toText([]).includes('未选择记录'));
  assert.ok(visible(report.toSvg([])).includes('未选择记录'));
  assert.equal(rects(report.toSvg([]), 'tc-bar').length, 0);
  assert.throws(() => report.toText(Array(5).fill(sample(2, 1))), /最多.*4/);
});
