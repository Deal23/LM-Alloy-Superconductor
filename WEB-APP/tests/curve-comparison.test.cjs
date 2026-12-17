const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const vm = require('node:vm');

const asset = name => readFileSync(join(__dirname, '../app/static', name), 'utf8');
function bench(names = ['transition-math.js', 'curve-comparison.js', 'app.js']) {
  // Real classic scripts, with no network, storage, DOM creation or running app.
  const ctx = vm.createContext({document: {addEventListener() {}}}, {codeGeneration: {strings: false, wasm: false}});
  for (const name of names) vm.runInContext(asset(name), ctx);
  return vm.runInContext('CurveComparison', ctx);
}
const api = bench();
const plain = x => JSON.parse(JSON.stringify(x)); // Object/Array prototypes differ across VM realms.
const aRecord = Object.freeze({text: '1,0\n2,.2\n3,.6\n4,1\n5,1', min: 4, max: 5, source: '输入文本', tc50: 999});
const bRecord = Object.freeze({text: '\uFEFF"T (K)"\t"R (Ω)"\r\n5.5\t2\r\n4.5\t2\r\n3.5\t1.2\r\n2.5\t.4\r\n1.5\t0',
  min: 4.5, max: 5.5, source: '本地文件：B.tsv', tc50: null});
const bind = (result, sample, run, experimentId) => Object.freeze({...result, sample, run, experimentId});

// Read the produced CSV, including embedded delimiters, escaped quotes and newlines inside quoted fields.
function records(csv) {
  assert.ok(csv.startsWith('\uFEFF') && csv.endsWith('\r\n'));
  const text = csv.slice(1), field = /(?:"((?:[^"]|"")*)"|([^",\r\n]*))(,|\r\n)/gy, rows = [];
  let row = [];
  while (field.lastIndex < text.length) {
    const m = field.exec(text); assert.ok(m, 'valid field with comma or CRLF record separator');
    row.push((m[1] ?? m[2]).replaceAll('""', '"'));
    if (m[3] === '\r\n') { rows.push(row); row = []; }
  }
  assert.equal(rows.length, 3);
  const [headers, ...data] = rows;
  return data.map(r => { assert.equal(r.length, headers.length); return Object.fromEntries(headers.map((h, i) => [h, r[i]])); });
}

test('independent raw sweeps yield the two Rn, three thresholds, signed midpoint difference and measured overlap', () => {
  const a = api.read(aRecord), b = api.read(bRecord);
  assert.deepEqual(Object.keys(a).sort(), ['direction', 'max', 'metrics', 'min', 'points', 'source']);
  assert.deepEqual([a.source, a.direction, a.min, a.max], ['输入文本', 'warming', 4, 5]);
  assert.deepEqual([b.source, b.direction, b.min, b.max], ['本地文件：B.tsv', 'cooling', 4.5, 5.5]);
  assert.deepEqual(plain(b.points), [{t: 1.5, r: 0}, {t: 2.5, r: .4}, {t: 3.5, r: 1.2}, {t: 4.5, r: 2}, {t: 5.5, r: 2}]);
  assert.deepEqual(plain(a.metrics), {normal: 1, refCount: 2, tc10: 1.5, tc50: 2.75, tc90: 3.75, width: 2.25, notes: []});
  assert.deepEqual(plain(b.metrics), {normal: 2, refCount: 2, tc10: 2, tc50: 3.25, tc90: 4.25, width: 2.25, notes: []});
  assert.deepEqual(plain(api.compare(a, b)), {deltaTc50: .5, overlap: {min: 1.5, max: 5}});
  assert.equal(api.compare(b, a).deltaTc50, -.5);
  assert.equal(aRecord.tc50, 999); assert.equal(bRecord.tc50, null);
});

test('CSV labels both runs, current specimen IDs, direction, measured ranges, reference and all measured metrics', () => {
  const name = '  =H("A,B")\r\n<img>.tsv', id = '\t@"实验",2';
  const a = bind(api.read({...aRecord, source: name}), 'S02', 3, id), b = bind(api.read(bRecord), 'S01', 1, '');
  const original = JSON.stringify([a, b]), csv = api.toCsv(a, b);
  assert.deepEqual([...Buffer.from(csv).subarray(0, 3)], [0xef, 0xbb, 0xbf]);
  const [one, two] = records(csv);
  assert.deepEqual(one, {'曲线': 'A', '计划内样号': 'S02', '样品内测量序号': '3', '当前样品实验编号': "'" + id, '数据来源': "'" + name,
    '原始扫温方向': '升温', '点数': '5', '实测温区下限_K': '1', '实测温区上限_K': '5', '参考下限_K': '4', '参考上限_K': '5',
    '参考点数': '2', 'Rn_ohm': '1', 'Tc10_K': '1.5', 'Tc50_K': '2.75', 'Tc90_K': '3.75', 'DeltaT90_10_K': '2.25', 'Tc50差值_B−A_K': '', '判读提示': ''});
  assert.deepEqual(two, {'曲线': 'B', '计划内样号': 'S01', '样品内测量序号': '1', '当前样品实验编号': '', '数据来源': '本地文件：B.tsv',
    '原始扫温方向': '降温', '点数': '5', '实测温区下限_K': '1.5', '实测温区上限_K': '5.5', '参考下限_K': '4.5', '参考上限_K': '5.5',
    '参考点数': '2', 'Rn_ohm': '2', 'Tc10_K': '2', 'Tc50_K': '3.25', 'Tc90_K': '4.25', 'DeltaT90_10_K': '2.25', 'Tc50差值_B−A_K': '0.5', '判读提示': ''});
  assert.match(api.toCsv(b, a), /,-0\.5,/); // A genuine negative number is not prefixed like a formula.
  assert.equal(JSON.stringify([a, b]), original);
});

test('zero is a measured temperature or difference; missing intersections mean null with a reason, never a fallback', () => {
  const record = {source: '输入文本', min: 1, max: 2, tc50: 777};
  const zero = bind(api.read({...record, text: '0,.5\n1,1\n2,1'}), 'S02', 1, '');
  const flat = bind(api.read({...record, text: '0,1\n1,1\n2,1', measured_tc_k: 99, predicted_tc_k: 42}), 'S02', 2, '');
  assert.equal(zero.metrics.tc50, 0); assert.equal(flat.metrics.tc50, null);
  assert.equal(api.compare(zero, zero).deltaTc50, 0);
  assert.equal(api.compare(zero, flat).deltaTc50, null); assert.equal(api.compare(flat, zero).deltaTc50, null);
  const [one, two] = records(api.toCsv(zero, flat));
  assert.equal(one.Tc50_K, '0'); assert.equal(two.Tc50_K, ''); assert.equal(two.DeltaT90_10_K, '');
  assert.equal(two['Tc50差值_B−A_K'], ''); assert.match(two['判读提示'], /50%.*未找到交点/);
  assert.equal(records(api.toCsv(zero, zero))[1]['Tc50差值_B−A_K'], '0');
});

test('range intersection includes a shared endpoint and reports no overlap without discarding the individual midpoints', () => {
  const a = api.read(aRecord), at = t => api.read({text: `${t},0\n6,1\n7,1`, source: '输入文本', min: 6, max: 7, tc50: null});
  assert.deepEqual(plain(api.compare(a, at(5))), {overlap: {min: 5, max: 5}, deltaTc50: 2.75});
  const separate = api.compare(a, at(5.5));
  assert.equal(separate.overlap, null); assert.equal(separate.deltaTc50, 3);
});

test('CSV finite numbers round-trip at the representable limits, not as Infinity, zero or formulas', () => {
  const max = Number.MAX_VALUE, record = {source: '输入文本', tc50: null};
  const a = bind(api.read({...record, text: `0,0\n1e308,${max}\n${max},${max}`, min: 1e308, max}), 'S01', 1, '');
  const b = bind(api.read({...record, text: '0,0\n1,5e-324\n2,5e-324', min: 1, max: 2}), 'S02', 1, '');
  const csv = api.toCsv(a, b), [one, two] = records(csv);
  assert.doesNotMatch(csv, /Infinity|NaN/);
  assert.equal(Number(one.Rn_ohm), max); assert.equal(Number(one['实测温区上限_K']), max);
  assert.equal(Number(two.Rn_ohm), Number.MIN_VALUE); assert.equal(Number(two['Tc50差值_B−A_K']), -5e307);
});

test('comparison requires valid raw measurements and each reference; recognizes only the known demo label or numeric data', () => {
  const shipped = asset('examples/rt-synthetic.csv');
  const reverse = '\uFEFFT_K\tR_ohm\n' + shipped.trim().split('\n').slice(1).reverse().join('\n').replaceAll(',', '\t');
  for (const text of [shipped, reverse]) {
    assert.throws(() => api.read({...aRecord, text, min: 6, max: 8, source: '本地文件：改名.tsv'}), /合成演示/);
  }
  assert.throws(() => api.read({...aRecord, source: ' 合成演示（非实测） '}), /合成演示/);
  assert.equal(api.read({...aRecord, source: '本地文件：rt-synthetic.csv'}).metrics.tc50, 2.75);
  for (const change of [{text: undefined}, {text: '1,0\n2,1e-999\n3,1'}, {text: '1,0\n3,1\n2,1'}, {min: 6}, {min: 4.25}]) {
    assert.throws(() => api.read({...aRecord, ...change}), /[\u3400-\u9fff]/);
  }
});

test('missing dependencies do not break script loading or comparison; no guessed result or unsafe fallback export', () => {
  const noMath = bench(['curve-comparison.js']);
  assert.throws(() => noMath.read(aRecord), /分析组件未载入/);
  const noCsv = bench(['transition-math.js', 'curve-comparison.js']);
  const a = bind(noCsv.read(aRecord), 'S01', 1, ''), b = bind(noCsv.read(bRecord), 'S02', 1, '');
  assert.equal(noCsv.compare(a, b).deltaTc50, .5); assert.throws(() => noCsv.toCsv(a, b), /CSV 导出组件未载入/);
});
