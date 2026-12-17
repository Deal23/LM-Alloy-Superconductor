const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const vm = require('node:vm');

const asset = name => readFileSync(join(__dirname, '../app/static', name), 'utf8');
function bench(names = ['recipe-sheet.js', 'transition-math.js', 'curve-comparison.js', 'app.js']) {
  const ctx = vm.createContext({document: {addEventListener() {}}}, {codeGeneration: {strings: false, wasm: false}});
  for (const name of [...names, 'composition-trend.js']) vm.runInContext(asset(name), ctx);
  return vm.runInContext('CompositionTrend', ctx);
}
const trend = bench();
const weights = {Ga: 69.723, In: 114.818, Sn: 118.71};
const a = Object.freeze({text: '1,0\n2,.2\n3,.6\n4,1\n5,1', min: 4, max: 5, source: '同名.tsv', tc50: 9876});
const b = Object.freeze({text: '\uFEFFT (K)\tR (Ω)\r\n5.5\t2\r\n4.5\t2\r\n3.5\t1.2\r\n2.5\t.4\r\n1.5\t0', min: 4.5, max: 5.5, source: a.source, tc50: null});
const zero = Object.freeze({...a, text: '0,.5\n1,1\n2,1', min: 1, max: 2});
const flat = Object.freeze({...zero, text: '2,1\n1,1\n0,1'});
const near = (actual, expected) => assert.ok(Number.isFinite(actual) && Math.abs(actual - expected) < 1e-12, `${actual} != ${expected}`);
const fields = (rows, ...keys) => Array.from(rows, row => keys.map(k => row[k]));
const review = (Ga = 7.45, In = 2.55, experiment_id = '共用实验编号') => ({masses_g: {Ga, In}, experiment_id, measured_tc_k: 8765});
function components(wt, molar = weights) {
  const entries = Object.entries(wt), mol = entries.reduce((sum, [e, w]) => sum + w / molar[e], 0);
  // Deliberately not the selector order. A percentage belongs to an element, not a column index.
  return entries.map(([element, wt_pct]) => ({element, wt_pct, at_pct: (wt_pct / molar[element]) / mol * 100})).reverse();
}
function sheet(offsets = [-1, 0, 1]) {
  return {base: {basis: 'wt', elements: ['Ga', 'In'], molar_masses_g_mol: weights, sweep: {vary: 'In', balance: 'Ga'},
    rows: offsets.map(offset => ({offset, components: components({Ga: 75 - 2 * offset, In: 25 + 2 * offset}), predicted_tc_k: 7654}))},
    reviews: new Map(), curves: new Map(), selected: new Set(), prediction: null};
}
function pair(s, offset, records, weighing = review()) { s.reviews.set(offset, weighing); s.curves.set(offset, records); }

// Read RFC-style quoted fields (including CR/LF and commas within a filename), not lines split at every newline.
function csvRecords(csv) {
  assert.ok(csv.startsWith('\uFEFF') && csv.endsWith('\r\n'));
  const text = csv.slice(1), pattern = /(?:"((?:[^"]|"")*)"|([^",\r\n]*))(,|\r\n)/gy, rows = [];
  let row = [];
  while (pattern.lastIndex < text.length) {
    const m = pattern.exec(text); assert.ok(m, 'field with comma or CRLF terminator');
    row.push((m[1] ?? m[2]).replaceAll('""', '"'));
    if (m[3] === '\r\n') { rows.push(row); row = []; }
  }
  const [head, ...data] = rows;
  return data.map(r => { assert.equal(r.length, head.length); return Object.fromEntries(head.map((h, i) => [h, r[i]])); });
}

test('eligibility needs two distinct planned offsets, using only saved presence and history length', () => {
  const api = bench([]), s = sheet(); // No weighing math, parser, comparison or CSV helper loaded.
  assert.equal(api.eligible(null), false); assert.equal(api.eligible(s), false);
  const unread = {get text() { throw Error('parsed while checking the launcher'); }};
  pair(s, 0, [unread, unread], {}); s.base.rows.push(s.base.rows[1]);
  s.reviews.set(1, {}); s.curves.set(1, []); pair(s, 99, [unread]); // Duplicate offsets and orphan records do not count.
  assert.equal(api.eligible(s), false);
  s.curves.set(1, [unread]); assert.equal(api.eligible(s), true); // Not a check of data validity or of distinct x/Tc values.
});

test('weighing by offset and independent raw sweeps yield 25.5 wt.% / 2.75 K and a cooling midpoint at 3.25 K', () => {
  const s = sheet();
  pair(s, 1, [b], review(7, 3)); pair(s, 0, [a]); // Same ID and source, reversed Map insertion order.
  Object.defineProperties(s, {selected: {get() { throw Error('must not consult the weighing checkboxes'); }},
    prediction: {get() { throw Error('must not consult a prediction'); }}});
  assert.equal(trend.eligible(s), true);
  const data = trend.collect(s), p = trend.project(data, data.defaultElement, data.defaultBasis);
  assert.deepEqual([...data.elements], ['Ga', 'In']); assert.equal(data.defaultElement, 'In'); assert.equal(data.defaultBasis, 'wt');
  assert.deepEqual([p.element, p.basis, p.direction, p.missingWeigh, p.missingCurve], ['In', 'wt', 'all', 0, 0]);
  assert.deepEqual(fields(data.runs, 'direction'), [['warming'], ['cooling']]);
  assert.deepEqual(fields(p.rows, 'sample', 'offset', 'run', 'experimentId', 'source', 'direction', 'min', 'max', 'normal', 'tc50', 'x', 'target', 'note'), [
    ['S02', 0, 1, '共用实验编号', a.source, 'warming', 4, 5, 1, 2.75, 25.5, 25, ''],
    ['S03', 1, 1, '共用实验编号', b.source, 'cooling', 4.5, 5.5, 2, 3.25, 30, 27, ''],
  ]);
  const atom = trend.project(data, 'In', 'at');
  near(atom.points[0].x, 100 * (2.55 / weights.In) / (7.45 / weights.Ga + 2.55 / weights.In));
  near(atom.points[0].target, 100 * (2.5 / weights.In) / (7.5 / weights.Ga + 2.5 / weights.In));
  assert.equal(p.points[0].x, 25.5); // Changing axis is a projection, not a mutation of an earlier view or recollection.
  assert.equal(a.tc50, 9876); assert.equal(b.tc50, null);
});

test('one 7.8 g Ga:In=3:1 stock plus 2.2 g Sn gives 58.5/19.5/22 wt.%; at.% uses this sheet’s frozen masses', () => {
  for (const molar of [weights, {...weights, In: 115}]) {
    const s = sheet([0]), actualGrams = [5.85, 1.95, 2.2];
    const elements = ['Ga', 'In', 'Sn'], mol = actualGrams.map((g, i) => g / molar[elements[i]]), molSum = mol.reduce((x, y) => x + y);
    Object.assign(s.base, {elements, basis: 'at', sweep: null, molar_masses_g_mol: molar,
      fixed_stock: {basis: 'mass_ratio', components: [{element: 'Ga', ratio: 3}, {element: 'In', ratio: 1}],
        mass_g: 8, policy: 'minimum', wt_fractions: {Ga: .75, In: .25}}});
    s.base.rows[0].components = components({Ga: 60, In: 20, Sn: 20}, molar);
    pair(s, 0, [a], {stock_mass_g: 7.8, masses_g: {Ga: 0, In: 0, Sn: 2.2}});
    const data = trend.collect(s); assert.deepEqual([data.defaultElement, data.defaultBasis], ['Ga', 'at']);
    const [csv] = csvRecords(trend.toCsv(trend.project(data, 'Sn', 'at')));
    for (const [i, e] of elements.entries()) {
      const w = trend.project(data, e, 'wt').rows[0], t = trend.project(data, e, 'at').rows[0];
      near(w.x, [58.5, 19.5, 22][i]); near(t.x, 100 * mol[i] / molSum); assert.equal(w.target, [60, 20, 20][i]);
      assert.equal(csv[`${e}_实际_wt_pct`], String(w.x)); assert.equal(csv[`${e}_实际_at_pct`], String(t.x));
    }
  }
});

test('same x and Tc50 never merge separate runs; genuine 0 K is plottable, unresolved runs survive direction filtering', () => {
  const s = sheet(), weighing = review(10, 0);
  pair(s, 0, [zero, zero, flat], weighing); pair(s, 1, [zero, b], weighing);
  const data = trend.collect(s), all = trend.project(data, 'In', 'wt');
  assert.deepEqual(fields(all.rows, 'sample', 'run', 'x', 'tc50'), [
    ['S02', 1, 0, 0], ['S02', 2, 0, 0], ['S02', 3, 0, null], ['S03', 1, 0, 0], ['S03', 2, 0, 3.25],
  ]);
  assert.equal(all.rows[0].note, ''); assert.match(all.rows[2].note, /50%.*未找到交点/);
  assert.deepEqual(fields(all.points, 'sample', 'run'), [['S02', 1], ['S02', 2], ['S03', 1], ['S03', 2]]);
  const cool = trend.project(data, 'In', 'wt', 'cooling'), warm = trend.project(data, 'In', 'wt', 'warming');
  assert.deepEqual(fields(cool.rows, 'run', 'tc50'), [[3, null], [2, 3.25]]); assert.equal(cool.points.length, 1);
  assert.deepEqual(fields(warm.points, 'run', 'tc50'), [[1, 0], [2, 0], [1, 0]]); assert.equal(warm.rows.length, 3);
  assert.deepEqual(csvRecords(trend.toCsv(cool)).map(r => [r['原始扫温方向'], r.Tc50_K]), [['降温', ''], ['降温', '3.25']]);
  assert.deepEqual(csvRecords(trend.toCsv(warm)).map(r => [r['横轴实称百分比'], r.Tc50_K]), Array(3).fill(['0', '0']));
});

test('unpaired counts are specimens, not runs; neither missing nor empty input supplies a nominal or manual fallback', () => {
  const s = sheet([-2, -1, 0, 1, 2]); s.reviews.set(-1, review()); s.curves.set(-1, []); s.curves.set(1, [a, b]);
  const empty = trend.collect(s), p = trend.project(empty, 'Ga', 'wt');
  assert.equal(trend.eligible(s), false); assert.deepEqual([p.missingWeigh, p.missingCurve, p.rows.length, p.points.length], [1, 1, 0, 0]);
  assert.deepEqual(csvRecords(trend.toCsv(p)), []);
  pair(s, 0, [flat]); pair(s, 2, [flat]); assert.equal(trend.eligible(s), true); // Both midpoints are unresolved.
  const data = trend.collect(s), only = trend.project(data, 'Ga', 'at', 'cooling');
  assert.deepEqual([only.missingWeigh, only.missingCurve, only.points.length], [1, 1, 0]);
  assert.deepEqual(csvRecords(trend.toCsv(only)).map(r => [r['计划内样号'], r.Tc50_K]), [['S03', ''], ['S05', '']]);
  const none = trend.project(data, 'In', 'wt', 'warming'); assert.equal(none.rows.length, 0); assert.deepEqual(csvRecords(trend.toCsv(none)), []);
  for (const args of [['Sn', 'wt'], [undefined, 'wt'], ['In', 'mass_ratio'], ['Ga', 'at', 'down'], ['In', 'wt', null]]) {
    assert.throws(() => trend.project(empty, ...args), /元素|基准|方向/);
  }
});

test('cache retains only curve scalars for frozen identities; repeat windows, mutable curves and current review metadata stay independent', () => {
  let reads = 0;
  const frozen = Object.freeze({...a, get text() { ++reads; return a.text; }}), narrow = Object.freeze({...a, min: 3, max: 4});
  const mutable = {...b}, cache = new WeakMap(), s = sheet();
  pair(s, 0, [frozen, narrow, mutable]); pair(s, 1, [frozen]);
  const first = trend.project(trend.collect(s, cache), 'In', 'wt'), original = trend.toCsv(first);
  assert.equal(reads, 1); assert.deepEqual(fields(first.rows, 'tc50', 'normal'), [[2.75, 1], [2.5, .8], [3.25, 2], [2.75, 1]]);
  const cached = cache.get(frozen);
  assert.ok(cached && Object.values(cached).every(v => v === null || ['string', 'number'].includes(typeof v)));
  for (const key of ['text', 'points', 'metrics', 'actual', 'nominal', 'experimentId', 'sample', 'offset', 'run']) assert.ok(!(key in cached), key);
  assert.equal(cache.has(mutable), false);
  s.reviews.set(0, review(7.2, 2.8, '更正后的编号')); s.curves.set(0, [narrow, frozen, mutable]); Object.assign(mutable, zero);
  const next = trend.project(trend.collect(s, cache), 'In', 'wt');
  assert.equal(reads, 1); assert.equal(cache.get(frozen), cached); assert.equal(cache.has(mutable), false);
  assert.deepEqual(fields(next.rows, 'sample', 'run', 'experimentId', 'tc50'), [
    ['S02', 1, '更正后的编号', 2.5], ['S02', 2, '更正后的编号', 2.75], ['S02', 3, '更正后的编号', 0], ['S03', 1, '共用实验编号', 2.75],
  ]);
  next.rows.slice(0, 3).forEach(r => near(r.x, 28)); assert.equal(next.rows[3].x, 25.5);
  assert.equal(trend.toCsv(first), original); assert.notEqual(trend.toCsv(next), original);
});

test('current-view CSV separates actual/plan and exports full-precision numeric cells, BOM/CRLF and formula-safe text', () => {
  const s = sheet(), name = '  =H("A,B")\r\nraw.tsv', id = '\t@"实验",2';
  pair(s, -1, [{...a, source: name, text: '0,0\n1,.3\n2,.9\n3,1\n4,1', min: 3, max: 4}, b], review(7.45, 2.55, id));
  s.reviews.set(0, review(1, 9, '仅实称')); s.curves.set(1, [{...a, source: '仅曲线'}]);
  const data = trend.collect(s), p = trend.project(data, 'In', 'at', 'warming'), csv = trend.toCsv(p), [r] = csvRecords(csv);
  assert.deepEqual([...Buffer.from(csv).subarray(0, 3)], [0xef, 0xbb, 0xbf]); assert.equal(csvRecords(csv).length, 1);
  assert.deepEqual([r['计划内样号'], r['样品偏移（步）'], r['样品内测量序号'], r['当前样品实验编号'], r['数据来源']], ['S01', '-1', '1', "'" + id, "'" + name]);
  assert.deepEqual([r['原始扫温方向'], r['参考下限_K'], r['参考上限_K'], r.Rn_ohm, r['Tc50未确定原因']], ['升温', '3', '4', '1', '']);
  assert.deepEqual([r['横轴元素'], r['横轴基准'], r['横轴实称百分比'], r['横轴计划百分比（仅参考）'], r.Tc50_K],
    ['In', 'at.%', String(p.rows[0].x), String(p.rows[0].target), String(p.rows[0].tc50)]);
  near(p.rows[0].tc50, 4 / 3); assert.notEqual(r.Tc50_K, String(Number(p.rows[0].tc50.toPrecision(12))));
  assert.doesNotMatch(csv, /7654|8765|9876|手填|预测|仅实称|仅曲线/);
  assert.equal(csv, trend.toCsv(trend.project(trend.collect(s), 'In', 'at', 'warming')));
});

test('damaged paired inputs stop the whole collection with their specimen/run, unlike valid null midpoints', () => {
  for (const [change, message] of [
    [s => s.curves.set(0, [a, null]), /S02.*第 2 次.*曲线/],
    [s => s.curves.set(0, [a, {...a, text: '2,0\n1,1\n3,1'}]), /S02.*第 2 次.*折返/],
    [s => s.curves.set(0, [a, {...a, min: 4.25}]), /S02.*第 2 次.*正常态/],
    [s => s.curves.set(0, [{...a, source: '合成演示（非实测）'}]), /S02.*第 1 次.*合成演示/],
    [s => s.curves.set(0, {}), /S02.*曲线/], [s => s.reviews.set(0, null), /S02.*实称/],
    [s => delete s.reviews.get(0).masses_g.In, /S02.*In/],
    [s => { s.base.molar_masses_g_mol = {Ga: weights.Ga}; }, /S02.*In.*原子量/],
    [s => { s.base.rows[1].components.pop(); }, /S02.*计划配比/],
    [s => { s.base.rows[1].components[0].wt_pct = NaN; }, /S02.*In.*计划配比/],
    [s => { s.base.rows[2].offset = 0; }, /S03.*偏移/], [s => s.curves.set(3, [a]), /偏移 3/],
    [s => { s.base.basis = null; }, /基准/], [s => { s.base.sweep.vary = 'Sn'; }, /元素/],
  ]) {
    const s = sheet(); pair(s, 0, [a]); change(s); assert.throws(() => trend.collect(s), message);
  }
  const s = sheet(); pair(s, 0, [a]);
  assert.throws(() => bench(['recipe-sheet.js']).collect(s), /S02.*第 1 次.*组件未载入/);
  const noCsv = bench(['recipe-sheet.js', 'curve-comparison.js', 'transition-math.js']);
  assert.throws(() => noCsv.toCsv(noCsv.project(noCsv.collect(s), 'Ga', 'at')), /CSV 导出组件未载入/);
});
