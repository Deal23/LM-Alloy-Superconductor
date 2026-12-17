const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const vm = require('node:vm');

// No DOM, API, model catalogue, browser storage or Node globals available to the codec.
const ctx = vm.createContext({}, {codeGeneration: {strings: false, wasm: false}});
for (const name of ['recipe-sheet.js', 'transition-math.js', 'recipe-batch.js']) {
  vm.runInContext(readFileSync(join(__dirname, '../app/static', name), 'utf8'), ctx);
}
const [batch, math, sheetMath] = vm.runInContext('[RecipeBatch, TransitionMath, RecipeSheet]', ctx);
const accept = () => {}; // The planner supplies its existing response checker; see the handoff test below.
const plain = x => JSON.parse(JSON.stringify(x)); // Cross-realm JSON data only, not Maps or Sets.
const pct = values => Object.entries(values).map(([element, percent]) => ({element, percent}));
const ratios = values => Object.entries(values).map(([element, ratio]) => ({element, ratio}));
const weights = {Ga: 69.723, In: 114.818, Sn: 118.71, Nb: 92.90637};

function weighedRow(offset, step, elementalGrams, stockGrams = null) {
  const sample_mass_g = Object.values(elementalGrams).reduce((a, b) => a + b), entries = Object.entries(elementalGrams);
  const moles = entries.reduce((sum, [e, g]) => sum + g / weights[e], 0);
  return {offset, delta_pct: offset * step, sample_mass_g, predicted_tc_k: null,
    components: entries.map(([element, mass_g]) => ({element, mass_g, wt_pct: 100 * mass_g / sample_mass_g,
      at_pct: 100 * (mass_g / weights[element]) / moles,
      ...(stockGrams ? {stock_g: stockGrams[element] ?? 0, add_g: mass_g - (stockGrams[element] ?? 0)} : {})}))};
}
function sheetFor(request, rows, extra = {}, source = null) {
  const elements = rows[0].components.map(p => p.element);
  const base = {basis: request.basis, elements, molar_masses_g_mol: Object.fromEntries(elements.map(e => [e, weights[e]])),
    sample_mass_g: request.sample_mass_g ?? null, fixed_component: request.fixed_component ?? null,
    sweep: request.sweep, rows, skipped: 2 * (request.sweep?.each_side ?? 0) + 1 - rows.length, skipped_mass: 0, model: null, ...extra};
  return {request, base, source, selected: new Set(rows.map(r => r.offset)), reviews: new Map(), curves: new Map(), prediction: null};
}
function regular(each_side = 1, fixed = false) {
  const sweep = each_side ? {vary: 'In', balance: 'Ga', each_side, step: 2} : null;
  const dose = fixed ? {fixed_component: {element: 'In', mass_g: 2.5}} : {sample_mass_g: 10};
  const q = {basis: 'wt', components: pct({Ga: 75, In: 25}), sweep, ...dose};
  const rows = Array.from({length: 2 * each_side + 1}, (_, i) => {
    const n = i - each_side, w = (25 + 2 * n) / 100;
    const r = weighedRow(n, 2, fixed ? {Ga: 2.5 / w - 2.5, In: 2.5} : {Ga: 10 - 10 * w, In: 10 * w});
    if (!fixed) r.sample_mass_g = 10;
    return r;
  });
  return sheetFor(q, rows, {}, fixed ? 'paper-ga-in-sn' : 42);
}
function stock(target = 'ratio', feed = 'ratio') {
  // One stock weighing of 0.01 mol Nb3Sn, plus exactly 0.01 mol Ga. Independent of either definition's basis.
  const masses = {Nb: 2.7871911, Sn: 1.1871}, stockMass = 3.9742911, full = {...masses, Ga: .69723};
  const row = weighedRow(0, 0, full, masses), formula = '（Nb₃Sn）₂', targetFormula = formula + 'Ga₂';
  const s = {...(feed === 'ratio' ? {basis: 'mass_ratio', components: ratios(masses)} : {basis: 'formula', formula}),
    policy: target === 'manual' ? 'outside' : 'minimum', mass_g: stockMass};
  const targetDef = target === 'manual' ? {components: pct({Nb: 60, Sn: 20, Ga: 20})} :
    target === 'ratio' ? {target_mass_ratio: ratios(full)} : {target_formula: targetFormula};
  const q = {basis: target === 'ratio' ? 'wt' : 'at', ...targetDef, fixed_stock: s, sweep: null};
  return sheetFor(q, [row], {fixed_stock: {...s, ...(feed === 'formula' ? {formula: '(Nb3Sn)2'} : {}),
    wt_fractions: {Nb: masses.Nb / stockMass, Sn: masses.Sn / stockMass}},
    ...(target === 'ratio' ? targetDef : target === 'formula' ? {target_formula: '(Nb3Sn)2Ga2'} : {})});
}
function curve(text = '\uFEFFT (K)\tR (Ω)\r\n3\t1\r\n2\t1\r\n1\t0\r\n0\t0\r\n', min = 2, max = 3, source = '本地文件：第 1 次.tsv') {
  const {tc50} = math.analyze(math.parse(text), min, max);
  return {text, source, min, max, tc50};
}
const zero = () => curve('0,0.5\n1,1\n2,1', 1, 2, '输入文本');
const unresolved = () => curve('0,1\n1,1\n2,1', 1, 2, '本地文件：flat.csv');
const review = () => ({masses_g: {Ga: 7.4, In: 2.6}, experiment_id: '样品 A', measured_tc_k: 0, note: '四探针；手工判据'});

function refuseChanges(text, edits) {
  for (const [description, edit] of Object.entries(edits)) {
    const archive = JSON.parse(text);
    edit(archive);
    assert.throws(() => batch.decode(JSON.stringify(archive), accept), /[\u3400-\u9fff]/, description);
  }
}

test('round trip is independent of models and retains every original sample, including unselected work and repeat scans', () => {
  const s = regular();
  s.selected = new Set([1]);
  s.reviews.set(-1, review()); s.reviews.set(1, {...review(), experiment_id: '另一份', measured_tc_k: null});
  s.prediction = {model: {key: 'PRIVATE_MODEL'}, predicted_tc_k: 98765};
  const raw = curve(), firstText = raw.text;
  batch.appendCurve(s, -1, raw); raw.text = 'changed outside'; raw.tc50 = 9;
  batch.appendCurve(s, -1, unresolved()); batch.appendCurve(s, 1, zero());
  const text = batch.encode(s), disk = JSON.parse(text);
  assert.deepEqual(disk.samples.map(r => [r.offset, r.selected, r.curves.length]), [[-1, false, 2], [0, false, 0], [1, true, 1]]);
  assert.doesNotMatch(text, /PRIVATE_MODEL|98765|model_key|"model"|predicted_tc_k|prediction/);
  const next = batch.decode('\uFEFF' + text, accept);
  assert.deepEqual(plain(next.request), s.request); assert.deepEqual(plain(next.base), s.base);
  assert.equal(next.source, 42); assert.equal(next.prediction, null); assert.deepEqual([...next.selected], [1]);
  assert.deepEqual(plain([...next.reviews]), [...s.reviews]);
  assert.deepEqual(plain(next.curves.get(-1)), [curve(), unresolved()]); assert.equal(next.curves.get(-1)[0].text, firstText);
  assert.equal(next.curves.get(-1)[1].tc50, null); assert.equal(next.curves.get(1)[0].tc50, 0);
  assert.equal(batch.encode(next), text);
  disk.samples.reverse(); // Metadata binds to offsets, never the order of auxiliary records in a file.
  assert.equal(batch.encode(batch.decode(JSON.stringify(disk), accept)), text);
  // The restored sheet is independent. Reporting no selected samples is legal for an archive (unlike a CSV).
  next.selected.clear(); next.reviews.get(-1).masses_g.In = 0; next.curves.get(-1).pop();
  assert.equal(batch.decode(batch.encode(next), accept).selected.size, 0); assert.equal(s.reviews.get(-1).masses_g.In, 2.6);
  assert.equal(s.curves.get(-1).length, 2); assert.equal(s.selected.size, 1);
});

test('fixed element and quick/manual stock modes preserve request spelling, calculated feeds and physical stock reviews', () => {
  const fixed = regular(1, true), restored = batch.decode(batch.encode(fixed), accept);
  assert.deepEqual(plain(restored.request), fixed.request); assert.deepEqual(plain(restored.base), fixed.base);
  assert.notEqual(restored.base.rows[0].sample_mass_g, restored.base.rows[2].sample_mass_g);
  for (const target of ['manual', 'ratio', 'formula']) for (const feed of ['ratio', 'formula']) {
    const s = stock(target, feed), record = {stock_mass_g: 3.94, masses_g: {Nb: 0, Sn: 0, Ga: .71}, measured_tc_k: null};
    s.reviews.set(0, record); batch.appendCurve(s, 0, curve()); batch.appendCurve(s, 0, zero());
    const next = batch.decode(batch.encode(s), accept);
    assert.deepEqual(plain(next.request), s.request); assert.deepEqual(plain(next.base), s.base);
    assert.deepEqual(plain(next.curves.get(0)), [curve(), zero()]); assert.deepEqual(plain(next.reviews.get(0)), record);
    const actual = sheetMath.actualComposition(next.base, next.reviews.get(0));
    assert.equal(actual.total_g, 3.94 + .71); assert.equal(actual.parts.get('Nb').mass_g, 3.94 * s.base.fixed_stock.wt_fractions.Nb);
    assert.equal(actual.measured_tc_k, null); // Not implicitly replaced by a repeat measurement or a calculated midpoint.
  }
});

test('manual stock sweep keeps per-row masses, skipped offsets and separate reviews and histories on unselected specimens', () => {
  const stock_g = {Ga: 6, In: 2}, fixed_stock = {basis: 'mass_ratio', components: ratios({Ga: 3, In: 1}), mass_g: 8, policy: 'minimum'};
  const q = {basis: 'wt', components: pct({Ga: 60, In: 20, Sn: 20}), fixed_stock, sweep: {vary: 'In', balance: 'Ga', step: 20, each_side: 2}};
  // Offset -2 is outside the composition range, and -1 cannot use the stock (target In would be zero).
  const s = sheetFor(q, [{Ga: 6, In: 2, Sn: 2}, {Ga: 6, In: 6, Sn: 3}, {Ga: 6, In: 18, Sn: 6}].map((feed, n) => weighedRow(n, 20, feed, stock_g)),
    {fixed_stock: {...fixed_stock, wt_fractions: {Ga: .75, In: .25}}, skipped_mass: 1});
  s.selected = new Set([0]); s.reviews.set(2, {stock_mass_g: 7.8, masses_g: {Ga: 0, In: 15.9, Sn: 6.1}});
  batch.appendCurve(s, 1, curve()); batch.appendCurve(s, 2, zero()); batch.appendCurve(s, 2, unresolved());
  const restored = batch.decode(batch.encode(s), accept);
  assert.deepEqual(plain(restored.base.rows.map(r => [r.offset, r.sample_mass_g])), [[0, 10], [1, 15], [2, 30]]);
  assert.equal(restored.base.skipped, 2); assert.equal(restored.base.skipped_mass, 1);
  assert.deepEqual([...restored.selected], [0]); assert.deepEqual(plain([...restored.reviews]), [...s.reviews]);
  assert.equal(restored.curves.has(0), false); assert.deepEqual(plain(restored.curves.get(2).map(c => c.tc50)), [0, null]);
  assert.throws(() => batch.appendCurve(restored, -1, zero()), /样品/);
});

test('decode hands only validated nominal geometry to the planner and requires a successful consistency check', () => {
  const s = regular(), text = batch.encode(s);
  let calls = 0;
  batch.decode(text, (base, request, original) => {
    calls++; assert.deepEqual(plain(request), s.request); assert.deepEqual(plain(base), s.base); assert.equal(original, null);
    assert.equal(base.model, null); assert.ok(base.rows.every(r => r.predicted_tc_k === null));
  });
  assert.equal(calls, 1);
  assert.throws(() => batch.decode(text), /校验/); assert.throws(() => batch.decode(text, () => false), /不符/);
  const disk = JSON.parse(text); disk.base.rows[0].components[0].mass_g *= 2;
  assert.throws(() => batch.decode(JSON.stringify(disk), () => { throw Error('称量不符'); }), /称量不符/);
  disk.request.receipt = 'must not be forwarded';
  assert.throws(() => batch.decode(JSON.stringify(disk), () => ++calls), /配方请求/); assert.equal(calls, 1);
  assert.equal(batch.encode(s), text);
});

test('wrong file types, versions, sources, bounds, ambiguous or extra request fields are rejected', () => {
  const text = batch.encode(regular());
  for (const bad of ['', '{', '[]', 'null', '\0\0[]', new Uint8Array()]) assert.throws(() => batch.decode(bad, accept), /批次/);
  refuseChanges(text, {
    format: f => f.format += '!', version: f => f.version++, 'string version': f => f.version = '1', encoding: f => f.encoding = 'UTF-16',
    source: f => f.source = '42', 'fractional row': f => f.source = 2.5, 'row before data': f => f.source = 1,
    'unsafe integer row': f => f.source = 1e20, 'missing source': f => delete f.source, 'unknown origin': f => f.source = 'paper',
    'model request': f => f.request.model_key = 'A', 'mixed mass modes': f => f.request.fixed_component = null,
    'mixed targets': f => f.request.target_formula = 'GaIn', 'unexpected metadata': f => f.request.components[0].measured_tc_k = 3,
    'too many components': f => f.request.components = Array(7).fill(f.request.components[0]), 'input basis': f => f.request.basis = 'mass_ratio',
    'string mass': f => f.request.sample_mass_g = '10', 'mass cap': f => f.request.sample_mass_g = 1e6 + 1,
    'mass floor': f => f.request.sample_mass_g = 1e-7, 'unknown symbol': f => f.request.components[0].element = 'Xx',
    'duplicate component': f => f.request.components[0].element = 'In', 'boolean percent': f => f.request.components[0].percent = true,
    'bad percent sum': f => f.request.components[0].percent--, 'negative percent': f => f.request.components[0].percent = -1,
    'sweep members': f => f.request.sweep.vary = 'Fe', 'identical vary/balance': f => f.request.sweep.balance = f.request.sweep.vary,
    'sweep count': f => f.request.sweep.each_side = 6, 'sweep step': f => f.request.sweep.step = 101,
    'extra top-level member': f => f.unsupported = true,
    'non-data member': f => Object.defineProperty(f.request, '__proto__', {enumerable: true, value: {notAField: true}}),
  });
  assert.throws(() => batch.decode(text.replace('"sample_mass_g":10', '"sample_mass_g":1e999'), accept), /质量/);
  refuseChanges(batch.encode(regular(1, true)), {
    'missing anchor': f => f.request.fixed_component.element = 'Cu', 'invalid grams': f => f.request.fixed_component.mass_g = -1,
  });
  refuseChanges(batch.encode(stock('formula', 'formula')), {
    'mixed shortcut and sweep': f => f.request.sweep = {vary: 'Ga', balance: 'Nb', each_side: 1, step: 1},
    'incorrect shortcut basis': f => f.request.basis = 'wt', 'invalid stock mass': f => f.request.fixed_stock.mass_g = '3',
    'invalid stock policy': f => f.request.fixed_stock.policy = 'custom', 'shortcut origin': f => f.source = 2,
    'ambiguous stock': f => f.request.fixed_stock.components = ratios({Nb: 3, Sn: 1}),
    'unsupported formula': f => f.request.target_formula = f.base.target_formula = 'Nb3SnGa<script>',
    'unbalanced group': f => f.request.target_formula = f.base.target_formula = '(Nb3SnGa',
    'zero stoichiometry': f => f.request.target_formula = f.base.target_formula = 'Nb0SnGa',
    'overlong formula': f => f.request.target_formula = f.base.target_formula = 'Nb' + '9'.repeat(256) + 'SnGa',
    'overdeep formula': f => f.request.target_formula = f.base.target_formula = '('.repeat(9) + 'Nb3SnGa' + ')'.repeat(9),
    'off-target stoichiometry': f => f.request.target_formula = f.base.target_formula = 'Nb2SnGa',
    'stock not in target': f => f.request.fixed_stock.formula = f.base.fixed_stock.formula = 'NbCu',
  });
  refuseChanges(batch.encode(stock()), {
    'ratio must be positive': f => f.request.target_mass_ratio[0].ratio = 0,
    'ratio is not percentage': f => f.request.fixed_stock.components[0] = {element: 'Nb', percent: 60},
    'ratio-fraction mismatch': f => Object.assign(f.base.fixed_stock.wt_fractions, {Nb: .5, Sn: .5}),
  });
});

test('invalid geometry, orphaned/duplicate/incomplete samples, invalid reviews and predictions cannot become a partial batch', () => {
  const s = regular(); s.reviews.set(-1, review()); s.selected.delete(-1);
  refuseChanges(batch.encode(s), {
    'model on disk': f => f.base.model = null, 'prediction on disk': f => f.base.rows[0].predicted_tc_k = 0,
    'geometry metadata': f => f.base.rows[0].extra = {}, 'stock-only columns': f => f.base.rows[0].components[0].add_g = 0,
    'missing baseline': f => { f.base.rows.splice(1, 1); f.base.skipped++; }, 'bad offset': f => f.base.rows[0].offset = -2,
    'duplicate row offset': f => f.base.rows[0].offset = 0, 'reordered rows': f => f.base.rows.reverse(),
    'wrong delta': f => f.base.rows[0].delta_pct = 0, 'incorrect skips': f => f.base.skipped = 1,
    'mass missing': f => delete f.base.molar_masses_g_mol.Ga, 'invalid atomic mass': f => f.base.molar_masses_g_mol.Ga = 1e307,
    'row mass out of range': f => f.base.rows[1].sample_mass_g = 1e-7, 'out-of-range percent': f => f.base.rows[0].components[0].at_pct = 101,
    'unexpected or missing part': f => f.base.rows[0].components.pop(), 'string grams': f => f.base.rows[0].components[0].mass_g = '0',
    'missing sample': f => f.samples.pop(), 'orphaned sample': f => f.samples[0].offset = '0',
    'duplicate binding': f => f.samples[1].offset = -1, 'non-boolean selection': f => f.samples[0].selected = 1,
    'empty measurements disguised as zero': f => f.samples[0].review.masses_g.Ga = null,
    'all-zero physical masses': f => f.samples[0].review.masses_g = {Ga: 0, In: 0},
    'foreign actual element': f => f.samples[0].review.masses_g.Cu = 1, 'negative measured Tc': f => f.samples[0].review.measured_tc_k = -1,
    'invalid experiment': f => f.samples[0].review.experiment_id = 'x'.repeat(81), 'note too long': f => f.samples[0].review.note = 'x'.repeat(161),
    'invalid Unicode': f => f.samples[0].review.note = '\ud800', 'stock grams on non-stock review': f => f.samples[0].review.stock_mass_g = 2,
  });
  const stocked = stock('manual', 'formula'); stocked.reviews.set(0, {stock_mass_g: 0, masses_g: {Nb: 0, Sn: 0, Ga: .5}});
  const good = batch.encode(stocked);
  assert.equal(batch.decode(good, accept).reviews.get(0).stock_mass_g, 0);
  refuseChanges(good, {'stock weighing absent': f => delete f.samples[0].review.stock_mass_g,
    'no stock allocation': f => delete f.base.rows[0].components[0].stock_g, 'no addition measurement': f => delete f.samples[0].review.masses_g.Sn});
  for (const edit of [s => s.selected.add('0'), s => s.reviews.set(2, review()), s => s.curves.set(2, []),
    s => s.base.rows[0].components[0].mass_g = Infinity, s => s.base.model = {key: 'A'},
    s => s.reviews.set(0, null), s => s.reviews.set(0, {...review(), measured_tc_k: NaN})]) {
    const damaged = regular(); edit(damaged); assert.throws(() => batch.encode(damaged), /[\u3400-\u9fff]/);
  }
});

test('append and decode reanalyze original curves, distinguish zero from null, and reject tagged demos without changing prior work', () => {
  const s = regular(); batch.appendCurve(s, 0, curve()); const history = s.curves.get(0), before = batch.encode(s);
  const badRecords = [{...zero(), tc50: null}, {...unresolved(), tc50: 0}, {...curve(), tc50: 1.50001},
    {...curve(), source: '合成演示（非实测）'}, {...curve(), extra: 'unknown'}, {...curve(), min: '2'},
    {...curve(), min: -1}, {...curve(), max: 20}, {...curve(), text: '0,1\n2,1\n1,1'}, {...curve(), tc50: '0'},
    {...curve(), source: ' '}, {...curve(), source: 'a'.repeat(301)}, {...curve(), text: ' '.repeat(1024 * 1024 + 1)},
    {...curve(), text: Array.from({length: 10001}, (_, i) => `${i},1`).join('\n')}];
  for (const bad of badRecords) {
    assert.throws(() => batch.appendCurve(s, 0, bad), /[\u3400-\u9fff]/);
    const f = JSON.parse(before); f.samples[0].curves.push(bad);
    assert.throws(() => batch.decode(JSON.stringify(f), accept), /[\u3400-\u9fff]/);
    assert.equal(s.curves.get(0), history); assert.equal(batch.encode(s), before);
  }
  for (const offset of ['0', 7, null]) assert.throws(() => batch.appendCurve(s, offset, zero()), /样品/);
  s.reviews.set(-1, {masses_g: {Ga: 0, In: 0}});
  assert.throws(() => batch.appendCurve(s, 0, zero()), /总质量/); assert.equal(s.curves.get(0), history);
});

test('append, save and V1 import exclude the bundled example by its values, not a filename or scan direction', () => {
  const s = regular(), before = batch.encode(s);
  const shipped = readFileSync(join(__dirname, '../app/static/examples/rt-synthetic.csv'), 'utf8');
  const reverse = '\uFEFF"T (K)"\t"R (Ω)"\r\n' + shipped.trim().split('\n').slice(1).reverse().join('\r\n').replaceAll(',', '\t');
  for (const text of [shipped, reverse]) {
    const renamed = curve(text, 6, 8, '本地文件：改名后.tsv'); // A valid window and a correctly recalculated Tc50.
    assert.throws(() => batch.appendCurve(s, 0, renamed), /合成演示/);
    assert.throws(() => batch.encode({...s, curves: new Map([[0, [renamed]]])}), /合成演示/);
    const disk = JSON.parse(before); disk.samples[0].curves.push(renamed);
    assert.throws(() => batch.decode(JSON.stringify(disk), accept), /合成演示/);
    assert.equal(batch.encode(s), before);
  }
  const other = curve(shipped.replace('4,0.2', '4,0.21'), 6, 8, '本地文件：rt-synthetic.csv');
  batch.appendCurve(s, 0, other); // A similar sweep (even the example filename) is not proof of origin.
  const saved = batch.encode(s);
  assert.equal(JSON.parse(saved).version, 1);
  assert.deepEqual(plain(batch.decode(saved, accept).curves.get(0)), [other]);
});

test('a curve-free V1 batch needs no math or comparison script; a measurement cannot bypass a missing validator', () => {
  const ctx = vm.createContext({});
  for (const name of ['recipe-sheet.js', 'recipe-batch.js']) vm.runInContext(readFileSync(join(__dirname, '../app/static', name), 'utf8'), ctx);
  const alone = vm.runInContext('RecipeBatch', ctx), before = batch.encode(regular()), restored = alone.decode(before, accept);
  assert.equal(alone.encode(restored), before);
  assert.throws(() => alone.appendCurve(restored, 0, curve()), /曲线分析组件未载入/); assert.equal(alone.encode(restored), before);
});

test('bound framing before allocating deeply nested or very wide JSON; never round underflowed file measurements to zero', () => {
  const s = regular(); s.reviews.set(0, {...review(), note: '文内标点不是 JSON 结构："}], [1e-999', experiment_id: 'E\\"1'});
  const text = batch.encode(s);
  assert.equal(batch.decode(text, accept).reviews.get(0).note, s.reviews.get(0).note);
  assert.throws(() => batch.decode(text.replace('"measured_tc_k":0', '"measured_tc_k":1e-999'), accept), /非零.*零/);
  assert.throws(() => batch.decode('['.repeat(1500) + ']'.repeat(1500), accept), /嵌套/);
  assert.throws(() => batch.decode('[' + '0,'.repeat(9000) + '0]', accept), /数据项/);
});

test('file limits count UTF-8 bytes and JSON escaping; a rejected append leaves a still-exportable batch', () => {
  const s = regular(), text = batch.encode(s);
  assert.equal(batch.MAX_BYTES, 16 * 1024 * 1024);
  const exact = text + ' '.repeat(batch.MAX_BYTES - Buffer.byteLength(text));
  assert.ok(batch.decode(exact, accept)); assert.throws(() => batch.decode(exact + ' ', accept), /16 MiB/);
  assert.throws(() => batch.decode('"' + '🔬'.repeat(batch.MAX_BYTES / 4) + '"', accept), /16 MiB/);
  // A vertical tab is whitespace in a numeric cell but six bytes when JSON-escaped (\u000b).
  const big = curve('0,' + '\v'.repeat(1024 * 1024 - 80) + '0.5\n1,1\n2,1', 1, 2);
  assert.ok(big.text.length < 1024 * 1024); assert.equal(big.tc50, 0);
  batch.appendCurve(s, 0, big); batch.appendCurve(s, -1, big);
  assert.throws(() => batch.appendCurve(s, 1, big), /容量|16 MiB/);
  assert.equal(s.curves.has(1), false); assert.equal(s.curves.get(0).length, 1); assert.equal(s.curves.get(-1).length, 1);
  const restored = batch.decode(batch.encode(s), accept); assert.equal(restored.curves.get(0)[0].text, big.text);
});

test('per-sample and batch curve counts are bounded across all rows regardless of selection', () => {
  const s = regular(3); s.selected.clear();
  for (const offset of [-3, -2, -1, 0]) for (let i = 0; i < 16; ++i) batch.appendCurve(s, offset, zero());
  const full = batch.encode(s);
  assert.throws(() => batch.appendCurve(s, 0, zero()), /16 条/);
  assert.throws(() => batch.appendCurve(s, 1, zero()), /64 条/); assert.equal(batch.encode(s), full);
  refuseChanges(full, {'per sample': f => f.samples[0].curves.push(zero()), 'total': f => f.samples[6].curves.push(zero())});
  assert.equal(batch.decode(full, accept).selected.size, 0);
});
