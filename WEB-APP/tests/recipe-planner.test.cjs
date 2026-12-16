const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const vm = require('node:vm');

const script = name => readFileSync(join(__dirname, '../app/static', name), 'utf8');
const options = () => ({ elements: ['Ga', 'In', 'Sn', 'Nb', 'Cu', 'Ti'], models: ['A', 'B'].map(key => ({key, name: `模型 ${key}`})) });
// Fixture response, not a second conversion implementation. at_pct can be supplied by a test.
function reply({basis, sample_mass_g = null, fixed_component = null, components, sweep, model_key}, offsets) {
  const model = options().models.find(m => m.key === model_key) || null;
  const sides = sweep?.each_side ?? 0;
  const rows = (offsets ?? Array.from({length: 2 * sides + 1}, (_, i) => i - sides)).map(offset => {
    const delta_pct = offset * (sweep?.step || 0);
    const parts = components.map(({element, percent}) => {
      const wt_pct = percent + (element === sweep?.vary ? delta_pct : element === sweep?.balance ? -delta_pct : 0);
      return {element, wt_pct, at_pct: wt_pct};
    });
    const grams = sample_mass_g ?? fixed_component.mass_g / (parts.find(c => c.element === fixed_component.element).wt_pct / 100);
    return {offset, delta_pct, sample_mass_g: grams, predicted_tc_k: model ? 2 + 2 * offset : null,
      components: parts.map(c => ({...c, mass_g: c.element === fixed_component?.element ? fixed_component.mass_g : grams * (c.wt_pct / 100)}))};
  });
  const elements = components.map(c => c.element), masses = {Ga: 69.723, In: 114.818, Sn: 118.71, Nb: 92.90637, Cu: 63.546, Ti: 47.867};
  return {basis, sample_mass_g, fixed_component, elements, molar_masses_g_mol: Object.fromEntries(elements.map(e => [e, masses[e]])),
    sweep, rows, skipped: 0, skipped_mass: 0, model};
}

function bench(withReference = false) {
  const nodes = new Map(), requests = [], exports = [], downloads = [], tabs = [], messages = [], references = [];
  const server = {options, plan: reply, allowReplace: false, confirmations: 0};
  function node(id) {
    if (!nodes.has(id)) nodes.set(id, {id, _value: '', get value() { return this._value; }, set value(v) { this._value = String(v); },
      textContent: '', innerHTML: '', dataset: {}, events: {},
      validity: {valid: true, badInput: false}, classList: {contains: () => true}, focus() {}, querySelectorAll: () => [],
      addEventListener(type, fn) { this.events[type] = fn; }});
    return nodes.get(id);
  }
  const context = vm.createContext({
    Blob, document: {getElementById: node, addEventListener() {}},
    confirm() { server.confirmations++; return server.allowReplace; },
    ...(withReference ? {RecipeReference: {setPlan: plan => references.push(plan)}} : {}),
    notify: msg => messages.push(msg), navigate: tab => tabs.push(tab), save: (blob, name) => downloads.push({blob, name}),
    async api(url, init) {
      if (url === '/api/recipes/options') return server.options();
      assert.equal(url, '/api/recipes/plan'); assert.equal(init.method, 'POST');
      const body = JSON.parse(init.body); requests.push(body); return server.plan(body);
    },
  });
  vm.runInContext(script('app.js'), context); // Use real $, $$, escapeHtml. No DOMContentLoaded event.
  vm.runInContext('fetchJson = api; switchTab = navigate; downloadBlob = save; toast = notify;', context);
  const realSheet = vm.runInContext(`(() => {${script('recipe-sheet.js')}\nreturn RecipeSheet;})()`, context);
  context.RecipeSheet = {...realSheet, toCsv(plan, offsets, source, reviews) {
    const csv = realSheet.toCsv(plan, offsets, source, reviews);
    exports.push({plan, offsets: Array.from(offsets), source, csv}); return csv;
  }};
  vm.runInContext(script('weigh-review.js'), context);
  const planner = vm.runInContext(script('recipe-planner.js') + '\nRecipePlanner', context);
  planner.init();
  const el = name => node(`recipe-${name}`);
  const fire = (id, type = 'click', target = el(id)) => el(id).events[type]({target, preventDefault() {}});
  const field = (id, value, type = 'input') => { el(id).value = value; return fire(id, type); };
  const percent = (i, value) => fire('components', 'input', {dataset: {recipePercent: i}, value});
  const fixed = (element, grams) => {
    field('mass-mode', 'component', 'change'); field('fixed-element', element, 'change'); field('fixed-mass', grams);
  };
  const pick = (i, checked) => fire('table', 'change', {dataset: {recipeOffset: String(i)}, checked});
  const actual = (name, value) => { const input = el(`review-${name}`); input.value = value; fire('review-form', 'input', input); };
  const specimen = offset => field('review-specimen', String(offset), 'change');
  const saveReview = () => fire('review-form', 'submit');
  return {el, fire, field, percent, fixed, pick, actual, specimen, saveReview, planner, server, requests, exports, downloads, tabs, messages, references};
}

function assertCleared(w) {
  assert.equal(w.el('result').hidden, true);
  assert.equal(w.el('export').disabled, true); assert.equal(w.el('predict').disabled, true);
  assert.equal(w.el('table').innerHTML, ''); assert.equal(w.el('selection').textContent, '');
  assert.equal(w.references.at(-1), null);
  const n = w.exports.length; w.fire('export'); assert.equal(w.exports.length, n);
}

test('mass controls are labeled in grams; weighing and source details are disclosed on demand', () => {
  const html = readFileSync(join(__dirname, '../app/templates/recipe_planner.html'), 'utf8');
  for (const [field, label] of [['mass-mode', '质量条件'], ['mass', '每份总质量（g）'],
    ['fixed-element', '固定元素'], ['fixed-mass', '该元素每份质量（g）']]) {
    assert.ok(html.includes(`<label for="recipe-${field}">${label}</label>`));
    assert.ok(html.includes(`id="recipe-${field}"`));
  }
  assert.match(html, /<option value="total">每份总质量<\/option>\s*<option value="component">固定单个元素质量<\/option>/);
  assert.match(html, /每份固定该元素的克数，总质量按配比换算/);
  const help = html.match(/<details\b[^>]*>([\s\S]*?)<\/details>/)[1];
  assert.match(help, /<summary>称量说明<\/summary>/);
  for (const detail of ['recipe-source-detail', 'recipe-basis-hint', 'periodictable', '舍入']) assert.ok(help.includes(detail));
  const fields = html.match(/<fieldset id="recipe-editor-fields"[\s\S]*?id="recipe-generate"[^<]*<\/button>\s*<\/fieldset>/)[0];
  for (const id of ['mass', 'fixed-mass', 'components', 'sweep', 'add', 'basis', 'generate']) assert.ok(fields.includes(`id="recipe-${id}"`));
  for (const id of ['unlock', 'review-save', 'export', 'predict']) assert.ok(html.includes(`id="recipe-${id}"`) && !fields.includes(`id="recipe-${id}"`));
  const review = html.match(/<details id="recipe-review" class="context-help">([\s\S]*?)<\/details>/)[1];
  assert.match(review, /不上传、不写入训练数据/); assert.match(review, /刷新前.*导出 CSV/);
  for (const name of ['specimen', 'experiment', 'tc', 'note']) assert.ok(review.includes(`<label for="recipe-review-${name}">`));
  assert.match(review, /type="submit" id="recipe-review-save"/);
});

test('default model-free example; subset totals and CSV keep original offsets, specimen numbering and sweep', async () => {
  const w = bench();
  await w.planner.open();
  assert.deepEqual(w.requests, [{basis: 'wt', sample_mass_g: 10, components: [{element: 'Ga', percent: 75}, {element: 'In', percent: 25}],
    sweep: {vary: 'In', balance: 'Ga', step: 2, each_side: 1}}]);
  assert.match(w.el('selection').textContent, /3 \/ 3 份 · 共 30 g/);
  assert.match(w.el('totals').textContent, /Ga 22.5 g · In 7.5 g/);
  w.pick(-1, false); w.pick(0, false);
  assert.equal(w.el('select-all').indeterminate, true);
  assert.match(w.el('totals').textContent, /Ga 7.3 g · In 2.7 g/);
  assert.match(w.el('table').innerHTML, /S03<small>In \+2 点/);
  w.fire('export');
  const {offsets, source, plan} = w.exports[0];
  assert.deepEqual(offsets, [1]); assert.equal(source, null); assert.equal(plan.rows.length, 3);
  assert.deepEqual(plan.sweep, w.requests[0].sweep);
  assert.equal(w.downloads[0].name, 'LMSC_recipe_sheet.csv');
  assert.deepEqual(Buffer.from(await w.downloads[0].blob.arrayBuffer()), Buffer.from(w.exports[0].csv));
  assert.match(w.exports[0].csv, /"S03"/); assert.doesNotMatch(w.exports[0].csv, /"S01"|"S02"/);
  w.fire('table', 'change', {id: 'recipe-select-all', checked: false});
  assert.equal(w.el('export').disabled, true);
  w.fire('export'); assert.equal(w.exports.length, 1);
});

test('fixed grams are independent of total grams; each candidate and selection carry their own total', async () => {
  const w = bench(true); await w.planner.open();
  assert.equal(w.el('mass-mode').value, 'total'); assert.equal(w.el('fixed-mass').disabled, true);
  w.field('mass', '47'); w.field('mass-mode', 'component', 'change');
  assertCleared(w); assert.equal(w.el('mass').disabled, true); assert.equal(w.el('fixed-hint').hidden, false);
  assert.equal(w.el('fixed-mass').value, ''); assert.equal(w.el('fixed-element').value, '');
  assert.deepEqual([...w.el('fixed-element').innerHTML.matchAll(/value="([^"]*)"/g)].map(m => m[1]), ['', 'Ga', 'In']);
  w.field('fixed-element', 'In', 'change'); w.field('fixed-mass', '3'); w.field('step', '5');
  await w.fire('form', 'submit');
  const plain = w.requests.at(-1);
  assert.deepEqual(plain.fixed_component, {element: 'In', mass_g: 3}); assert.ok(!('sample_mass_g' in plain));
  assert.match(w.el('count').textContent, /3 份 · 每份固定 In 3 g/);
  assert.deepEqual([...w.el('table').innerHTML.matchAll(/总质量：([\d.]+) g/g)].map(m => m[1]), ['15', '12', '10']);
  w.pick(-1, false);
  assert.match(w.el('selection').textContent, /2 \/ 3 份 · 共 22 g/);
  assert.equal(w.el('totals').textContent, 'Ga 16 g · In 6 g');
  await w.fire('predict'); w.fire('export');
  assert.deepEqual(w.requests.at(-1), {...plain, model_key: 'A'});
  assert.equal(w.exports.at(-1).plan.model.key, 'A'); assert.deepEqual(w.exports.at(-1).offsets, [0, 1]);
  assert.equal(w.exports.at(-1).plan.sample_mass_g, null);
  w.field('mass-mode', 'total', 'change'); assertCleared(w);
  assert.equal(w.el('mass').value, '47'); assert.equal(w.el('fixed-hint').hidden, true);
  await w.fire('form', 'submit');
  assert.equal(w.requests.at(-1).sample_mass_g, 47); assert.ok(!('fixed_component' in w.requests.at(-1)));
  w.field('mass-mode', 'component', 'change');
  assert.equal(w.el('fixed-element').value, 'In'); assert.equal(w.el('fixed-mass').value, '3');
});

test('mass-infeasible and out-of-ratio gradients have distinct skip counts and never enter selection', async () => {
  const w = bench(); await w.planner.open(); w.fixed('In', '3'); w.field('step', '25'); w.field('each-side', '2');
  // offset -2 is out of ratio range; at -1 the composition is valid but contains no In.
  w.server.plan = q => ({...reply(q, [0, 1, 2]), skipped: 2, skipped_mass: 1});
  await w.fire('form', 'submit'); w.fire('export');
  assert.match(w.el('skipped').textContent, /跳过 2 份.*1 份超出比例范围.*1 份.*In.*为 0 或总质量超过 1000000 g/);
  assert.match(w.el('selection').textContent, /3 \/ 3 份 · 共 22 g/);
  assert.deepEqual(w.exports.at(-1).offsets, [0, 1, 2]);
});

test('out-of-range offsets are reported, not counted or exported as specimens', async () => {
  const w = bench(); await w.planner.open(); w.field('step', '50');
  w.server.plan = q => {
    const plan = reply(q);
    return {...plan, rows: plan.rows.filter(r => r.offset >= 0), skipped: 1};
  };
  await w.fire('form', 'submit'); w.fire('export');
  assert.equal(w.el('skipped').hidden, false); assert.match(w.el('skipped').textContent, /跳过 1 份/);
  assert.match(w.el('selection').textContent, /2 \/ 2 份 · 共 20 g/);
  assert.deepEqual(w.exports.at(-1).offsets, [0, 1]);
});

test('changing a model cancels its pending response; incompatibility and model removal keep the plain sheet and selection', async () => {
  const w = bench(true); await w.planner.open(); w.pick(-1, false);
  const plain = w.references.at(-1);
  let finish;
  w.server.plan = q => new Promise(resolve => { finish = () => resolve(reply(q)); });
  const old = w.fire('predict');
  assert.equal(w.requests.at(-1).model_key, 'A');
  w.field('model', 'B', 'change'); finish(); await old;
  assert.doesNotMatch(w.el('summary').textContent, /预测模型/);
  assert.equal(w.references.at(-1), plain);
  w.server.plan = () => { throw Error('元素不在模型训练范围'); };
  await w.fire('predict'); w.fire('export');
  assert.match(w.el('prediction-status').textContent, /保留无预测/);
  assert.equal(w.exports.at(-1).plan, plain); assert.deepEqual(w.exports.at(-1).offsets, [0, 1]);
  w.server.plan = reply; await w.fire('predict');
  assert.match(w.el('table').innerHTML, /预测 Tc：0 K/);
  assert.match(w.el('table').innerHTML, /ΔTc：-2 K/);
  assert.equal(w.references.at(-1).model.key, 'B');
  w.server.options = () => ({...options(), models: []});
  const n = w.requests.length; await w.planner.open(); w.fire('export');
  assert.equal(w.requests.length, n); assert.equal(w.el('no-model').hidden, false);
  assert.equal(w.references.at(-1), plain); assert.equal(w.exports.at(-1).plan, plain);
  assert.doesNotMatch(w.el('table').innerHTML, /ΔTc/);
});

test('partial model output is not attached to a valid weighing sheet', async () => {
  const w = bench(); await w.planner.open();
  w.server.plan = q => { const plan = reply(q); plan.rows[0].predicted_tc_k = null; return plan; };
  await w.fire('predict'); w.fire('export');
  assert.match(w.el('prediction-status').textContent, /已保留无预测/);
  assert.equal(w.exports.at(-1).plan.model, null);
});

test('edits invalidate the sheet and reference immediately; a late weighing result cannot revive either', async () => {
  const w = bench(true); await w.planner.open();
  let finish;
  w.server.plan = q => new Promise(resolve => { finish = () => resolve(reply(q)); });
  w.field('mass', '20'); const old = w.fire('form', 'submit');
  w.percent(0, '74'); finish(); await old;
  assert.equal(w.references.at(-1), null); assert.equal(w.el('result').hidden, true);
  assert.equal(w.el('export').disabled, true); assert.match(w.el('total').textContent, /99 wt%/);
  const n = w.requests.length; await w.fire('form', 'submit');
  assert.equal(w.requests.length, n); assert.match(w.el('status').textContent, /合计 100/);
  await w.planner.open(); assert.equal(w.el('mass').value, '20'); assert.match(w.el('total').textContent, /99 wt%/);
  w.percent(0, '75'); w.fire('add');
  w.fire('components', 'change', {dataset: {recipeElement: 2}, value: 'Sn'});
  await w.fire('form', 'submit'); assert.equal(w.requests.length, n); // Empty percentage is not a numeric zero.
  w.percent(2, '0'); w.server.plan = reply; await w.fire('form', 'submit');
  assert.deepEqual(w.requests.at(-1).components[2], {element: 'Sn', percent: 0});
  assert.equal(w.references.at(-1).sample_mass_g, 20);
});

test('changing an anchor invalidates immediately; renaming or removing it requires explicit reselection', async () => {
  const w = bench(true); await w.planner.open(); await w.fire('example-ga-in-sn');
  w.fixed('In', '2'); await w.fire('form', 'submit');
  w.field('fixed-element', 'Ga', 'change'); assertCleared(w);
  await w.fire('form', 'submit'); assert.deepEqual(w.requests.at(-1).fixed_component, {element: 'Ga', mass_g: 2});
  const rename = value => w.fire('components', 'change', {dataset: {recipeElement: 0}, value});
  rename('Ti'); assertCleared(w); assert.equal(w.el('fixed-element').value, '');
  assert.match(w.el('status').textContent, /Ga.*重新选择/); assert.doesNotMatch(w.el('fixed-element').innerHTML, />Ga</);
  rename('Ga'); assert.equal(w.el('fixed-element').value, ''); // Reappearance is not consent.
  const n = w.requests.length; await w.fire('form', 'submit'); assert.equal(w.requests.length, n);
  assert.match(w.el('status').textContent, /请选择.*固定元素/);
  w.field('fixed-element', 'Sn', 'change'); await w.fire('form', 'submit');
  w.fire('components', 'click', {closest: s => s === '[data-recipe-remove]' ? {dataset: {recipeRemove: '2'}} : null});
  assertCleared(w); assert.equal(w.el('fixed-element').value, ''); assert.match(w.el('status').textContent, /Sn.*重新选择/);
  const afterRemove = w.requests.length;
  w.field('fixed-element', 'Sn', 'change'); await w.fire('form', 'submit'); // Reject even a stale control value.
  assert.match(w.el('status').textContent, /请选择.*固定元素/);
  w.field('fixed-element', 'In', 'change'); w.percent(1, '0'); w.percent(0, '100'); await w.fire('form', 'submit');
  assert.match(w.el('status').textContent, /固定元素 In.*大于 0/); assert.equal(w.requests.length, afterRemove);
});

test('fixed grams enforce the inclusive input bounds; total-mass feasibility is decided by the server', async () => {
  const w = bench(true); await w.planner.open(); w.fixed('Ga', '');
  w.el('sweep').checked = false; w.fire('sweep', 'change'); w.percent(0, '100'); w.percent(1, '0');
  const n = w.requests.length;
  for (const invalid of ['', 'NaN', '-1', '0', '0.0000009', '1000001']) {
    w.field('fixed-mass', invalid); await w.fire('form', 'submit');
    assert.equal(w.requests.length, n); assert.match(w.el('status').textContent, /固定元素质量.*0\.000001.*1000000 g/);
  }
  for (const limit of ['0.000001', '1000000']) {
    w.field('fixed-mass', limit); await w.fire('form', 'submit');
    assert.equal(w.requests.at(-1).fixed_component.mass_g, Number(limit)); assert.equal(w.el('export').disabled, false);
  }
  w.server.plan = () => { throw Error('基准总质量超过上限'); };
  w.percent(0, '75'); w.percent(1, '25'); await w.fire('form', 'submit');
  assert.equal(w.requests.length, n + 3); assert.match(w.el('status').textContent, /基准总质量超过上限/); assertCleared(w);
});

test('imports stored atomic fractions, not the formula or measured Tc; refuses unsupported counts and protects edits', async () => {
  const w = bench(); w.field('mass', '13'); w.fixed('Ga', '4');
  const sample = {row: 42, formula: 'GaIn', tc_k: 987, composition: [{element: 'Ga', fraction: .123456789}, {element: 'In', fraction: .876543211}]};
  for (const count of [1, 7]) assert.equal(w.planner.fromSample({...sample, composition: Array(count).fill(sample.composition[0])}), false);
  assert.equal(w.server.confirmations, 0); assert.match(w.messages.at(-1), /2–6/);
  assert.equal(w.planner.fromSample(sample), false); assert.equal(w.server.confirmations, 1);
  assert.equal(w.el('mass').value, '13'); assert.equal(w.el('mass-mode').value, 'component'); assert.deepEqual(w.tabs, []);
  w.server.allowReplace = true; assert.equal(w.planner.fromSample(sample), true); await w.planner.open();
  assert.equal(w.el('mass-mode').value, 'total'); assert.equal(w.el('fixed-mass').value, '');
  assert.deepEqual(w.tabs, ['recipes']);
  assert.deepEqual(w.requests[0], {basis: 'at', sample_mass_g: 10, components: sample.composition.map(c => ({element: c.element, percent: c.fraction * 100})), sweep: null});
  assert.match(w.el('source').textContent, /样本馆.*第 42 行/);
  assert.match(w.el('source-detail').textContent, /superconductors\.csv 第 42 行/);
  assert.doesNotMatch(w.el('source').textContent + w.el('table').innerHTML, /987 K/);
  w.fire('export'); assert.equal(w.exports.at(-1).source, 42);
  w.fixed('In', '1.5'); await w.fire('example-ga-in-sn'); w.fire('export');
  assert.equal(w.el('mass-mode').value, 'total'); assert.equal(w.el('fixed-element').value, '');
  assert.equal(w.requests.at(-1).sample_mass_g, 10); assert.ok(!('fixed_component' in w.requests.at(-1)));
  assert.deepEqual(w.requests.at(-1).components.map(c => c.percent), [67, 20.5, 12.5]);
  assert.match(w.el('source').textContent, /研究配比/);
  assert.match(w.el('source-detail').textContent, /alloy_prediction\.csv 第 2 行/);
  assert.equal(w.exports.at(-1).source, 'paper-ga-in-sn'); assert.equal(w.exports.at(-1).plan.model, null);
});

test('fill balance is explicit, basis-aware and will not repair an overfull set of other elements', async () => {
  const w = bench(); await w.planner.open(); await w.fire('example-ga-in-sn');
  const fillGa = () => w.fire('components', 'click', {closest: s => s === '[data-recipe-fill]' ? {dataset:{recipeFill:'0'}} : null});
  w.percent(1, '22.5'); fillGa();
  assert.equal(w.el('percent-0').value, '65');
  assert.match(w.el('total').textContent, /100 wt%/);
  assert.equal(w.el('export').disabled, true);
  await w.fire('form', 'submit'); assert.equal(w.requests.at(-1).components[0].percent, 65);
  w.percent(1, '91'); fillGa();
  assert.match(w.el('status').textContent, /超过 100%/);
  assert.equal(w.el('percent-0').value, '65');
});

test('switching units uses an unswept, model-free server baseline and discards old step units; traces remain visible', async () => {
  const w = bench(); await w.planner.open();
  w.server.plan = q => {
    const p = reply(q);
    p.rows[0].components[0].at_pct = 100 - 3e-9; p.rows[0].components[1].at_pct = 3e-9;
    return p;
  };
  await w.field('basis', 'at', 'change');
  assert.equal(w.requests.at(-1).basis, 'wt'); assert.equal(w.requests.at(-1).sweep, null);
  assert.equal('model_key' in w.requests.at(-1), false);
  assert.equal(w.el('basis').value, 'at'); assert.equal(w.el('sweep').checked, false); assert.equal(w.el('step').value, '');
  assert.equal(w.el('export').disabled, true);
  w.server.plan = reply; await w.fire('form', 'submit');
  assert.deepEqual(w.requests.at(-1).components.map(c => c.percent), [100 - 3e-9, 3e-9]);
  assert.match(w.el('totals').textContent, /In 3e-10 g/);
});

test('composition units can change before the researcher chooses which mass to fix', async () => {
  const w = bench(); await w.planner.open(); w.fixed('', '');
  await w.field('basis', 'at', 'change');
  assert.equal(w.requests.at(-1).sample_mass_g, 1); assert.equal(w.el('basis').value, 'at');
  assert.equal(w.el('fixed-element').value, ''); assert.equal(w.el('fixed-mass').value, '');
  await w.fire('form', 'submit'); assert.equal(w.el('export').disabled, true);
  assert.match(w.el('status').textContent, /选择.*固定元素/);
});

test('fixed-element validation retains trace grams representable only if multiplied before division', async () => {
  const w = bench(); await w.planner.open(); w.el('sweep').checked = false;
  w.fixed('Ga', '100'); w.percent(0, '100'); w.percent(1, '5e-324');
  w.server.plan = q => { const p = reply(q); p.rows[0].components[1].mass_g = Number.MIN_VALUE; return p; };
  await w.fire('form', 'submit'); w.fire('export');
  assert.equal(w.exports.at(-1).plan.rows[0].components[1].mass_g, Number.MIN_VALUE);
});

test('unit conversion preserves the fixed symbol and grams, not the previous sheet, reference or prediction', async () => {
  const w = bench(true); await w.planner.open(); w.fixed('In', '3.0'); await w.fire('form', 'submit'); await w.fire('predict');
  assert.equal(w.references.at(-1).model.key, 'A');
  let finish;
  w.server.plan = q => new Promise(resolve => { finish = () => {
    const p = reply(q); p.rows[0].components[0].at_pct = 83; p.rows[0].components[1].at_pct = 17; resolve(p);
  }; });
  const converting = w.field('basis', 'at', 'change'); assertCleared(w);
  assert.equal(w.el('prediction-status').textContent, ''); assert.equal(w.el('basis').value, 'wt');
  const q = w.requests.at(-1);
  assert.equal(q.sample_mass_g, 1); assert.ok(!('fixed_component' in q) && !('model_key' in q));
  assert.equal(q.basis, 'wt'); assert.equal(q.sweep, null);
  finish(); await converting; assertCleared(w);
  assert.equal(w.el('basis').value, 'at'); assert.equal(w.el('mass-mode').value, 'component');
  assert.equal(w.el('fixed-element').value, 'In'); assert.equal(w.el('fixed-mass').value, '3.0'); assert.equal(w.el('sweep').checked, false);
  const atomicReply = q => {
    const p = reply(q), r = p.rows[0]; r.sample_mass_g = 12;
    Object.assign(r.components[0], {wt_pct: 75, mass_g: 9}); Object.assign(r.components[1], {wt_pct: 25, mass_g: 3});
    return p;
  };
  w.server.plan = atomicReply; await w.fire('form', 'submit');
  assert.deepEqual(w.requests.at(-1).components.map(c => c.percent), [83, 17]); assert.equal(w.requests.at(-1).basis, 'at');
  assert.match(w.el('table').innerHTML, /总质量：12 g/); // 17 at% is not the weight fraction.
  w.server.plan = q => new Promise(resolve => { finish = () => resolve(atomicReply(q)); });
  const late = w.fire('predict'); w.field('fixed-mass', '4.5'); assertCleared(w);
  finish(); await late; assertCleared(w); assert.equal(w.el('prediction-status').textContent, '');
});

test('incomplete, nonfinite or mismatched mass constraints and row totals never become exportable', async () => {
  const w = bench(true); await w.planner.open();
  async function reject(label, damage) {
    w.server.plan = q => { const p = reply(q); damage(p); return p; };
    await w.fire('form', 'submit');
    assert.match(w.el('status').textContent, /称量单不完整或与请求不符/, label); assertCleared(w);
  }
  await reject('total target', p => { p.sample_mass_g = null; });
  await reject('ambiguous mode', p => { p.fixed_component = {element: 'Ga', mass_g: 7.5}; });
  await reject('per-row total', p => { p.rows[0].sample_mass_g *= 2; });
  w.fixed('In', '3');
  for (const [label, damage] of Object.entries({
    'missing total echo': p => { delete p.sample_mass_g; }, 'missing anchor': p => { delete p.fixed_component; },
    'wrong element': p => { p.fixed_component.element = 'Ga'; }, 'wrong grams': p => { p.fixed_component.mass_g = 2; },
    'missing row total': p => { delete p.rows[1].sample_mass_g; }, 'nonfinite total': p => { p.rows[0].sample_mass_g = NaN; },
    'total exceeds cap': p => { p.rows[0].sample_mass_g = 1e6 + 1; }, 'missing ingredient': p => { p.rows[0].components.pop(); },
    'inconsistent ingredient': p => { p.rows[0].components[0].mass_g += 1; }, 'unaccounted row': p => { p.rows.pop(); },
    'bad skip count': p => { p.skipped_mass = 1; },
    'wrong anchor in a balanced row': p => { const r = p.rows[1]; r.sample_mass_g *= 2; r.components.forEach(c => { c.mass_g *= 2; }); },
  })) await reject(label, damage);
});

test('a prediction cannot substitute different weights even with the same offsets, input at% and fixed grams', async () => {
  const w = bench(true); await w.planner.open(); w.fixed('In', '3');
  await w.field('basis', 'at', 'change'); await w.fire('form', 'submit');
  const plain = w.references.at(-1);
  w.server.plan = q => {
    const p = reply(q), r = p.rows[0]; r.sample_mass_g = 6;
    r.components.forEach(c => { c.wt_pct = 50; c.mass_g = 3; });
    return p;
  };
  await w.fire('predict'); w.fire('export');
  assert.match(w.el('prediction-status').textContent, /与原单不一致.*保留无预测/);
  assert.equal(w.references.at(-1), plain); assert.equal(w.exports.at(-1).plan, plain); assert.equal(plain.model, null);
  assert.match(w.el('table').innerHTML, /总质量：12 g/); assert.doesNotMatch(w.el('table').innerHTML, /预测 Tc/);
});

test('model-free reviews are independent per specimen; selection, optional notes and one-row deletion reach the real CSV only', async () => {
  const w = bench(); w.server.options = () => ({...options(), models: []}); await w.planner.open();
  assert.equal(w.el('review').open, false); assert.equal(w.el('review-specimen').value, '0');
  assert.equal(w.el('review-tc').value, ''); assert.equal(w.el('review-mass-Ga').value, '');
  assert.match(w.el('review-masses').innerHTML, /label for="recipe-review-mass-Ga".*目标 7\.5 g/);
  w.actual('mass-Ga', '7.2'); w.actual('mass-In', '2.8'); w.actual('experiment', 'base-id'); w.actual('tc', '0'); w.actual('note', '50% Rn'); w.saveReview();
  assert.equal(w.el('review-result').hidden, false); assert.match(w.el('review-comparison').innerHTML, /7\.5 → 7\.2<small>Δ -0\.3/);
  assert.match(w.el('review-comparison').innerHTML, /75 → 72<small>Δ -3/);
  assert.match(w.el('selection').textContent, /含 1 份实称/);
  w.pick(1, false); w.specimen(1);
  assert.equal(w.el('review-result').hidden, true); assert.equal(w.el('review-mass-Ga').value, '');
  assert.equal(w.el('review-tc').value, ''); assert.equal(w.el('review-note').value, '');
  w.actual('mass-Ga', '0'); w.actual('mass-In', '3'); w.actual('experiment', 'last-id'); w.saveReview();
  assert.match(w.el('review-status').textContent, /未勾选/); assert.match(w.el('review-count').textContent, /2 \/ 3/);
  w.pick(-1, false); w.fire('export'); assert.match(w.exports.at(-1).csv, /"S02","base-id"/);
  assert.match(w.exports.at(-1).csv, /50% Rn/); assert.doesNotMatch(w.exports.at(-1).csv, /last-id|"S01"/);
  w.pick(1, true); w.specimen(0); assert.equal(w.el('review-tc').value, '0'); assert.equal(w.el('review-note').value, '50% Rn');
  w.actual('note', 'onset'); w.saveReview(); w.fire('export'); assert.match(w.exports.at(-1).csv, /onset/);
  assert.match(w.exports.at(-1).csv, /"S03","last-id"/); assert.doesNotMatch(w.exports.at(-1).csv, /50% Rn/);
  w.fire('review-delete'); assert.match(w.el('review-count').textContent, /2 \/ 3/); // Cancelled confirmation.
  w.server.allowReplace = true; w.fire('review-delete'); w.fire('export');
  assert.doesNotMatch(w.exports.at(-1).csv, /base-id|onset/); assert.match(w.exports.at(-1).csv, /last-id/);
  w.specimen(1); assert.equal(w.el('review-mass-Ga').value, '0'); assert.equal(w.el('review-tc').value, '');
  assert.equal(w.requests.length, 1); // Weighing request only; never a review POST, file upload, model call or training write.
});

test('partial or invalid input never overwrites a saved record; export of other checked rows is independent', async () => {
  const w = bench(); await w.planner.open();
  w.actual('mass-Ga', '0'); w.saveReview(); assert.match(w.el('review-status').textContent, /In.*非负/);
  w.actual('mass-In', '0'); w.saveReview(); assert.match(w.el('review-status').textContent, /总质量.*大于 0/);
  w.actual('mass-Ga', '4'); w.actual('tc', '-1'); w.saveReview(); assert.match(w.el('review-status').textContent, /实测 Tc.*非负/);
  w.actual('tc', '1e-999'); w.saveReview(); assert.match(w.el('review-count').textContent, /0 \/ 3/);
  // A native number input containing "1e" has a blank value AND badInput=true; unlike an untouched optional field.
  w.actual('tc', ''); w.el('review-tc').validity = {valid: false, badInput: true}; w.saveReview();
  assert.match(w.el('review-status').textContent, /实测 Tc/); assert.equal(w.el('review-result').hidden, true);
  w.el('review-tc').validity = {valid: true, badInput: false}; w.actual('experiment', 'original'); w.saveReview(); w.fire('export');
  const saved = w.exports[0].csv;
  w.actual('experiment', 'not-saved'); w.actual('mass-Ga', ''); w.saveReview();
  assert.match(w.el('review-status').textContent, /Ga.*非负/); w.specimen(1);
  assert.equal(w.el('review-specimen').value, '0'); assert.match(w.el('review-status').textContent, /先保存或撤销/);
  w.el('review').open = false; w.fire('export'); assert.equal(w.downloads.length, 1); assert.equal(w.el('review').open, true);
  w.pick(0, false); w.fire('export'); assert.equal(w.downloads.length, 2); assert.doesNotMatch(w.exports.at(-1).csv, /实际总质量|original|not-saved/);
  assert.equal(w.el('review-experiment').value, 'not-saved'); // The unselected draft wasn't silently saved or discarded either.
  w.fire('review-reset'); w.pick(0, true); w.fire('export'); assert.equal(w.exports.at(-1).csv, saved);
  assert.equal(w.el('review-mass-Ga').value, '4'); assert.equal(w.el('review-mass-In').value, '0'); assert.equal(w.el('review-result').hidden, false);
  const n = w.exports.length; w.el('review-tc').value = '2.3'; w.fire('export'); // No input event (e.g. autofill).
  assert.equal(w.exports.length, n); assert.equal(w.el('review-reset').hidden, false);
  w.fire('review-reset'); assert.equal(w.el('review-tc').value, '');
});

test('fixed-element review uses its own row total; prediction-only refresh preserves saved and unsaved measurements', async () => {
  const w = bench(true); await w.planner.open(); w.fixed('In', '3'); w.field('step', '5'); await w.fire('form', 'submit');
  w.specimen(-1); w.actual('mass-In', '2.5'); w.actual('mass-Ga', '11.5'); w.actual('experiment', 'fixed-1'); w.saveReview();
  assert.match(w.el('review-total').textContent, /目标 15 g，实际 14 g（差 -1 g）/);
  assert.match(w.el('review-comparison').innerHTML, /3 → 2\.5/); // Actual anchor need not equal the fixed nominal grams.
  w.actual('note', 'pending'); await w.fire('predict'); await w.planner.open();
  assert.equal(w.el('review-specimen').value, '-1'); assert.equal(w.el('review-note').value, 'pending');
  assert.equal(w.el('review-tc').value, ''); w.saveReview(); w.pick(0, false); w.pick(1, false); w.fire('export');
  assert.match(w.exports.at(-1).csv, /"S01","fixed-1"/); assert.match(w.exports.at(-1).csv, /pending/);
  const {model_key, ...nominal} = w.requests.at(-1); assert.equal(model_key, 'A'); assert.deepEqual(nominal, w.requests.at(-2));
  w.field('model', 'B', 'change'); w.server.plan = q => { const p = reply(q); p.molar_masses_g_mol.In = 200; return p; };
  await w.fire('predict'); assert.match(w.el('prediction-status').textContent, /与原单不一致.*保留无预测/);
  w.fire('export'); assert.equal(w.exports.at(-1).plan.model, null); assert.match(w.exports.at(-1).csv, /fixed-1/);
  const n = w.requests.length; await w.fire('form', 'submit'); assert.equal(w.requests.length, n); // Cancel replacing a reviewed sheet.
  assert.equal(w.el('editor-fields').disabled, true); w.fire('unlock'); // Cancel: saved measurements and the fixed input survive.
  assert.equal(w.el('fixed-mass').value, '3'); w.fire('export'); assert.match(w.exports.at(-1).csv, /fixed-1/);
  w.server.allowReplace = true; w.fire('unlock'); assertCleared(w); assert.match(w.el('status').textContent, /实称复核已清空/);
  assert.equal(w.el('review-experiment').value, ''); assert.equal(w.el('review-comparison').innerHTML, '');
  assert.equal(w.el('editor-fields').disabled, false); w.field('fixed-mass', '4');
  w.server.plan = reply; await w.fire('form', 'submit'); w.fire('export');
  assert.match(w.el('review-count').textContent, /0 \/ 3/); assert.doesNotMatch(w.exports.at(-1).csv, /实际总质量|fixed-1|pending/);
});

test('the native editor lock protects unfinished work; cancel keeps it and reverting the last review unlocks without replacing the sheet', async () => {
  const w = bench(true); await w.planner.open();
  const locked = expected => {
    assert.equal(w.el('editor-fields').disabled, expected); assert.equal(w.el('edit-guard').hidden, !expected);
  };
  locked(false); w.field('mass', '12'); assertCleared(w); await w.fire('form', 'submit');
  w.actual('experiment', 'unfinished'); locked(true); w.saveReview(); locked(true); // Missing grams are still a draft.
  w.fire('unlock'); assert.equal(w.server.confirmations, 1); locked(true);
  assert.equal(w.el('mass').value, '12'); assert.equal(w.el('review-experiment').value, 'unfinished');
  assert.equal(w.el('result').hidden, false); assert.equal(w.el('predict').disabled, false); assert.equal(w.el('export').disabled, false);
  // Background option changes cannot discard reviews or reassign this form to a new recipe.
  w.server.options = () => ({...options(), elements: ['In', 'Sn']}); await w.planner.open();
  assert.match(w.el('status').textContent, /已保留原称量单和实称复核/); assert.equal(w.el('review-experiment').value, 'unfinished');
  w.fire('review-reset'); locked(false); assert.equal(w.el('result').hidden, false);
  w.el('review-note').value = 'silent edit'; w.fire('editor-fields', 'focusin'); locked(true);
  w.actual('note', ''); locked(false);
  w.actual('mass-Ga', String(Number.MAX_VALUE)); w.actual('mass-In', '0'); w.saveReview(); locked(true);
  assert.match(w.el('review-total').textContent, /e\+308/); assert.doesNotMatch(w.el('review-total').textContent + w.el('review-comparison').innerHTML, /Infinity|NaN/);
  w.server.allowReplace = true; w.fire('review-delete'); locked(false);
  assert.equal(w.el('review-count').textContent, '已记录 0 / 3 份');
});

test('option retry tolerates an out-of-order refresh without overwriting in-progress inputs or starting a model', async () => {
  const w = bench(); let finish;
  w.server.options = () => new Promise(resolve => { finish = () => resolve(options()); });
  const old = w.planner.open();
  w.server.options = () => { throw Error('服务未连接'); }; await w.planner.open();
  assert.equal(w.el('retry-options').hidden, false); assert.match(w.el('options-status').textContent, /服务未连接/);
  w.field('mass', '4'); w.server.options = () => ({...options(), models: []});
  await w.fire('retry-options'); finish(); await old;
  assert.equal(w.el('no-model').hidden, false); assert.equal(w.el('predict').disabled, true);
  assert.equal(w.el('mass').value, '4'); assert.equal(w.requests.length, 0);
});
