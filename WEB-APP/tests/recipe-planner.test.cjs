const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const vm = require('node:vm');

const script = name => readFileSync(join(__dirname, '../app/static', name), 'utf8');
const options = () => ({ elements: ['Ga', 'In', 'Sn', 'Nb', 'Cu', 'Ti'], models: ['A', 'B'].map(key => ({key, name: `模型 ${key}`})) });
// Fixture response, not a second conversion implementation. at_pct can be supplied by a test.
function reply({basis, sample_mass_g, components, sweep, model_key}) {
  const model = options().models.find(m => m.key === model_key) || null;
  const rows = (sweep ? [-1, 0, 1] : [0]).map(offset => {
    const delta_pct = offset * (sweep?.step || 0);
    return {offset, delta_pct, predicted_tc_k: model ? 2 + 2 * offset : null,
      components: components.map(({element, percent}) => {
        const wt_pct = percent + (element === sweep?.vary ? delta_pct : element === sweep?.balance ? -delta_pct : 0);
        return {element, wt_pct, at_pct: wt_pct, mass_g: sample_mass_g * wt_pct / 100};
      })};
  });
  return {basis, sample_mass_g, elements: components.map(c => c.element), sweep, rows, skipped: 0, model};
}

function bench(withReference = false) {
  const nodes = new Map(), requests = [], exports = [], downloads = [], tabs = [], messages = [], references = [];
  const server = {options, plan: reply, allowReplace: false, confirmations: 0};
  function node(id) {
    if (!nodes.has(id)) nodes.set(id, {id, value: '', textContent: '', innerHTML: '', dataset: {}, events: {},
      classList: {contains: () => true}, focus() {}, querySelectorAll: () => [],
      addEventListener(type, fn) { this.events[type] = fn; }});
    return nodes.get(id);
  }
  const context = vm.createContext({
    Blob, document: {getElementById: node, addEventListener() {}},
    confirm() { server.confirmations++; return server.allowReplace; },
    RecipeSheet: {toCsv(plan, offsets, source) { exports.push({plan, offsets: Array.from(offsets), source}); return '\uFEFF称量'; }},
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
  const planner = vm.runInContext(script('recipe-planner.js') + '\nRecipePlanner', context);
  planner.init();
  const el = name => node(`recipe-${name}`);
  const fire = (id, type = 'click', target = el(id)) => el(id).events[type]({target, preventDefault() {}});
  const field = (id, value, type = 'input') => { el(id).value = value; return fire(id, type); };
  const percent = (i, value) => fire('components', 'input', {dataset: {recipePercent: i}, value});
  const pick = (i, checked) => fire('table', 'change', {dataset: {recipeOffset: String(i)}, checked});
  return {el, fire, field, percent, pick, planner, server, requests, exports, downloads, tabs, messages, references};
}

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
  assert.deepEqual(Buffer.from(await w.downloads[0].blob.arrayBuffer()), Buffer.from('\uFEFF称量'));
  w.fire('table', 'change', {id: 'recipe-select-all', checked: false});
  assert.equal(w.el('export').disabled, true);
  w.fire('export'); assert.equal(w.exports.length, 1);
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
  assert.match(w.el('summary').textContent, /未预测 Tc/);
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

test('imports stored atomic fractions, not the formula or measured Tc; refuses unsupported counts and protects edits', async () => {
  const w = bench(); w.field('mass', '13');
  const sample = {row: 42, formula: 'GaIn', tc_k: 987, composition: [{element: 'Ga', fraction: .123456789}, {element: 'In', fraction: .876543211}]};
  for (const count of [1, 7]) assert.equal(w.planner.fromSample({...sample, composition: Array(count).fill(sample.composition[0])}), false);
  assert.equal(w.server.confirmations, 0); assert.match(w.messages.at(-1), /2–6/);
  assert.equal(w.planner.fromSample(sample), false); assert.equal(w.server.confirmations, 1);
  assert.equal(w.el('mass').value, '13'); assert.deepEqual(w.tabs, []);
  w.server.allowReplace = true; assert.equal(w.planner.fromSample(sample), true); await w.planner.open();
  assert.deepEqual(w.tabs, ['recipes']);
  assert.deepEqual(w.requests[0], {basis: 'at', sample_mass_g: 10, components: sample.composition.map(c => ({element: c.element, percent: c.fraction * 100})), sweep: null});
  assert.match(w.el('source').textContent, /起点参考.*superconductors\.csv 第 42 行/);
  assert.doesNotMatch(w.el('source').textContent + w.el('table').innerHTML, /987 K/);
  w.fire('export'); assert.equal(w.exports.at(-1).source, 42);
  await w.fire('example-ga-in-sn'); w.fire('export');
  assert.deepEqual(w.requests.at(-1).components.map(c => c.percent), [67, 20.5, 12.5]);
  assert.match(w.el('source').textContent, /研究配比.*alloy_prediction\.csv 第 2 行/);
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
