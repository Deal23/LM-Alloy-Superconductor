const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const vm = require('node:vm');

const script = name => readFileSync(join(__dirname, '../app/static', name), 'utf8');
const template = readFileSync(join(__dirname, '../app/templates/recipe_planner.html'), 'utf8');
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

const ratios = amounts => Object.entries(amounts).map(([element, ratio]) => ({element, ratio}));
const gaInWt = [{element: 'Ga', percent: 75}, {element: 'In', percent: 25}];
const gaInSnWt = [{element: 'Ga', percent: 60}, {element: 'In', percent: 20}, {element: 'Sn', percent: 20}];
const gaStock = {basis: 'mass_ratio', components: ratios({Ga: 3, In: 1}), mass_g: 8, policy: 'minimum'};
const gaExample = {basis: 'wt', target_mass_ratio: ratios({Ga: 60, In: 20, Sn: 20}), fixed_stock: gaStock, sweep: null};

// Explicit physical feeds, independent of the requested target. Do not solve the recipe in the test double.
function stockReply(q, {components = q.components ?? gaInSnWt, fractions = {Ga: .75, In: .25},
  feeds = [[0, [0, 0, 2]]], spec = q.fixed_stock, skippedMass = 0} = {}) {
  const p = reply({...q, components, sample_mass_g: 1}, feeds.map(([offset]) => offset));
  p.fixed_stock = {...structuredClone(spec), wt_fractions: {...fractions}}; p.sample_mass_g = null;
  if (q.target_mass_ratio) p.target_mass_ratio = structuredClone(q.target_mass_ratio);
  p.skipped = 2 * (q.sweep?.each_side ?? 0) + 1 - feeds.length; p.skipped_mass = skippedMass;
  for (const [i, r] of p.rows.entries()) {
    const add = feeds[i][1]; r.sample_mass_g = spec.mass_g + add.reduce((a, b) => a + b, 0);
    for (const [j, c] of r.components.entries()) {
      c.stock_g = spec.mass_g * (fractions[c.element] ?? 0); c.add_g = add[j]; c.mass_g = c.stock_g + c.add_g;
      c.wt_pct = c.mass_g / r.sample_mass_g * 100;
    }
    const moles = r.components.map(c => c.mass_g / p.molar_masses_g_mol[c.element]), total = moles.reduce((a, b) => a + b, 0);
    r.components.forEach((c, j) => { c.at_pct = moles[j] / total * 100; });
  }
  return p;
}

// 0.01 mol Nb₃Sn, alone or with 0.01 mol Ga. Grouped formulas and equivalent mass ratios use the same feed masses.
const nb3snMass = 3.9742911, nb3snFractions = {Nb: 2.7871911 / nb3snMass, Sn: 1.1871 / nb3snMass};
const nbSnGa = [{element: 'Nb', percent: 60}, {element: 'Sn', percent: 20}, {element: 'Ga', percent: 20}];
function niobiumReply(q, {addGa = true, stockFormula = 'Nb3Sn', targetFormula = addGa ? 'Nb3SnGa' : 'Nb3Sn'} = {}) {
  const components = addGa ? nbSnGa : [{element: 'Nb', percent: 75}, {element: 'Sn', percent: 25}];
  const spec = q.fixed_stock.basis === 'formula' ? {...q.fixed_stock, formula: stockFormula} : q.fixed_stock;
  const p = stockReply(q, {components, spec, fractions: nb3snFractions, feeds: [[0, addGa ? [0, 0, .69723] : [0, 0]]]});
  p.rows[0].components.forEach((c, i) => { c.at_pct = components[i].percent; });
  if (q.target_formula) p.target_formula = targetFormula;
  return p;
}
function enterStock(w, definition, grams, target = '') {
  w.field('mass-mode', 'stock', 'change'); w.field('stock-definition', definition); w.field('stock-mass', String(grams));
  w.field('target-definition', target);
}

async function loadStockExample(w) {
  await w.planner.open(); w.field('mass-mode', 'stock', 'change');
  w.server.plan = stockReply; w.server.allowReplace = true; await w.fire('stock-example');
  w.server.allowReplace = false;
  assert.equal(w.el('export').disabled, false, w.el('status').textContent);
}

function bench(withReference = false, analyses = {}) {
  const nodes = new Map(), requests = [], exports = [], downloads = [], tabs = [], messages = [], references = [], transitions = [];
  const server = {options, plan: reply, allowReplace: false, confirmations: 0};
  // Register only real template/rendered IDs: inventing missing nodes would hide bindings to removed selectors.
  function register(markup) {
    const ids = [];
    for (const [tag, id] of markup.matchAll(/<[\w-]+\b[^<>]*?\sid="([^"]+)"[^>]*>/g)) {
      nodes.set(id, {id, _value: tag.match(/\svalue="([^"]*)"/)?.[1] ?? '', get value() { return this._value; }, set value(v) { this._value = String(v); },
        hidden: /\shidden\b/.test(tag), disabled: /\sdisabled\b/.test(tag), checked: /\schecked\b/.test(tag),
        textContent: '', _html: '', _children: [], get innerHTML() { return this._html; },
        set innerHTML(html) { this._children.forEach(k => nodes.delete(k)); this._children = register(html); this._html = html; },
        dataset: {}, events: {}, validity: {valid: true, badInput: false}, classList: {contains: () => true}, focus() {}, querySelectorAll: () => [],
        attrs: {}, setAttribute(key, value) { this.attrs[key] = String(value); },
        addEventListener(type, fn) { this.events[type] = fn; }});
      ids.push(id);
    }
    return ids;
  }
  register(template);
  const node = id => nodes.get(id) ?? null;
  const context = vm.createContext({
    Blob, TextEncoder, TextDecoder, document: {getElementById: node, addEventListener() {}},
    confirm() { server.confirmations++; return server.allowReplace; },
    ...(withReference ? {RecipeReference: {setPlan: plan => references.push(plan)}} : {}),
    ...analyses,
    TransitionView: {forSample: (scope, existing) => transitions.push({scope, existing})},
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
  context.RecipeSheet = {...realSheet, toCsv(plan, offsets, source, reviews, curves) {
    const csv = realSheet.toCsv(plan, offsets, source, reviews, curves);
    exports.push({plan, offsets: Array.from(offsets), source, csv}); return csv;
  }};
  for (const name of ['transition-math.js', 'recipe-batch.js', 'weigh-review.js', 'recipe-workflow.js']) vm.runInContext(script(name), context);
  const planner = vm.runInContext(script('recipe-planner.js') + '\nRecipePlanner', context);
  planner.init();
  const el = name => node(`recipe-${name}`);
  const fire = (id, type = 'click', target = el(id)) => el(id).events[type]({target, preventDefault() {}});
  const field = (id, value, type = 'input') => { el(id).value = value; return fire(id, type); };
  const toggle = (id, checked) => { el(id).checked = checked; return fire(id, 'change'); };
  const percent = (i, value) => fire('components', 'input', {dataset: {recipePercent: i}, value});
  const fixed = (element, grams) => {
    field('mass-mode', 'component', 'change'); field('fixed-element', element, 'change'); field('fixed-mass', grams);
  };
  const pick = (i, checked) => fire('table', 'change', {dataset: {recipeOffset: String(i)}, checked});
  const actual = (name, value) => { const input = el(`review-${name}`); input.value = value; fire('review-form', 'input', input); };
  const specimen = offset => field('review-specimen', String(offset), 'change');
  const saveReview = () => fire('review-form', 'submit');
  const action = (offset, action, index) => fire('table', 'click', {closest: () => ({dataset: {specimenOffset: String(offset), specimenAction: action, curveIndex: index}})});
  const loadBatch = async (blob, name = 'my-batch.lmsc.json') => {
    el('batch-file').files = [Object.assign(blob, {name})]; await fire('batch-file', 'change');
  };
  return {el, fire, field, toggle, percent, fixed, pick, actual, specimen, saveReview, action, loadBatch, planner, server, requests, exports, downloads, tabs, messages, references, transitions};
}

function assertCleared(w) {
  assert.equal(w.el('result').hidden, true);
  assert.equal(w.el('export').disabled, true); assert.equal(w.el('predict').disabled, true);
  assert.equal(w.el('table').innerHTML, ''); assert.equal(w.el('selection').textContent, '');
  assert.equal(w.references.at(-1), null);
  const n = w.exports.length; w.fire('export'); assert.equal(w.exports.length, n);
}

function assertQuick(w, kind) {
  assert.equal(w.el('mass-mode').value, 'stock'); assert.equal(w.el('manual-target').checked, false);
  assert.match(w.el('stock-kind').textContent, kind);
  for (const id of ['basis-field', 'target-fields', 'stock-policy-field']) assert.equal(w.el(id).hidden, true, id);
  for (const id of ['stock-fields', 'stock-kind', 'stock-example', 'manual-target-field', 'target-definition-field']) assert.equal(w.el(id).hidden, false, id);
  for (const id of ['stock-fields', 'stock-definition', 'target-definition', 'manual-target', 'stock-example']) assert.equal(w.el(id).disabled, false, id);
  assert.equal(w.el('basis').disabled, true); assert.equal(w.el('target-fields').disabled, true);
}

async function rejectReply(w, respond, label, damage) {
  w.server.plan = q => { const p = respond(q); damage(p, q); return p; };
  const before = w.requests.length; await w.fire('form', 'submit');
  assert.equal(w.requests.length, before + 1, label);
  assert.match(w.el('status').textContent, /不完整|不符|不一致/, label); assertCleared(w);
}

test('mass controls are labeled in grams; weighing and source details are disclosed on demand', () => {
  const html = template;
  for (const [field, label] of [['mass-mode', '质量条件'], ['mass', '每份总质量（g）'],
    ['fixed-element', '固定元素'], ['fixed-mass', '该元素每份质量（g）']]) {
    assert.ok(html.includes(`<label for="recipe-${field}">${label}</label>`));
    assert.ok(html.includes(`id="recipe-${field}"`));
  }
  const choices = id => {
    const select = html.match(new RegExp(`<select\\b[^>]*id="recipe-${id}"[^>]*>([\\s\\S]*?)</select>`))[1];
    return [...select.matchAll(/<option\b[^>]*value="([^"]+)"[^>]*>([^<]+)<\/option>/g)].map(m => [m[1], m[2].trim()]);
  };
  assert.deepEqual(choices('mass-mode').sort(), [['total', '每份总质量'], ['component', '固定单个元素质量'], ['stock', '固定母体质量']].sort());
  assert.doesNotMatch(html, /\b(?:id|for)="recipe-(?:stock-basis|stock-formula|stock-composition|target-formula)"/);
  assert.deepEqual(choices('basis').map(([basis]) => basis).sort(), ['at', 'wt']); // Manual target only.
  const stockFields = html.match(/<fieldset\b[^>]*id="recipe-stock-fields"[^>]*>([\s\S]*?)<\/fieldset>/)[1];
  const stockSelectors = stockFields.match(/<select\b[^>]*>/g) ?? [];
  assert.equal(stockSelectors.length, 1); assert.match(stockSelectors[0], /\bid="recipe-stock-policy"/);
  assert.match(html, /每份固定该元素的克数，总质量按配比换算/);
  const disclosure = html.match(/<details\b([^>]*)>\s*<summary>配比与批次说明<\/summary>([\s\S]*?)<\/details>/);
  assert.ok(disclosure); assert.doesNotMatch(disclosure[1], /\bopen\b/);
  const compact = html.replace(disclosure[0], '');
  assert.doesNotMatch(compact, /atlas-masthead|尚未生成称量单|可打开之前下载的|periodictable|不必合计 100/);
  for (const detail of ['recipe-source-detail', 'recipe-basis-hint', 'recipe-fixed-hint', 'recipe-stock-syntax',
    'recipe-stock-policy-hint', 'recipe-file-hint', 'periodictable', '舍入', '.lmsc.json', '不上传、不写入训练数据']) {
    assert.ok(disclosure[2].includes(detail), detail);
  }
  for (const id of ['basis-hint', 'fixed-hint', 'stock-syntax', 'stock-policy-hint', 'file-hint']) {
    assert.ok(compact.includes(`aria-describedby="recipe-${id}"`), `labelled help for ${id}`);
  }
  for (const id of ['generate', 'batch-open', 'batch-save', 'file-status', 'file-message']) assert.ok(compact.includes(`id="recipe-${id}"`), id);
  const fields = html.match(/<fieldset id="recipe-editor-fields"[\s\S]*?id="recipe-generate"[^<]*<\/button>\s*<\/fieldset>/)[0];
  for (const id of ['mass', 'fixed-mass', 'components', 'sweep', 'add', 'basis', 'generate', 'stock-example',
    'basis-field', 'target-fields', 'stock-policy-field', 'stock-kind', 'target-definition-field']) assert.ok(fields.includes(`id="recipe-${id}"`), id);
  for (const id of ['stock-mass', 'stock-policy', 'stock-definition', 'target-definition', 'manual-target']) {
    assert.ok(fields.includes(`for="recipe-${id}"`) && fields.includes(`id="recipe-${id}"`), id);
  }
  assert.match(fields, /<label\b[^>]*for="recipe-stock-mass"[^>]*>[^<]*g[^<]*<\/label>/);
  for (const id of ['stock-definition', 'target-definition']) {
    const inputs = fields.match(new RegExp(`<input\\b[^>]*\\bid="recipe-${id}"[^>]*>`, 'g')) ?? [];
    assert.equal(inputs.length, 1, id); assert.match(inputs[0], /type="text"/);
    if (id === 'target-definition') assert.doesNotMatch(inputs[0], /\srequired\b/);
  }
  const toggle = fields.match(/<input\b[^>]*id="recipe-manual-target"[^>]*>/)[0];
  assert.match(toggle, /type="checkbox"/); assert.doesNotMatch(toggle, /\schecked\b/);
  assert.match(fields.match(/<label\b[^>]*for="recipe-manual-target"[^>]*>([\s\S]*?)<\/label>/)[1], /手动|百分比|梯度/);
  for (const id of ['unlock', 'review-save', 'export', 'predict']) assert.ok(html.includes(`id="recipe-${id}"`) && !fields.includes(`id="recipe-${id}"`));
  const review = html.match(/<details id="recipe-review" class="context-help">([\s\S]*?)<\/details>/)[1];
  assert.match(review, /id="recipe-review-hint">[^<]*记入或撤销[^<]*保存本批到文件/);
  assert.doesNotMatch(review, /不写入训练数据|勾选样品导出 CSV/);
  for (const name of ['specimen', 'experiment', 'tc', 'note']) assert.ok(review.includes(`<label for="recipe-review-${name}">`));
  assert.match(review, /type="submit" id="recipe-review-save"/);
});

test('only the live load, file and draft states speak on first entry', async () => {
  const w = bench();
  for (const id of ['file-status', 'file-message', 'status', 'source']) assert.equal(w.el(id).textContent, '', id);
  assert.equal(w.el('example-ga-in').attrs['aria-pressed'], 'true');
  let ready;
  w.server.options = () => new Promise(resolve => { ready = resolve; });
  const pending = w.planner.open();
  assert.equal(w.el('options-status').textContent, '正在读取元素和本地模型'); assert.equal(w.el('result').hidden, true);
  ready(options()); await pending;
  assert.equal(w.el('options-status').textContent, ''); assert.equal(w.el('status').textContent, '');
  assert.match(w.el('file-status').textContent, /尚未保存到文件/); assert.equal(w.el('result').hidden, false);
  w.action(0, 'weigh'); w.actual('experiment', 'run-02'); assert.match(w.el('file-status').textContent, /草稿未记入本批/);
  w.fire('review-reset'); assert.doesNotMatch(w.el('file-status').textContent, /草稿/);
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
  assert.equal(w.el('example-ga-in-sn').attrs['aria-pressed'], 'true');
  assert.equal(w.el('source').textContent, ''); // The chosen starting chip already names it.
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
  assert.equal(w.el('review-specimen').value, '0'); assert.match(w.el('review-status').textContent, /先记入本批或撤销/);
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
  w.server.allowReplace = true; w.fire('unlock'); assertCleared(w); assert.match(w.el('status').textContent, /实称与曲线记录已清空/);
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
  assert.equal(w.el('review-count').textContent, '本批已记入 0 / 3 份');
});

test('one stock mode preserves inactive drafts; only a confirmed example replaces them with quick 3:1 stock and Sn makeup', async () => {
  const w = bench(true); w.server.options = () => ({...options(), models: []}); await w.planner.open();
  const n = w.requests.length; w.field('mass', '47'); w.fixed('In', '3'); w.percent(0, '70'); w.percent(1, '30');
  w.field('mass-mode', 'stock', 'change'); assertCleared(w);
  assert.equal(w.el('mass').disabled, true); assert.equal(w.el('fixed-mass').disabled, true);
  for (const id of ['stock-definition', 'target-definition', 'stock-mass']) assert.equal(w.el(id).value, '', id);
  w.field('stock-definition', 'GaIn'); w.field('stock-mass', '7'); w.field('target-definition', 'GaInSn');
  assertQuick(w, /化学式|原子比/); await w.fire('stock-example');
  assert.equal(w.server.confirmations, 1); assert.equal(w.requests.length, n); assert.equal(w.el('stock-definition').value, 'GaIn');
  w.field('mass-mode', 'component', 'change');
  assert.equal(w.el('stock-fields').hidden, true); assert.equal(w.el('fixed-element').value, 'In'); assert.equal(w.el('fixed-mass').value, '3');
  await w.fire('form', 'submit'); assert.deepEqual(w.requests.at(-1).components.map(c => c.percent), [70, 30]);
  w.field('mass-mode', 'stock', 'change'); assert.equal(w.el('stock-definition').value, 'GaIn'); assert.equal(w.el('target-definition').value, 'GaInSn');
  assert.equal(w.el('mass').value, '47'); assert.equal(w.el('stock-mass').value, '7');
  w.toggle('manual-target', true); w.field('stock-policy', 'outside', 'change'); w.toggle('sweep', true);
  w.server.allowReplace = true; w.server.plan = stockReply; await w.fire('stock-example');
  assert.deepEqual(w.requests.at(-1), gaExample); assertQuick(w, /质量比/);
  assert.equal(w.el('stock-definition').value.replace(/\s/g, ''), 'Ga:In=3:1');
  assert.equal(w.el('target-definition').value.replace(/\s/g, ''), 'Ga:In:Sn=60:20:20');
  assert.equal(w.el('stock-mass').value, '8'); assert.equal(w.el('sweep').checked, false);
  assert.equal(w.el('predict').disabled, true); assert.equal(w.el('export').disabled, false);
  assert.match(w.el('summary').textContent, /Ga.*In.*质量比.*最少补料/); assert.doesNotMatch(w.el('summary').textContent, /undefined|NaN/);
  assert.match(w.el('table').innerHTML, /称(?:原料|母体)：8 g（一次）.*总质量：10 g/s);
  assert.match(w.el('table').innerHTML, /最终元素量（g）.*另称纯元素（g）/s);
  assert.match(w.el('totals').textContent, /共 8 g（1 份 × 8 g） · 另称纯元素：Sn 2 g$/);
  assert.doesNotMatch(w.el('totals').textContent, /Ga 6 g|In 2 g/);
  w.fire('export'); const {source, plan} = w.exports.at(-1); assert.equal(source, null);
  assert.deepEqual(plan.rows[0].components.map(c => [c.element, c.stock_g, c.add_g, c.mass_g]), [['Ga', 6, 0, 6], ['In', 2, 0, 2], ['Sn', 0, 2, 2]]);
  w.actual('experiment', 'unfinished'); w.server.allowReplace = false; await w.fire('stock-example');
  assert.equal(w.el('editor-fields').disabled, true); assert.equal(w.el('review-experiment').value, 'unfinished');
});

test('both definitions accept Chinese-delimited mass ratios without requiring percentages; invalid ratios never POST', async () => {
  const w = bench(true); await loadStockExample(w);
  async function invalid(field, value) {
    const n = w.requests.length; w.field(field, value); await w.fire('form', 'submit');
    assert.equal(w.requests.length, n, `${field}: ${value}`); assert.equal(w.el('status').dataset.error, 'true'); assertCleared(w);
  }
  for (const value of ['', '0', '-1', '0.0000009', '1000001']) await invalid('stock-mass', value);
  w.field('stock-mass', '8'); await invalid('stock-definition', '  ');
  for (const id of ['stock-definition', 'target-definition']) {
    for (const text of ['Ga:3, In:1junk', 'Ga:3，In:1,', 'Ga=3, In=1', 'Ga:0x3, In:1', 'ga:3, In:1',
      'Ga:3, Ga:1', 'Ga:Ga=3:1', 'Xx:3, In:1', 'Ga:3', 'Ga:3,In:0', 'Ga:3,,In:1', 'Ga:3,In:1e999',
      'Ga:In=3', 'Ga:In=3:1:2', 'Ga:In=:1', 'Ga:In=3:-1', 'Ga:In=3:NaN', 'Ga:In=3:1e-999',
      'Ga:In=7e-324:3e-324', 'Ga:In=9007199254740993:9007199254740992']) await invalid(id, text);
    w.field(id, id === 'stock-definition' ? 'Ga:In=3:1' : 'Ga:In:Sn=3:1:1');
  }
  for (const [raw, target, stockRatios, targetRatios] of [
    [' Ga ： In ＝ 3 ： 1 ', 'Ga：3， In：1、 Sn:1', {Ga: 3, In: 1}, {Ga: 3, In: 1, Sn: 1}],
    [' Ga ： 03.00e2 ； In:100.0 ', 'Ga：In：Sn＝6：2：2', {Ga: 300, In: 100}, {Ga: 6, In: 2, Sn: 2}],
    // The sum of the entered stock parts overflows a Number, but their proportions and all gram amounts are ordinary.
    ['Ga:In=1.5e308:5e307', 'Ga:In:Sn=3e-323:1e-323:1e-323', {Ga: 1.5e308, In: 5e307}, {Ga: 3e-323, In: 1e-323, Sn: 1e-323}],
  ]) {
    w.field('stock-definition', raw); w.field('target-definition', target); await w.fire('form', 'submit');
    assert.deepEqual(w.requests.at(-1), {basis: 'wt', target_mass_ratio: ratios(targetRatios), sweep: null,
      fixed_stock: {...gaStock, components: ratios(stockRatios)}});
    assert.equal(w.el('export').disabled, false, w.el('status').textContent); assert.match(w.el('totals').textContent, /Sn 2 g/);
  }
  w.toggle('manual-target', true); // Cu is supported by options, but is not in the accepted Ga/In/Sn manual target.
  await invalid('stock-definition', 'Cu:In=3:1');
});

test('manual atomic target and outside-only policy are independent of whether stock is a formula or a mass ratio', async () => {
  const w = bench(true);
  w.planner.fromSample({row: 2, formula: 'test', composition: [{element: 'Nb', fraction: .6}, {element: 'Sn', fraction: .2}, {element: 'Ga', fraction: .2}]});
  await w.planner.open(); enterStock(w, '', nb3snMass, 'unfinished:'); w.toggle('manual-target', true); w.field('stock-policy', 'outside', 'change');
  const before = w.requests.length; await w.fire('form', 'submit'); assert.equal(w.requests.length, before); assertCleared(w);
  w.field('stock-definition', '  Nb₃Sn '); w.server.plan = niobiumReply; await w.fire('form', 'submit');
  const target = {basis: 'at', components: nbSnGa, sweep: null}, dose = {policy: 'outside', mass_g: nb3snMass};
  assert.deepEqual(w.requests.at(-1), {...target, fixed_stock: {basis: 'formula', formula: 'Nb₃Sn', ...dose}});
  assert.match(w.el('totals').textContent, /Nb3Sn.*另称纯元素：Ga 0\.69723 g/);
  const plain = w.references.at(-1);
  await rejectReply(w, niobiumReply, 'different stock formula', p => { p.fixed_stock.formula = 'Nb2Sn'; });
  w.field('stock-definition', 'Nb:Sn=2.7871911:1.1871'); w.server.plan = niobiumReply; await w.fire('form', 'submit');
  assert.deepEqual(w.requests.at(-1), {...target, fixed_stock: {basis: 'mass_ratio', components: ratios({Nb: 2.7871911, Sn: 1.1871}), ...dose}});
  assert.deepEqual(w.references.at(-1).rows, plain.rows); assert.equal(w.el('target-definition-field').hidden, true);
});

test('neither quick target leaks hidden manual percentages, gradients, fixed element, model or imported origin', async () => {
  const w = bench(true);
  w.planner.fromSample({row: 42, formula: 'CuTi', composition: [{element: 'Cu', fraction: .5}, {element: 'Ti', fraction: .5}]});
  await w.planner.open(); const before = w.requests.length; assert.match(w.el('source').textContent, /第 42 行/);
  w.fixed('Ti', '3'); w.percent(0, ''); w.toggle('sweep', true); w.field('step', '');
  enterStock(w, '  Nb₃Sn  ', nb3snMass, ' Nb₃SnGa ');
  w.toggle('manual-target', true); w.field('stock-policy', 'outside', 'change'); w.toggle('manual-target', false); assertCleared(w);
  assertQuick(w, /化学式|原子比/);
  assert.ok(w.el('origins').hidden || w.el('source').hidden || !w.el('source').textContent.includes('第 42 行'));
  assert.ok(w.el('source-detail').hidden || !w.el('source-detail').textContent.includes('superconductors.csv'));
  w.server.plan = niobiumReply; await w.planner.open(); assert.equal(w.requests.length, before);
  await w.fire('form', 'submit');
  assert.deepEqual(w.requests.slice(before), [{basis: 'at', target_formula: 'Nb₃SnGa', sweep: null,
    fixed_stock: {basis: 'formula', formula: 'Nb₃Sn', mass_g: nb3snMass, policy: 'minimum'}}]);
  assert.match(w.el('totals').textContent, /Ga 0\.69723 g/);
  w.fire('export'); const {plan, offsets} = w.exports.at(-1); assert.deepEqual(offsets, [0]);
  assert.equal(plan.target_formula, 'Nb3SnGa'); assert.deepEqual(plan.rows[0].components.map(c => c.at_pct), [60, 20, 20]);
  w.field('stock-definition', 'Ga:3, In:1'); w.field('stock-mass', '8'); w.field('target-definition', 'Ga:In:Sn=60:20:20');
  assertQuick(w, /质量比/); assertCleared(w); assert.equal(w.requests.length, before + 1);
  w.server.plan = stockReply; await w.fire('form', 'submit'); assert.deepEqual(w.requests.at(-1), gaExample); w.fire('export');
  assert.equal(w.exports.length, 2);
  for (const {source, csv} of w.exports) { assert.equal(source, null); assert.doesNotMatch(csv, /superconductors\.csv|alloy_prediction\.csv/); }
});

test('mixed definitions choose the target basis independently of the stock; normalized grouped formulas retain their identity', async () => {
  const w = bench(true); await w.planner.open(); const before = w.requests.length;
  const stockRatio = {Nb: 2.7871911, Sn: 1.1871}, targetRatio = {...stockRatio, Ga: .69723}, dose = {mass_g: nb3snMass, policy: 'minimum'};
  enterStock(w, ' （Nb₃Sn）₂ ', nb3snMass, 'Nb：2.7871911、Sn：1.1871，Ga：.69723');
  w.server.plan = q => niobiumReply(q, {stockFormula: '(Nb3Sn)2'}); await w.fire('form', 'submit');
  assert.deepEqual(w.requests.at(-1), {basis: 'wt', target_mass_ratio: ratios(targetRatio), sweep: null,
    fixed_stock: {basis: 'formula', formula: '（Nb₃Sn）₂', ...dose}});
  assert.equal(w.el('export').disabled, false, w.el('status').textContent); const first = w.references.at(-1);
  w.field('stock-definition', 'Nb:Sn=2.7871911:1.1871'); w.field('target-definition', '  （Nb₃Sn）₂Ga₂ ');
  w.server.plan = q => niobiumReply(q, {targetFormula: '(Nb3Sn)2Ga2'}); await w.fire('form', 'submit');
  assert.deepEqual(w.requests.at(-1), {basis: 'at', target_formula: '（Nb₃Sn）₂Ga₂', sweep: null,
    fixed_stock: {basis: 'mass_ratio', components: ratios(stockRatio), ...dose}});
  assert.equal(w.requests.length, before + 2); const second = w.references.at(-1);
  assert.equal('target_formula' in first, false); assert.equal('target_mass_ratio' in second, false); assert.deepEqual(second.rows, first.rows);
  assert.doesNotMatch(w.el('summary').textContent, /undefined|NaN/); assert.match(w.el('totals').textContent, /Ga 0\.69723 g/);
});

for (const [name, raw, fixed_stock, target, respond] of [
  ['formula', '  Nb₃Sn ', {basis: 'formula', formula: 'Nb₃Sn', mass_g: nb3snMass, policy: 'minimum'},
    {basis: 'at', target_formula: 'Nb₃Sn'}, q => niobiumReply(q, {addGa: false})],
  ['ratio', 'Ga：3， In:1', gaStock, {basis: 'wt', target_mass_ratio: ratios({Ga: 3, In: 1})},
    q => stockReply(q, {components: gaInWt, feeds: [[0, [0, 0]]]})],
]) test(`blank ${name} target mirrors the stock exactly: no additions; a measured sheet stays locked and exportable`, async () => {
  const w = bench(true); await w.planner.open(); const before = w.requests.length;
  enterStock(w, raw, fixed_stock.mass_g, '   '); w.server.plan = respond; await w.fire('form', 'submit');
  assert.deepEqual(w.requests.slice(before), [{...target, fixed_stock, sweep: null}]); assert.match(w.el('totals').textContent, /无需另称纯元素/);
  // Within mass-sum tolerance, but not a legitimate addition to a stock-only specimen.
  await rejectReply(w, respond, 'invented trace addition', p => { p.rows[0].components[0].add_g = 1e-16; });
  w.server.plan = respond; await w.fire('form', 'submit'); const plain = w.references.at(-1), n = w.requests.length;
  assert.equal(plain.rows[0].sample_mass_g, fixed_stock.mass_g); assert.ok(plain.rows[0].components.every(c => c.add_g === 0));
  w.actual('stock-mass', String(fixed_stock.mass_g - .01)); for (const e of plain.elements) w.actual(`mass-${e}`, '0');
  w.actual('experiment', `${name}-only`); w.saveReview(); assert.equal(w.el('editor-fields').disabled, true);
  w.toggle('manual-target', true); assert.equal(w.el('manual-target').checked, false); // Cancel a late checkbox change as well.
  await w.fire('form', 'submit'); w.fire('unlock');
  assert.equal(w.requests.length, n); assert.equal(w.el('editor-fields').disabled, true); assert.equal(w.references.at(-1), plain);
  w.fire('export'); assert.match(w.exports.at(-1).csv, new RegExp(`"${name}-only"`));
});

test('an explicitly rescaled target in a different element order still describes the unchanged stock', async () => {
  const w = bench(true); await w.planner.open(); enterStock(w, 'Ga:In=3:1', 8, 'In:Ga=2:6');
  const respond = q => stockReply(q, {components: [gaInWt[1], gaInWt[0]], feeds: [[0, [0, 0]]]});
  w.server.plan = respond; await w.fire('form', 'submit');
  assert.deepEqual(w.requests.at(-1), {basis: 'wt', fixed_stock: gaStock, target_mass_ratio: ratios({In: 2, Ga: 6}), sweep: null});
  assert.match(w.el('totals').textContent, /无需另称纯元素/);
  await rejectReply(w, respond, 'proportional definitions cannot require extra In', p => { p.rows[0].components[0].add_g = 1e-16; });
});

test('a real ratio difference smaller than one ulp of the total still permits the declared trace addition', async () => {
  const w = bench(true); await w.planner.open();
  enterStock(w, 'Ga:In=1.5e308:5e307', 8, 'In:Ga=2.0000000000000004:6');
  w.server.plan = q => stockReply(q, {components: [gaInWt[1], gaInWt[0]], feeds: [[0, [4e-16, 0]]]});
  await w.fire('form', 'submit');
  assert.equal(w.el('export').disabled, false, w.el('status').textContent);
  assert.match(w.el('totals').textContent, /In 4e-16 g/);
});

test('mismatched, ambiguous, missing and late formula replies cannot produce a sheet or overwrite a percent draft', async () => {
  const w = bench(true); await w.planner.open(); w.percent(0, '63'); w.percent(1, '37'); w.field('step', '4');
  enterStock(w, ' Nb₃Sn ', nb3snMass, 'Nb₃SnGa');
  for (const [label, damage] of Object.entries({
    'wrong target': p => { p.target_formula = 'Nb3Sn'; }, 'missing target': p => { delete p.target_formula; },
    'unexpected mass-ratio target': p => { p.target_mass_ratio = ratios({Nb: 3, Sn: 1, Ga: 1}); },
    'ambiguous stock': p => { p.fixed_stock.components = ratios({Nb: 3, Sn: 1}); },
    'wrong raw formula': p => { p.fixed_stock.formula = 'Nb2Sn'; },
  })) await rejectReply(w, niobiumReply, label, damage);
  let finish; w.server.plan = q => new Promise(resolve => { finish = () => resolve(niobiumReply(q)); });
  const pending = w.fire('form', 'submit'); w.field('target-definition', 'Nb₃Sn'); finish(); await pending; assertCleared(w);
  const before = w.requests.length; w.toggle('manual-target', true); assert.equal(w.requests.length, before);
  assert.equal(w.el('sweep').checked, true); assert.equal(w.el('step').value, '4');
  w.server.plan = reply; await w.field('basis', 'at', 'change'); // No accepted quick row: keep the old values and units.
  assert.deepEqual(w.requests.at(-1), {basis: 'wt', sample_mass_g: 1, components: [{element: 'Ga', percent: 63}, {element: 'In', percent: 37}], sweep: null});
});

for (const [basis, raw, mass, target, respond, expected] of [
  ['at', 'Nb:Sn=2.7871911:1.1871', nb3snMass, 'Nb₃SnGa', niobiumReply, nbSnGa],
  ['wt', 'Ga:3，In:1', 8, 'Ga:In:Sn=3:1:1', stockReply, gaInSnWt],
]) test(`manual toggle seeds accepted ${basis}% (not typed ratios) once, then preserves deliberately edited targets and gradients`, async () => {
  const w = bench(true); await w.planner.open(); assert.equal(w.el('sweep').checked, true);
  enterStock(w, raw, mass, target); w.server.plan = respond; await w.fire('form', 'submit'); assert.equal(w.el('export').disabled, false);
  const quick = w.requests.at(-1), before = w.requests.length; w.toggle('manual-target', true); assertCleared(w); assert.equal(w.requests.length, before);
  for (const id of ['target-fields', 'basis-field', 'stock-policy-field']) assert.equal(w.el(id).hidden, false, id);
  assert.equal(w.el('target-definition-field').hidden, true); assert.equal(w.el('target-definition').disabled, true);
  assert.equal(w.el('basis').value, basis); assert.equal(w.el('sweep').checked, false);
  const other = basis === 'at' ? 'wt' : 'at'; w.server.plan = reply; await w.field('basis', other, 'change');
  assert.deepEqual(w.requests.at(-1), {basis, components: expected, sample_mass_g: 1, sweep: null});
  w.percent(0, '50'); w.percent(1, '30'); w.percent(2, '20'); w.toggle('sweep', true); w.field('step', '5'); w.field('stock-policy', 'outside', 'change');
  w.toggle('manual-target', false); w.server.plan = respond; await w.fire('form', 'submit'); assert.deepEqual(w.requests.at(-1), quick);
  assert.equal(w.el('export').disabled, false); w.toggle('manual-target', true);
  assert.equal(w.el('basis').value, other); assert.equal(w.el('stock-policy').value, 'outside');
  assert.equal(w.el('sweep').checked, true); assert.equal(w.el('step').value, '5');
  w.server.plan = reply; await w.field('basis', basis, 'change');
  assert.deepEqual(w.requests.at(-1), {basis: other, sample_mass_g: 1, sweep: null,
    components: expected.map(({element}, i) => ({element, percent: [50, 30, 20][i]}))});
});

test('manual stock sweeps count the fixed material per specimen, distinguish infeasible skips and preserve original sample codes', async () => {
  const w = bench(true); await loadStockExample(w); w.toggle('manual-target', true); w.toggle('sweep', true);
  w.field('vary', 'In', 'change'); w.field('balance', 'Ga', 'change');
  w.field('step', '20'); w.field('each-side', '2'); // -2 is out of range; -1 has no In.
  w.server.plan = q => stockReply(q, {skippedMass: 1, feeds: [[0, [0, 0, 2]], [1, [0, 4, 3]], [2, [0, 16, 6]]]});
  await w.fire('form', 'submit'); const plain = w.requests.at(-1); w.pick(0, false);
  assert.deepEqual(plain, {basis: 'wt', components: gaInSnWt, fixed_stock: gaStock, sweep: {vary: 'In', balance: 'Ga', step: 20, each_side: 2}});
  assert.match(w.el('skipped').textContent, /跳过 2 份.*1 份超出比例范围.*1 份无法按固定(?:原料|母体)/);
  assert.equal(w.el('selection').textContent, '已选 2 / 3 份 · 共 45 g');
  assert.match(w.el('totals').textContent, /共 16 g（2 份 × 8 g） · 另称纯元素：In 20 g · Sn 9 g$/);
  assert.equal(w.el('table').innerHTML.match(/称(?:原料|母体)：8 g（一次）/g).length, 3);
  await w.fire('predict'); assert.deepEqual(w.requests.at(-1), {...plain, model_key: 'A'});
  assert.match(w.el('table').innerHTML, /S03<small>In \+40 点.*ΔTc：\+4 K/s); w.fire('export');
  assert.deepEqual(w.exports.at(-1).offsets, [1, 2]); assert.match(w.exports.at(-1).csv, /"S03"/); assert.doesNotMatch(w.exports.at(-1).csv, /"S01"/);
  w.actual('stock-mass', '7.9'); const prediction = w.references.at(-1); w.toggle('manual-target', false);
  assert.equal(w.el('editor-fields').disabled, true); assert.equal(w.el('manual-target').checked, true);
  assert.equal(w.el('review-stock-mass').value, '7.9'); assert.equal(w.references.at(-1), prediction); w.fire('review-reset');
  w.field('stock-policy', 'outside', 'change'); assertCleared(w);
  w.server.plan = q => stockReply(q, {skippedMass: 3}); await w.fire('form', 'submit');
  assert.deepEqual(w.requests.at(-1), {...plain, fixed_stock: {...gaStock, policy: 'outside'}});
  assert.match(w.el('skipped').textContent, /跳过 4 份.*1 份超出比例范围.*3 份无法按固定(?:原料|母体)/);
  w.server.plan = () => { throw Error('基准配方与固定原料内的元素比例不匹配'); };
  w.percent(0, '50'); w.percent(1, '30'); await w.fire('form', 'submit');
  assert.match(w.el('status').textContent, /基准配方.*不匹配/); assertCleared(w);
});

test('quick ratio replies must echo the exclusive target, its actual normalized weights, the stock and physical mass balance', async () => {
  const w = bench(true); await loadStockExample(w);
  for (const [label, damage] of Object.entries({
    'missing stock echo': p => { delete p.fixed_stock; }, 'missing target echo': p => { delete p.target_mass_ratio; },
    'unexpected formula target': p => { p.target_formula = 'Ga3InSn'; }, 'wrong target basis': p => { p.basis = 'at'; },
    'wrong target ratio': p => { p.target_mass_ratio[1].ratio = 21; }, 'duplicate target': p => { p.target_mass_ratio[0].element = 'Sn'; },
    'missing target element': p => { p.target_mass_ratio.pop(); }, 'invalid target ratio': p => { p.target_mass_ratio[0].ratio = Infinity; },
    // Fully balanced and minimum, but for the wrong Sn target. Checking echoes alone would accept it.
    'off-target row': (p, q) => Object.assign(p, stockReply(q, {feeds: [[0, [0, 0, 1]]]})),
    'wrong policy': p => { p.fixed_stock.policy = 'outside'; },
    'ambiguous stock': p => { p.fixed_stock.formula = 'GaIn'; }, 'wrong stock basis': p => { p.fixed_stock.basis = 'at'; },
    'wrong mass': p => { p.fixed_stock.mass_g = 4; }, 'unexpected total': p => { p.sample_mass_g = 10; },
    'wrong stock ratio': p => { p.fixed_stock.components[0].ratio = 4; }, 'extra stock element': p => { p.fixed_stock.wt_fractions.Xx = .1; },
    'wrong makeup': p => { p.fixed_stock.wt_fractions = {Ga: .5, In: .5}; },
    'nonfinite addition': p => { p.rows[0].components[1].add_g = Infinity; }, 'missing addition': p => { delete p.rows[0].components[1].add_g; },
    'negative addition': p => { p.rows[0].components[1].add_g = -1; }, 'wrong stock allocation': p => { p.rows[0].components[0].stock_g--; },
    'nonconserving addition': p => { p.rows[0].components[2].add_g++; }, 'missing atomic weight': p => { delete p.molar_masses_g_mol.Ga; },
    'invalid converted percentages': p => { p.rows[0].components.forEach(c => { c.at_pct = c.wt_pct; }); },
    'nonminimum yet balanced': p => { const r = p.rows[0]; r.sample_mass_g *= 2; r.components.forEach(c => { c.mass_g *= 2; c.add_g = c.mass_g - c.stock_g; }); },
  })) await rejectReply(w, stockReply, label, damage);
});

test('manual replies reject quick-only metadata, additions forbidden by policy, wrong skip attribution and omitted feasible rows', async () => {
  const w = bench(true); await loadStockExample(w); w.toggle('manual-target', true); w.field('stock-policy', 'outside', 'change');
  await w.fire('form', 'submit'); assert.equal(w.el('export').disabled, false);
  const reject = (label, damage) => rejectReply(w, stockReply, label, damage);
  await reject('unexpected mass-ratio target', p => { p.target_mass_ratio = ratios({Ga: 3, In: 1, Sn: 1}); });
  await reject('unexpected formula target', p => { p.target_formula = 'Ga3InSn'; });
  await reject('pure addition inside an outside-only stock', p => { p.rows[0].components[0].add_g = 1e-16; });
  w.toggle('sweep', true); w.field('vary', 'In', 'change'); w.field('balance', 'Ga', 'change'); w.field('step', '2'); w.field('each-side', '1');
  // Both +/-2 are in range but violate outside-only proportions.
  await reject('incorrect skip attribution', p => { p.skipped_mass = 1; });
  w.field('stock-policy', 'minimum', 'change'); await reject('skipping feasible offsets', p => { p.skipped_mass = 2; });
});

test('stock keeps a representable decimal trace addition even when the input percentage has only a few binary64 quanta', async () => {
  const w = bench(true); await loadStockExample(w); w.toggle('manual-target', true); w.field('stock-mass', '1000');
  w.percent(0, '75'); w.percent(1, '25'); w.percent(2, '3e-322');
  const trace = q => {
    const p = stockReply(q, {feeds: [[0, [0, 0, 3e-321]]]});
    // Service target percentages are derived from the input; Decimal(3e-322) * 1000 / 100 is 3e-321 g.
    Object.assign(p.rows[0].components[2], {wt_pct: 3e-322, at_pct: 2e-322}); return p;
  };
  w.server.plan = trace; await w.fire('form', 'submit'); assert.match(w.el('totals').textContent, /Sn 3e-321 g/);
  w.server.plan = q => { const p = trace(q); Object.assign(p.rows[0].components[2], {mass_g: 0, add_g: 0}); return p; };
  await w.fire('form', 'submit'); assertCleared(w);
});

test('prediction cannot replace frozen ratios, stock fractions or pure additions even by a sub-tolerance difference', async () => {
  const w = bench(true); await loadStockExample(w); const plain = w.references.at(-1);
  await w.fire('predict'); w.fire('export'); const predicted = w.exports.at(-1).plan;
  assert.equal(predicted.model.key, 'A'); assert.deepEqual(predicted.rows[0].components, plain.rows[0].components);
  for (const damage of [p => { p.rows[0].components[2].add_g += 3e-15; }, p => { p.rows[0].components[0].stock_g -= 3e-15; },
    p => { p.fixed_stock.components[0].ratio += 1e-15; }, p => { p.target_mass_ratio[0].ratio += 1e-13; },
    p => { p.fixed_stock.wt_fractions.Ga += 1e-15; p.fixed_stock.wt_fractions.In -= 1e-15; }]) {
    w.server.plan = q => { const p = stockReply(q); damage(p); return p; };
    await w.fire('predict'); assert.deepEqual(w.requests.at(-1), {...gaExample, model_key: 'A'});
    assert.match(w.el('prediction-status').textContent, /保留无预测/);
    assert.equal(w.references.at(-1), plain); w.fire('export'); assert.equal(w.exports.at(-1).plan, plain);
  }
});

test('stock edits cancel stale quick predictions and manual conversions; a target unit conversion never validates or submits the stock', async () => {
  const w = bench(true); await loadStockExample(w); let finish;
  w.server.plan = q => new Promise(resolve => { finish = () => resolve(stockReply(q)); });
  const prediction = w.fire('predict'); w.field('target-definition', 'Ga:3, In:1, Sn:1'); assertCleared(w);
  w.server.plan = stockReply; await w.fire('form', 'submit'); const newer = w.references.at(-1);
  finish(); await prediction; assert.equal(w.references.at(-1), newer); assert.equal(newer.model, null);
  assert.equal(w.el('prediction-status').textContent, ''); w.toggle('manual-target', true);
  w.field('stock-policy', 'outside', 'change'); w.field('stock-mass', ''); w.field('stock-definition', 'Ga:In=');
  w.server.plan = q => new Promise(resolve => { finish = () => resolve(reply(q)); });
  const conversion = w.field('basis', 'at', 'change'); w.field('stock-definition', 'Nb:Sn='); finish(); await conversion;
  assertCleared(w); assert.equal(w.el('basis').value, 'wt');
  const row = newer.rows[0];
  w.server.plan = q => { const p = reply(q); p.rows[0].components.forEach((c, i) => { c.at_pct = row.components[i].at_pct; }); return p; };
  await w.field('basis', 'at', 'change'); assert.deepEqual(w.requests.at(-1), {basis: 'wt', components: gaInSnWt, sample_mass_g: 1, sweep: null});
  assert.equal(w.el('basis').value, 'at'); assert.equal(w.el('stock-mass').value, ''); assert.equal(w.el('stock-policy').value, 'outside');
  assert.equal(w.el('stock-definition').value, 'Nb:Sn='); assert.equal(w.el('target-definition').value, 'Ga:3, In:1, Sn:1');
  w.field('stock-definition', 'Ga:In=3:1'); w.field('stock-mass', '8'); w.server.plan = stockReply; await w.fire('form', 'submit');
  assert.deepEqual(w.requests.at(-1), {basis: 'at', components: row.components.map(c => ({element: c.element, percent: c.at_pct})),
    fixed_stock: {...gaStock, policy: 'outside'}, sweep: null});
  assert.deepEqual(w.references.at(-1).rows[0].components, row.components);
});

test('refresh dropping only hidden draft elements keeps the quick sheet, and reopening manual keeps its own policy', async () => {
  const w = bench(true); await w.planner.open(); // The untouched manual target is Ga/In.
  enterStock(w, 'Nb₃Sn', nb3snMass); w.toggle('manual-target', true); w.field('stock-policy', 'outside', 'change'); w.toggle('manual-target', false);
  w.server.plan = q => niobiumReply(q, {addGa: false}); await w.fire('form', 'submit');
  const quick = w.references.at(-1), n = w.requests.length;
  assert.deepEqual(quick.elements, ['Nb', 'Sn']); assert.equal(w.requests.at(-1).fixed_stock.policy, 'minimum');
  w.server.options = () => ({...options(), elements: ['Nb', 'Sn']}); await w.planner.open();
  assert.equal(w.requests.length, n); assert.equal(w.references.at(-1), quick); w.fire('export'); assert.equal(w.exports.at(-1).plan, quick);
  w.toggle('manual-target', true); assert.equal(w.el('stock-policy').value, 'outside'); await w.fire('form', 'submit');
  assert.deepEqual(w.requests.at(-1), {basis: 'at', components: [{element: 'Nb', percent: 75}, {element: 'Sn', percent: 25}], sweep: null,
    fixed_stock: {basis: 'formula', formula: 'Nb₃Sn', policy: 'outside', mass_g: nb3snMass}});
  assert.equal(w.el('export').disabled, false);
});

test('second specimen to curve to local batch: repeats append, unselected work survives, manual Tc stays independent', async () => {
  const w = bench(); await w.planner.open();
  w.action(0, 'weigh'); assert.equal(w.el('review-specimen').value, '0');
  w.actual('mass-Ga', '7.45'); w.actual('mass-In', '2.55'); w.actual('experiment', 'run-02'); w.actual('tc', '7');
  w.action(-1, 'curve'); w.fire('batch-save'); // An incomplete row cannot silently be left behind.
  assert.equal(w.transitions.length, 0); assert.equal(w.downloads.length, 0);
  w.saveReview(); assert.match(w.el('task-0').innerHTML, /已称量.*手填 Tc 7 K/);
  const measured = {text: '1,0\n2,.5\n3,1\n4,1', source: '输入文本', min: 3, max: 4, tc50: 2};
  const unresolved = {...measured, text: '1,.8\n2,.9\n3,1\n4,1', tc50: null};
  for (const record of [measured, unresolved]) {
    w.action(0, 'curve'); const {scope, existing} = w.transitions.at(-1);
    assert.equal(scope.label, 'S02 · run-02'); assert.equal(existing, null);
    scope.attach(record); scope.back(); assert.throws(() => scope.attach(record));
  }
  assert.match(w.el('task-0').innerHTML, /2 次曲线 · 最近 Tc50 未确定/);
  assert.doesNotMatch(w.el('task--1').innerHTML, /手填 Tc|次曲线/);
  assert.match(w.el('file-status').textContent, /本批尚未保存到文件.*1 份样品有变更/);
  w.action(0, 'view', 0); assert.equal(w.transitions.at(-1).existing.tc50, 2);
  w.pick(0, false); w.fire('export'); assert.doesNotMatch(w.exports.at(-1).csv, /run-02|R-T曲线次数/);
  w.fire('batch-save'); const archive = w.downloads.at(-1); assert.match(archive.name, /\.lmsc\.json$/);
  assert.match(w.el('file-status').textContent, /确认浏览器下载/);
  const other = bench(); await other.loadBatch(archive.blob); // Before opening any model or loading recipe options.
  assert.equal(other.requests.length, 0); assert.match(other.el('file-status').textContent, /已打开批次/);
  assert.equal(other.el('editor-fields').disabled, true); assert.equal(other.el('review-tc').value, '7');
  assert.equal(other.el('review-mass-Ga').value, '7.45'); assert.match(other.el('selection').textContent, /2 \/ 3/);
  assert.match(other.el('task-0').innerHTML, /复核第 1 次/); other.action(0, 'view', 1);
  assert.equal(other.transitions.at(-1).existing.text, unresolved.text); assert.equal(other.transitions.at(-1).existing.tc50, null);
  other.pick(0, true); other.fire('export'); assert.match(other.exports.at(-1).csv, /最近曲线_Tc50_K/);
  assert.equal(w.requests.length, 1); assert.equal(other.requests.length, 0);
});

test('both analysis views follow saved batch mutations and replacement, not unsaved review edits', async () => {
  let starts = 0;
  const updates = [], trendUpdates = [], view = {init() { starts++; }, setSheet(sheet) {
    updates.push({sheet, count: sheet?.curves.get(0)?.length ?? 0, id: sheet?.reviews.get(0)?.experiment_id});
  }};
  const w = bench(false, {CurveCompareView: view, CompositionTrendView: {init() { starts++; }, setSheet(s) { trendUpdates.push(s); }}});
  await w.planner.open();
  assert.equal(starts, 2); assert.ok(w.el('curve-compare').hidden && w.el('trend-open').hidden);
  const first = updates.at(-1).sheet;
  const r = {text: '1,0\n2,.5\n3,1\n4,1', source: '输入文本', min: 3, max: 4, tc50: 2};
  for (const count of [1, 2]) {
    w.action(0, 'curve'); w.transitions.at(-1).scope.attach(r);
    assert.equal(updates.at(-1).sheet, first); assert.equal(updates.at(-1).count, count);
  }
  w.action(0, 'weigh'); w.actual('mass-Ga', '7.45'); w.actual('mass-In', '2.55'); w.actual('experiment', 'new-id');
  assert.equal(updates.at(-1).id, undefined); w.saveReview(); assert.equal(updates.at(-1).id, 'new-id');
  w.fire('batch-save'); w.server.allowReplace = true; await w.loadBatch(w.downloads.at(-1).blob);
  assert.notEqual(updates.at(-1).sheet, first); assert.equal(updates.at(-1).count, 2);
  w.fire('unlock'); assert.equal(updates.at(-1).sheet, null);
  assert.deepEqual(trendUpdates, updates.map(({sheet}) => sheet));
});

test('an invalid, declined or stale archive read does not replace a current batch or draft', async () => {
  const w = bench(); await loadStockExample(w); w.fire('batch-save'); const archive = w.downloads.at(-1).blob;
  w.actual('stock-mass', '7.80'); const before = w.server.confirmations;
  await w.loadBatch(new Blob(['{}'])); assert.match(w.el('file-message').textContent, /未能打开/);
  assert.equal(w.server.confirmations, before); assert.equal(w.el('review-stock-mass').value, '7.80');
  await w.loadBatch(archive); assert.equal(w.server.confirmations, before + 1);
  assert.match(w.el('file-message').textContent, /已取消打开/); assert.equal(w.el('review-stock-mass').value, '7.80');
  let finish; const slow = w.loadBatch({size: 2, arrayBuffer: () => new Promise(resolve => { finish = resolve; })});
  w.server.allowReplace = true; await w.loadBatch(archive, 'stock.lmsc.json'); finish(new ArrayBuffer(0)); await slow;
  assert.match(w.el('file-status').textContent, /已打开批次：stock/); assert.equal(w.el('file-message').textContent, '');
  assert.equal(w.el('mass-mode').value, 'stock'); assert.equal(w.el('stock-definition').value, 'Ga:In=3:1');
  assert.equal(w.el('target-definition').value, 'Ga:In:Sn=60:20:20'); assert.equal(w.el('stock-mass').value, '8');
  assert.equal(w.el('review-stock-mass').value, '');
});

test('scale division is optional and advisory; flag 0.2 mg below 1 mg without rounding or regenerating a plan', async () => {
  const w = bench(); await w.planner.open(); w.field('mass', '1'); w.field('step', '0.02'); await w.fire('form', 'submit');
  const n = w.requests.length; w.field('division', '1'); assert.match(w.el('precision-0').textContent, /相差 0\.2 mg.*小于一格/);
  assert.equal(w.el('precision--1').hidden, true); w.field('division', '0.2'); assert.equal(w.el('precision-0').hidden, true);
  w.field('division', '-2'); assert.match(w.el('division-hint').textContent, /大于 0/);
  w.field('division', ''); assert.equal(w.el('division-hint').textContent, ''); assert.equal(w.requests.length, n);
  w.percent(0, '73.5'); assert.match(w.el('total').textContent, /还差 1\.5 个百分点/);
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
