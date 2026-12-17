const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const vm = require('node:vm');
const file = path => readFileSync(join(__dirname, '../app', path), 'utf8');

function stockSheet() {
  const elements = ['Ga', 'In', 'Sn'], molar_masses_g_mol = {Ga: 69.723, In: 114.818, Sn: 118.71};
  const rows = [[6, 2, 2], [6.2, 2, 1.8]].map((grams, offset) => {
    const mol = grams.reduce((s, g, i) => s + g / molar_masses_g_mol[elements[i]], 0);
    return {offset, delta_pct: 2 * offset, sample_mass_g: 10, predicted_tc_k: null, components: elements.map((element, i) => {
      const mass_g = grams[i], stock_g = [6, 2, 0][i];
      return {element, mass_g, stock_g, add_g: mass_g - stock_g, wt_pct: 10 * mass_g, at_pct: mass_g / molar_masses_g_mol[element] / mol * 100};
    })};
  });
  const fixed_stock = {basis: 'wt', mass_g: 8, policy: 'minimum', wt_fractions: {Ga: 0.75, In: 0.25}, components: [{element: 'Ga', percent: 75}, {element: 'In', percent: 25}]};
  return {base: {elements, rows, molar_masses_g_mol, basis: 'wt', fixed_stock, fixed_component: null, sample_mass_g: null, model: null,
    sweep: {vary: 'Ga', balance: 'Sn', step: 2, each_side: 1}}, selected: new Set([0, 1]), reviews: new Map()};
}

function bench() {
  const nodes = new Map(), dynamic = [], heading = {}, network = [];
  const node = id => ({id, events: {}, dataset: {}, _value: '', validity: {valid: true, badInput: false},
    get value() { return this._value; }, set value(v) { this._value = String(v); },
    focus() { this.focused = true; }, addEventListener(type, fn) { this.events[type] = fn; }});
  for (const [, id] of file('templates/recipe_planner.html').matchAll(/\bid="(recipe-[\w-]+)"/g)) nodes.set(id, node(id));
  const el = name => nodes.get(`recipe-review-${name}`);
  el('comparison').parentElement = {tHead: {rows: [{cells: [{}, heading]}]}};
  let markup;
  Object.defineProperty(el('masses'), 'innerHTML', {get() { return markup; }, set(html) {
    markup = html;
    for (const id of dynamic.splice(0)) nodes.delete(id);
    for (const [, id] of html.matchAll(/<input\b[^>]*\bid="([^"]+)"/g)) { dynamic.push(id); nodes.set(id, node(id)); }
  }});
  const ctx = vm.createContext({document: {getElementById: id => nodes.get(id), addEventListener() {}},
    confirm: () => true, fetch: (...args) => { network.push(args); throw Error('unexpected network call'); }});
  for (const script of ['app.js', 'recipe-sheet.js', 'weigh-review.js']) vm.runInContext(file(`static/${script}`), ctx);
  const view = vm.runInContext('WeighReview', ctx), sheet = stockSheet();
  view.init(() => {}); view.setSheet(sheet);
  const fire = (name, event) => el(name).events[event]({preventDefault() {}});
  const field = (name, value) => { el(name).value = value; fire('form', 'input'); };
  return {el, nodes, dynamic, heading, network, field, fire, sheet, view, save: () => fire('form', 'submit'),
    csv: () => vm.runInContext('RecipeSheet', ctx).toCsv(sheet.base, sheet.selected, null, sheet.reviews)};
}

test('stock review prompts once for the stock and once per PURE addition, never pre-fills even a target zero', () => {
  const w = bench();
  assert.deepEqual(w.dynamic, ['recipe-review-stock-mass', ...w.sheet.base.elements.map(e => `recipe-review-mass-${e}`)]);
  const html = w.el('masses').innerHTML;
  for (const id of w.dynamic) {
    assert.equal(w.nodes.get(id).value, '');
    assert.ok(html.includes(`<label for="${id}">`)); assert.match(html, new RegExp(`<input id="${id}"[^>]+required>`));
  }
  assert.match(html, /固定原料实称（g）<small>目标 8 g/); assert.match(html, /Ga 纯料实际补加量（g）<small>目标 0 g；未补加填 0/);
  assert.match(html, /Sn 纯料实际补加量（g）<small>目标 2 g/);
  w.save(); assert.match(w.el('status').textContent, /固定原料.*非负/); assert.equal(w.sheet.reviews.size, 0);
  w.field('stock-mass', '7.8'); w.field('mass-Sn', '2.2'); w.save(); assert.match(w.el('status').textContent, /Ga.*补加/);
  w.field('mass-Ga', '0'); w.save(); assert.match(w.el('status').textContent, /In.*补加/); assert.equal(w.sheet.reviews.size, 0);
  w.field('mass-In', '0'); w.field('experiment', 'demo'); w.save();
  assert.deepEqual(JSON.parse(JSON.stringify(w.sheet.reviews.get(0))), {stock_mass_g: 7.8, masses_g: {Ga: 0, In: 0, Sn: 2.2}, experiment_id: 'demo', note: '', measured_tc_k: null});
  assert.equal(w.el('result').hidden, false); assert.equal(w.heading.textContent, '元素当量（g）');
  assert.match(w.el('total').textContent, /目标 10 g，实际 10 g.*固定原料：计划 8 g，实称 7.8 g/);
  assert.match(w.el('comparison').innerHTML, /Ga<\/th><td>6 → 5\.85.*?60 → 58\.5/);
  assert.match(w.el('comparison').innerHTML, /In<\/th><td>2 → 1\.95.*?20 → 19\.5/);
  assert.match(w.el('comparison').innerHTML, /Sn<\/th><td>2 → 2\.2.*?20 → 22/);
  assert.match(w.csv(), /"S01","demo"/); assert.deepEqual(w.network, []);
});

test('a stock-only draft locks the recipe including silent edits, but export of other selected rows and reset stay independent', () => {
  const w = bench(), editor = w.nodes.get('recipe-editor-fields');
  assert.equal(w.view.hasWork(), false);
  w.el('stock-mass').value = '7.8'; editor.events.focusin(); // Autofill without an input event.
  assert.equal(editor.disabled, true); assert.equal(w.view.hasWork(), true); assert.equal(w.el('reset').hidden, false);
  assert.equal(w.view.readyToExport(w.sheet.selected), false);
  w.el('specimen').value = '1'; w.fire('specimen', 'change'); assert.equal(w.el('specimen').value, '0');
  w.sheet.selected.delete(0); assert.equal(w.view.readyToExport(w.sheet.selected), true); assert.doesNotMatch(w.csv(), /"S01"|7\.8,/);
  w.view.setSheet(w.sheet); assert.equal(w.el('stock-mass').value, '7.8'); // A prediction refresh uses the same plain sheet.
  w.fire('reset', 'click'); assert.equal(w.el('stock-mass').value, ''); assert.equal(editor.disabled, false);
  w.field('stock-mass', '0'); w.field('mass-Ga', '0'); w.field('mass-In', '0'); w.field('mass-Sn', '0'); w.save();
  assert.equal(w.sheet.reviews.size, 0); assert.match(w.el('status').textContent, /总质量/);
  w.field('mass-Sn', '1'); w.save(); const saved = w.sheet.reviews.get(0);
  assert.equal(saved.stock_mass_g, 0); assert.equal(editor.disabled, true); assert.match(w.el('status').textContent, /未勾选/);
  for (const bad of ['', '-1', '1e-999']) {
    w.field('stock-mass', bad); w.save(); assert.match(w.el('status').textContent, /固定原料.*非负/);
    assert.equal(w.sheet.reviews.get(0), saved); assert.equal(w.el('result').hidden, true);
  }
  w.fire('reset', 'click'); assert.equal(w.el('stock-mass').value, '0'); assert.equal(w.el('mass-Ga').value, '0');
  w.el('specimen').value = '1'; w.fire('specimen', 'change'); assert.equal(w.el('stock-mass').value, ''); assert.equal(w.el('mass-Ga').value, '');
  w.el('specimen').value = '0'; w.fire('specimen', 'change'); assert.equal(w.el('stock-mass').value, '0');
  w.fire('delete', 'click'); assert.equal(editor.disabled, false); assert.equal(w.sheet.reviews.size, 0);
  w.field('stock-mass', '6'); w.view.setSheet(null); assert.deepEqual(w.dynamic, []); assert.equal(w.view.hasWork(), false);
  const next = stockSheet(); delete next.base.fixed_stock; next.base.sample_mass_g = 10;
  w.view.setSheet(next); assert.equal(w.el('stock-mass'), undefined); assert.equal(w.heading.textContent, '质量（g）');
  assert.equal(w.el('mass-Ga').value, ''); assert.match(w.el('masses').innerHTML, /Ga 实称（g）<small>目标 6 g/);
  assert.deepEqual(w.network, []);
});
