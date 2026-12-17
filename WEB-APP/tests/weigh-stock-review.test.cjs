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
  const nodes = new Map(), dynamic = [], heading = {}, network = [], recordChanges = [], draftChanges = [];
  const document = {getElementById: id => nodes.get(id), activeElement: null, addEventListener() {}};
  const node = id => ({id, events: {}, dataset: {}, _value: '', validity: {valid: true, badInput: false},
    get value() { return this._value; },
    set value(v) { this._value = String(v); this.validity = {valid: true, badInput: false}; },
    contains(child) { for (let p = child; p; p = p.parentElement) if (p === this) return true; return false; },
    appendChild(child) {
      if (child.contains(document.activeElement)) document.activeElement = null; // Reparenting can blur a real input.
      child.parentElement = this; return child;
    },
    focus() { document.activeElement = this; }, addEventListener(type, fn) { this.events[type] = fn; }});
  for (const [, id] of file('templates/recipe_planner.html').matchAll(/\bid="(recipe-[\w-]+)"/g)) nodes.set(id, node(id));
  const el = name => nodes.get(`recipe-review-${name}`);
  const mount = name => { const n = node(`recipe-review-${name}`); nodes.set(n.id, n); return n; };
  const details = nodes.get('recipe-review'), home = el('home');
  home.appendChild(details);
  for (const name of ['specimen', 'form']) details.appendChild(el(name));
  for (const name of ['masses', 'experiment', 'tc', 'note', 'save', 'reset', 'delete']) el('form').appendChild(el(name));
  el('comparison').parentElement = {tHead: {rows: [{cells: [{}, heading]}]}};
  let markup;
  Object.defineProperty(el('masses'), 'innerHTML', {get() { return markup; }, set(html) {
    markup = html;
    for (const id of dynamic.splice(0)) nodes.delete(id);
    for (const [, id] of html.matchAll(/<input\b[^>]*\bid="([^"]+)"/g)) { dynamic.push(id); nodes.set(id, el('masses').appendChild(node(id))); }
  }});
  const ctx = vm.createContext({document, confirm: () => true, fetch: (...args) => { network.push(args); throw Error('unexpected network call'); }});
  for (const script of ['app.js', 'recipe-sheet.js', 'weigh-review.js']) vm.runInContext(file(`static/${script}`), ctx);
  const view = vm.runInContext('WeighReview', ctx), sheet = stockSheet();
  const renderSlots = () => sheet.base.rows.forEach(r => mount(`slot-${r.offset}`));
  renderSlots();
  view.init(offset => recordChanges.push(offset), () => draftChanges.push(view.isDirty())); view.setSheet(sheet);
  const fire = (name, event) => el(name).events[event]({preventDefault() {}});
  const field = (name, value) => { el(name).value = value; fire('form', 'input'); };
  return {el, nodes, dynamic, heading, network, field, fire, sheet, view, details, home, document, renderSlots, recordChanges, draftChanges,
    save: () => fire('form', 'submit'),
    csv: () => vm.runInContext('RecipeSheet', ctx).toCsv(sheet.base, sheet.selected, null, sheet.reviews)};
}

test('stock review prompts once for the stock and once per PURE addition, never pre-fills even a target zero', () => {
  const w = bench();
  assert.deepEqual(w.dynamic, ['recipe-review-stock-mass', ...w.sheet.base.elements.map(e => `recipe-review-mass-${e}`)]);
  const html = w.el('masses').innerHTML;
  assert.match(w.el('feed-hint').textContent, /每份只称一次.*只填补加纯料.*未知质量留空.*未投入才填 0/);
  assert.doesNotMatch(html, /填 0/); // One warning for the group, not an instruction under every input.
  for (const id of w.dynamic) {
    assert.equal(w.nodes.get(id).value, '');
    assert.ok(html.includes(`<label for="${id}">`)); assert.match(html, new RegExp(`<input id="${id}"[^>]+required>`));
  }
  assert.match(html, /固定原料实称（g）<small>目标 8 g/); assert.match(html, /Ga 纯料实际补加量（g）<small>目标 0 g</);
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
  w.view.edit(0); assert.equal(w.document.activeElement, w.el('mass-Ga'));
  assert.deepEqual(w.network, []);
});

test('a row action opens the matching specimen without checking it; both row and keyboard switches respect a silent draft', () => {
  const w = bench(), {view, details, home, el, document} = w;
  view.park(); w.renderSlots(); view.dock(); assert.equal(details.parentElement, home); // No row-local edit yet.
  w.sheet.selected.delete(1);
  assert.equal(view.edit(1), true); assert.equal(el('specimen').value, '1'); assert.equal(details.open, true);
  assert.equal(details.parentElement, el('slot-1')); assert.equal(document.activeElement, el('stock-mass'));
  assert.equal(w.sheet.selected.has(1), false);

  const input = el('stock-mass'); input.value = '7.94'; // Autofill without an input event.
  assert.equal(view.isDirty(), true); details.open = false;
  assert.equal(view.edit(0), false); assert.equal(details.open, true); assert.equal(details.parentElement, el('slot-1'));
  assert.match(el('status').textContent, /先记入本批或撤销修改/); assert.equal(el('specimen').value, '1');
  el('specimen').value = '0'; w.fire('specimen', 'change'); assert.equal(el('specimen').value, '1');
  assert.equal(document.activeElement, el('specimen')); assert.equal(details.parentElement, el('slot-1'));
  assert.equal(view.edit(1), true); assert.equal(el('stock-mass'), input); assert.equal(input.value, '7.94');
  assert.equal(w.sheet.reviews.size, 0); assert.deepEqual(w.recordChanges, []);

  w.fire('reset', 'click'); el('specimen').value = '0'; w.fire('specimen', 'change');
  assert.equal(details.parentElement, el('slot-0')); assert.equal(document.activeElement, el('specimen')); // Arrow keys still work.
  assert.equal(el('stock-mass').value, ''); assert.equal(view.isDirty(), false);
});

test('park and dock carry the same form, raw/invalid inputs and focus through table replacement, but not into a new sheet', () => {
  const w = bench(), {view, details, home, el, document} = w;
  view.edit(1); w.field('stock-mass', '7.900');
  const oldSlot = el('slot-1'), form = el('form'), stock = el('stock-mass'), incomplete = el('mass-Ga');
  incomplete.validity = {valid: false, badInput: true}; incomplete.focus();
  view.park(); assert.equal(details.parentElement, home); view.park(); // Idempotent before a redraw.
  w.renderSlots(); view.setSheet(w.sheet); view.dock();
  assert.notEqual(el('slot-1'), oldSlot); assert.equal(details.parentElement, el('slot-1')); assert.equal(details.open, true);
  assert.equal(el('form'), form); assert.equal(el('stock-mass'), stock); assert.equal(stock.value, '7.900');
  assert.equal(el('mass-Ga'), incomplete); assert.equal(incomplete.validity.badInput, true); assert.equal(document.activeElement, incomplete);
  w.save(); assert.equal(w.sheet.reviews.size, 0); assert.match(el('status').textContent, /Ga.*非负/);
  const unlock = w.nodes.get('recipe-unlock'); unlock.focus(); view.park(); w.renderSlots(); view.dock();
  assert.equal(document.activeElement, unlock); // Background refresh does not steal outside focus.
  view.setSheet(null); view.dock(); assert.equal(details.parentElement, home); assert.equal(details.open, false);
  view.setSheet(stockSheet()); view.dock(); assert.equal(details.parentElement, home); assert.equal(el('stock-mass').value, '');
});

test('curve-only work locks geometry; draft notifications do not count as record changes, even after a refused save or deletion', () => {
  const w = bench(), {view, el, sheet, recordChanges, draftChanges} = w, editor = w.nodes.get('recipe-editor-fields');
  sheet.curves = new Map([[0, {}]]); view.syncLock();
  assert.equal(editor.disabled, true); assert.equal(view.hasWork(), true); assert.equal(view.isDirty(), false);
  assert.deepEqual(recordChanges, []); assert.deepEqual(draftChanges, []);
  view.edit(1); w.field('experiment', 'draft only'); w.save(); assert.deepEqual(recordChanges, []);
  assert.equal(draftChanges.at(-1), true); w.fire('reset', 'click'); assert.equal(draftChanges.at(-1), false); assert.equal(editor.disabled, true);

  for (const [field, value] of [['stock-mass', '8'], ['mass-Ga', '0.2'], ['mass-In', '0'], ['mass-Sn', '1.8']]) w.field(field, value);
  w.save(); assert.deepEqual(recordChanges, [1]); assert.equal(draftChanges.at(-1), false);
  assert.equal(view.isDirty(), false); assert.match(el('status').textContent, /已记入本批/);
  const committed = sheet.reviews.get(1);
  w.save(); assert.equal(sheet.reviews.get(1), committed); assert.deepEqual(recordChanges, [1]); // No new unfiled work.
  el('tc').validity = {valid: false, badInput: true}; // Blank value, but an unfinished native number.
  assert.equal(view.isDirty(), true); w.fire('delete', 'click');
  assert.equal(sheet.reviews.get(1), committed); assert.deepEqual(recordChanges, [1]); assert.equal(draftChanges.at(-1), true);
  w.fire('reset', 'click'); assert.equal(el('tc').validity.badInput, false); assert.equal(draftChanges.at(-1), false);
  w.fire('delete', 'click'); assert.deepEqual(recordChanges, [1, 1]); assert.equal(sheet.reviews.size, 0);
  assert.equal(editor.disabled, true); sheet.curves.clear(); view.syncLock();
  assert.equal(editor.disabled, false); assert.equal(view.hasWork(), false); assert.deepEqual(w.network, []);
});
