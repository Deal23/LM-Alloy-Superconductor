const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const vm = require('node:vm');
const asset = name => readFileSync(join(__dirname, '../app', name), 'utf8');
const template = asset('templates/composition_trend.html');

// Real weighing math, raw sweeps, projection and CSV; only the DOM, chart surface and download sink are simulated.
function bench() {
  const nodes = new Map(), reads = [], draws = [], downloads = [], state = {plotError: false}; let resize;
  class Node {
    constructor(tag) { this.tag = tag; this.children = []; this.events = {}; this.clientWidth = 370; }
    append(...items) { this.children.push(...items); }
    replaceChildren(...items) { this.children = items; if (this.tag === 'select') this.value = items[0]?.value ?? ''; }
    get textContent() { return this.children.map(c => typeof c === 'string' ? c : c.textContent).join(''); }
    set textContent(v) { this.replaceChildren(String(v)); }
    set innerHTML(v) { assert.fail(`unexpected markup: ${v}`); }
    focus() { state.focused = this; }
    showModal() { this.open = true; el('close').focus(); }
    close() { this.open = false; this.events.close(); }
    addEventListener(type, fn) { assert.ok(!this.events[type], 'duplicate listener'); this.events[type] = fn; }
  }
  const el = k => nodes.get('recipe-trend-' + k);
  for (const [markup, tag, id] of template.matchAll(/<([\w-]+)\b[^<>]*?\bid="(recipe-trend-[\w-]+)"[^>]*>/g)) {
    const n = new Node(tag); n.hidden = /\shidden\b/.test(markup); n.disabled = /\sdisabled\b/.test(markup); nodes.set(id, n);
  }
  nodes.set('recipe-trend-open', new Node('button')); nodes.set('recipe-sheet-heading', new Node('h3'));
  const ctx = vm.createContext({Blob, document: {getElementById: id => nodes.get(id), createElement: tag => new Node(tag), addEventListener() {}},
    ResizeObserver: class { constructor(fn) { assert.ok(!resize); resize = fn; } observe(n) { assert.equal(n, el('plot')); } },
    CompositionTrendPlot: {draw(mount, v) { draws.push(v); if (state.plotError) throw Error('test plot'); mount.replaceChildren(...(v.points.length ? [new Node('svg')] : [])); }},
    save: (blob, name) => downloads.push({blob, name})});
  const js = name => asset(`static/${name}.js`);
  for (const name of ['app', 'transition-math', 'recipe-sheet']) vm.runInContext(js(name), ctx);
  vm.runInContext('downloadBlob = save', ctx);
  const real = vm.runInContext(`(() => {${js('curve-comparison')}\nreturn CurveComparison;})()`, ctx);
  ctx.CurveComparison = {...real, read(record) { reads.push(record); return real.read(record); }};
  vm.runInContext(js('composition-trend'), ctx);
  const view = vm.runInContext(js('composition-trend-view') + '\nCompositionTrendView', ctx);
  view.init(); view.init();
  return {el, view, state, reads, downloads, draws, click: id => el(id).events.click(),
    pick(id, value) { el(id).value = value; el(id).events.change(); }, resize: w => { el('plot').clientWidth = w; resize(); }};
}
const review = (ga, indium, id = '') => ({masses_g: {Ga: ga, In: indium}, experiment_id: id, measured_tc_k: 98});
const record = (text, min, max, source) => Object.freeze({text, min, max, source, tc50: 99}); // The view must use reanalysis instead.
const a = record('1,0\n2,.2\n3,.6\n4,1\n5,1', 4, 5, '<A>...原名.csv');
const b = record('5.5,2\n4.5,2\n3.5,1.2\n2.5,.4\n1.5,0', 4.5, 5.5, 'B.csv');
const zero = record('0,.5\n1,1\n2,1', 1, 2, '0.csv'), unresolved = record('0,1\n1,1\n2,1', 1, 2, 'flat.csv');
function batch() {
  const elements = ['Ga', 'In'], masses = {Ga: 69.723, In: 114.818};
  const rows = [-1, 0, 1].map(offset => {
    const weights = [75-offset, 25+offset], sum = weights.reduce((n, wt, i) => n + wt/masses[elements[i]], 0);
    return {offset, delta_pct: offset, sample_mass_g: 10, predicted_tc_k: null, components: elements.map((element, i) => ({element,
      wt_pct: weights[i], at_pct: 100*(weights[i]/masses[element])/sum, mass_g: weights[i]/10}))};
  });
  return {base: {elements, molar_masses_g_mol: masses, rows, basis: 'wt', sweep: {vary: 'In', balance: 'Ga'}, fixed_stock: null},
    reviews: new Map([[0, review(7.45, 2.55, '<当前编号>')]]), curves: new Map([[0, [a,b]], [-1, [zero,unresolved]]]),
    get selected() { assert.fail('not a weighing CSV selection'); }, get prediction() { assert.fail('not a model prediction'); }};
}

test('two paired specimens unlock the dialog, not two repeats on one specimen; only opening reads raw curves', () => {
  const w = bench(), s = batch(); w.view.setSheet(s); w.click('open'); assert.ok(w.el('open').hidden);
  s.reviews.set(-1, review(8, 2)); w.view.setSheet(s); assert.ok(!w.el('open').hidden); assert.equal(w.reads.length, 0);
  w.click('open'); assert.equal(w.el('element').value, 'In'); assert.equal(w.el('basis').value, 'wt'); assert.equal(w.state.focused, w.el('close'));
  const v = w.draws.at(-1); assert.deepEqual(Array.from(v.points, r => [r.sample, r.run, Number(r.x.toFixed(2)), r.tc50]),
    [['S01',1,20,0], ['S02',1,25.5,2.75], ['S02',2,25.5,3.25]]);
  assert.equal(w.el('rows').children.length, 4); assert.ok(w.el('rows').textContent.includes(a.source));
  assert.match(w.el('notice').textContent, /1 次 Tc50 未确定/); assert.ok(!w.el('dir-field').hidden); assert.equal(w.reads.length, 4);
  w.pick('direction', 'cooling'); w.pick('basis', 'at'); w.pick('element', 'Ga'); w.resize(270);
  assert.equal(w.el('rows').children.length, 1); const point = w.draws.at(-1).points[0]; assert.equal(point.run, 2); assert.equal(point.tc50, 3.25);
  assert.ok(Math.abs(point.x - (7.45/69.723)/(7.45/69.723+2.55/114.818)*100) < 1e-12); assert.equal(w.reads.length, 4);
  w.el('details').open = true; w.click('close'); assert.equal(w.state.focused, w.el('open')); assert.ok(!w.el('details').open && w.el('result').hidden);
  w.click('open'); assert.equal(w.el('element').value, 'Ga'); assert.equal(w.reads.length, 4);
});

test('exports the visible controls and current saved weighing; a plot failure leaves individual readings available', async () => {
  const w = bench(), s = batch(); s.reviews.set(-1, review(8,2)); w.view.setSheet(s); w.click('open'); w.state.plotError = true;
  w.pick('direction', 'cooling'); assert.equal(w.el('plot').children.length, 0); assert.equal(w.el('rows').children.length, 1);
  assert.match(w.el('plot-note').textContent, /test plot/); assert.ok(!w.el('export').disabled);
  w.el('basis').value = 'at'; s.reviews.set(0, review(7.25, 2.75, 'updated-id')); w.click('export');
  const {name, blob} = w.downloads.at(-1), csv = Buffer.from(await blob.arrayBuffer()).toString('utf8');
  assert.match(name, /_In_at_cooling_.*\.csv$/); assert.equal(csv.charCodeAt(0), 0xfeff);
  assert.ok(csv.includes('updated-id') && csv.includes('B.csv') && !csv.includes(a.source) && !csv.includes('当前编号'));
  assert.equal(w.reads.length, 4); assert.match(w.el('actual-col').textContent, /at\.%/);
  w.state.plotError = false; w.resize(300); assert.equal(w.el('plot-note').textContent, ''); assert.ok(w.el('plot').children.length);
  w.view.setSheet(null); assert.ok(w.el('open').hidden && w.el('export').disabled); assert.equal(w.el('rows').children.length, 0);
  w.click('export'); assert.equal(w.downloads.length, 1);
});

test('unknown midpoints leave an exportable empty plot, invalid data clears old results, and a new sheet cannot inherit selections', () => {
  const w = bench(), s = batch(); s.reviews.set(-1, review(8, 2)); s.curves.set(0, [unresolved]); s.curves.set(-1, [unresolved]);
  w.view.setSheet(s); w.click('open'); assert.match(w.el('summary').textContent, /没有可绘/);
  assert.ok(w.el('dir-field').hidden && !w.el('export').disabled); assert.equal(w.el('rows').children.length, 2); assert.equal(w.el('plot').children.length, 0);
  s.reviews.set(0, review(-10, 20)); w.view.setSheet(s); assert.ok(w.el('result').hidden && w.el('export').disabled); assert.match(w.el('status').textContent, /未能读取/);
  s.reviews.set(0, review(7.45, 2.55)); s.curves.set(0, [a,b]); w.view.setSheet(s); w.pick('basis', 'at'); w.pick('direction', 'cooling');
  s.curves.set(0, [a]); w.view.setSheet(s); assert.equal(w.el('direction').value, 'all'); assert.equal(w.el('basis').value, 'at');
  s.reviews.delete(-1); w.view.setSheet(s); assert.ok(!w.el('dialog').open && w.el('open').hidden); assert.equal(w.el('rows').children.length, 0);
  const other = batch(); other.reviews.set(-1, review(8, 2)); w.view.setSheet(other); w.click('open');
  assert.deepEqual([w.el('element').value, w.el('basis').value, w.el('direction').value], ['In','wt','all']);
  w.el('dialog').events.close(); assert.ok(!w.el('result').hidden); // A late native close event from the old batch.
});
