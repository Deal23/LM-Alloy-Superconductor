const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const vm = require('node:vm');
const file = path => readFileSync(join(__dirname, '../app', path), 'utf8');
const template = file('templates/curve_comparison.html');

// The raw records, analysis, overlay and CSV writer are independent collaborators. In particular
// a chart failure doesn't imply a parse failure, and the view doesn't get to recompute the criteria.
function bench() {
  const nodes = new Map(), fixture = new WeakMap(), reads = [], comparisons = [], draws = [], csvs = [], downloads = [];
  let focus, resize, initialFocus;
  class Node {
    constructor(tag) { Object.assign(this, {tag, children: [], events: {}, hidden: false, disabled: false, open: false, clientWidth: 420}); }
    get options() { assert.equal(this.tag, 'select'); return this.children; }
    get value() { return this.tag === 'select' ? this.options[this.selectedIndex]?.value ?? '' : this._value; }
    set value(v) { if (this.tag === 'select') this.selectedIndex = this.options.findIndex(o => o.value === v); else this._value = v; }
    append(...nodes) { this.children.push(...nodes); }
    replaceChildren(...nodes) { this.children = nodes; if (this.tag === 'select') this.selectedIndex = nodes.length ? 0 : -1; }
    get textContent() { return this.children.map(n => typeof n === 'string' ? n : n.textContent).join(''); }
    set textContent(v) { this.replaceChildren(String(v)); }
    addEventListener(type, fn) { assert.ok(!this.events[type], `duplicate ${type} listener`); this.events[type] = fn; }
    focus() { focus = this; }
    showModal() { assert.equal(this.tag, 'dialog'); assert.equal(this.open, false); this.open = true; initialFocus.focus(); }
    close() { assert.equal(this.open, true); this.open = false; this.events.close(); }
  }
  for (const [start, tag, id] of template.matchAll(/<([a-z][\w-]*)\b[^>]*?\bid="(curve-compare-[\w-]+)"[^>]*>/g)) {
    const n = new Node(tag); n.hidden = /\shidden\b/.test(start); n.disabled = /\sdisabled\b/.test(start); nodes.set(id, n);
    if (/\sautofocus\b/.test(start)) initialFocus = n;
  }
  const el = id => nodes.get(`curve-compare-${id}`);
  for (const [, value, text] of template.matchAll(/<option value="([^"]+)"[^>]*>([^<]*)<\/option>/g)) {
    const o = new Node('option'); o.value = value; o.textContent = text; el('mode').append(o);
  }
  el('mode').selectedIndex = 0;
  const launch = new Node('button'), heading = new Node('h3'); launch.hidden = true;
  nodes.set('recipe-curve-compare', launch); nodes.set('recipe-sheet-heading', heading);
  const record = (source, tc50, {direction = 'warming', min = 8, max = 9, range = [0, 9], metrics = {}, error} = {}) => {
    const raw = Object.freeze({source, text: 'raw sweep', min, max, tc50: 999}); // Not the answer from reanalysis.
    const points = Object.freeze([{t: range[0], r: 0}, {t: range[1], r: 1}].map(Object.freeze));
    fixture.set(raw, error || Object.freeze({source, min, max, direction, points,
      metrics: Object.freeze({normal: 1, refCount: 2, tc10: 1, tc50, tc90: 6, width: 5, notes: [], ...metrics})}));
    return raw;
  };
  const delta = (a, b) => a.metrics.tc50 !== null && b.metrics.tc50 !== null ? b.metrics.tc50 - a.metrics.tc50 : null;
  const ctx = vm.createContext({Blob,
    document: {getElementById: id => nodes.get(id), createElement: tag => new Node(tag)},
    ResizeObserver: class { constructor(fn) { assert.ok(!resize, 'only one plot observer'); resize = fn; } observe(n) { assert.equal(n, el('plot')); } },
    RecipeSheet: {sampleCode: i => `S${String(i + 1).padStart(2, '0')}`},
    CurveComparison: {
      read(raw) { reads.push(raw); const data = fixture.get(raw); assert.ok(data); if (data instanceof Error) throw data; return data; },
      compare(a, b) {
        comparisons.push([a, b]);
        const min = Math.max(a.points[0].t, b.points[0].t), max = Math.min(a.points.at(-1).t, b.points.at(-1).t);
        return {deltaTc50: delta(a, b), overlap: min <= max ? {min, max} : null};
      },
      toCsv(a, b) {
        const text = `\uFEFFA,${a.sample},${a.run},${a.experimentId}\r\nB,${b.sample},${b.run},${b.experimentId},${delta(a, b)}\r\n`;
        csvs.push({a, b, text}); return text;
      },
    },
    CurveOverlay: {draw(mount, a, b, mode) {
      assert.equal(mount, el('plot')); assert.ok(el('dialog').open); draws.push({a, b, mode});
      if (mode === 'normalized' && [a, b].some(d => !Number.isFinite(1 / d.metrics.normal))) throw Error('R/Rn 超出数值范围，请切换到原始电阻。');
      mount.replaceChildren(new Node('svg'));
    }},
    downloadBlob(blob, name) { downloads.push({blob, name}); },
  });
  const view = vm.runInContext(file('static/curve-compare-view.js') + '\nCurveCompareView', ctx);
  const fire = (id, kind = 'click') => el(id).events[kind]();
  const pick = (id, value) => {
    const option = el(id).options.find(o => o.value === value); assert.ok(option && !option.disabled);
    el(id).value = value; fire(id, 'change');
  };
  const criteria = () => Object.fromEntries(el('rows').children.map(row => {
    const [name, a, b] = row.children; return [name.textContent, [a.textContent, b.textContent]];
  }));
  view.init(); view.init(); // Each static control and the dialog are bound once.
  return {view, el, launch, heading, record, reads, comparisons, draws, csvs, downloads, fire, pick, criteria,
    open: () => launch.events.click(), focus: () => focus,
    resize(width) { el('plot').clientWidth = width; resize(); }};
}
const sheet = (offsets, histories, reviews = new Map()) => Object.freeze({
  base: Object.freeze({rows: Object.freeze(offsets.map(offset => Object.freeze({offset})))}), curves: new Map(histories), reviews,
  get selected() { assert.fail('the weighing CSV selection is unrelated'); },
});
function cleared(w) {
  assert.equal(w.el('result').hidden, true); assert.equal(w.el('export').disabled, true);
  assert.equal(w.el('plot').children.length, 0); assert.deepEqual(w.criteria(), {}); assert.equal(w.el('delta').textContent, '');
  const count = w.downloads.length; w.fire('export'); assert.equal(w.downloads.length, count);
}

test('one closed, named native dialog; controls have visible labels and no extra persistent help', () => {
  assert.match(template.trim(), /^<dialog\b[^>]*\bid="curve-compare-dialog"[^>]*aria-labelledby="curve-compare-title"[^>]*>[\s\S]*<\/dialog>$/);
  assert.doesNotMatch(template.match(/<dialog\b[^>]*>/)[0], /\bopen\b/);
  for (const [id, name] of [['a', '实线'], ['b', '虚线'], ['mode', '纵轴']]) {
    assert.match(template, new RegExp(`<label for="curve-compare-${id}">[^<]*${name}[^<]*</label>`));
  }
  assert.match(template, /id="curve-compare-result" hidden/); assert.match(template, /value="normalized" selected/);
  assert.doesNotMatch(template, /recipe-curve-compare|\.\.\.|…|<small\b/);
});

test('closed sheets only inspect list lengths, stopping at two; no catalogue, reads or graph until opening', () => {
  const w = bench(); assert.ok(w.launch.hidden && w.launch.disabled); cleared(w);
  const s = {curves: new Map(), get base() { assert.fail('do not visit rows while closed'); }};
  const lengthsOnly = new Proxy([{}], {get(arr, key) { assert.equal(key, 'length'); return arr.length; }});
  s.curves.set(0, lengthsOnly); w.view.setSheet(s); w.open(); assert.ok(!w.el('dialog').open);
  s.curves.set(2, lengthsOnly); s.curves.set(3, {get length() { assert.fail('stop counting at two'); }});
  w.view.setSheet(s); w.view.setSheet(s); w.resize(360);
  assert.equal(w.launch.hidden, false); assert.equal(w.launch.disabled, false); assert.equal(w.el('a').options.length, 0);
  assert.deepEqual(w.reads, []); assert.deepEqual(w.draws, []); assert.equal(w.el('dialog').open, false);
  w.view.setSheet(null); assert.ok(w.launch.hidden && w.launch.disabled); cleared(w);
});

test('all runs in row order, keyed by offset and run, even with equal sources or midpoints; review metadata stays fresh', () => {
  const w = bench(), source = '=long-<em>'.repeat(12) + '…...原样.csv';
  const x1 = w.record(source, 1), x2 = w.record(source, 1), base = w.record('基准 1', 2), latest = w.record('基准 2', 3), extra = w.record('另一行', 5);
  const s = sheet([-2, -1, 0, 2], [[2, [extra]], [0, [base, latest]], [-1, [x1, x2]]], new Map([[0, {experiment_id: 'base'}]]));
  w.view.setSheet(s); w.open(); assert.equal(w.focus(), w.el('close')); // Don't open a long-name preview over the comparison on entry.
  for (const id of ['a', 'b']) {
    assert.deepEqual(w.el(id).options.map(o => o.value), ['-1:1', '-1:2', '0:1', '0:2', '2:1']);
    assert.deepEqual(w.el(id).options[1].children, [`S02 · 第 2 次 · ${source}`]);
  }
  assert.deepEqual(w.reads, [latest, x2]); const initial = w.draws.at(-1);
  assert.deepEqual([initial.mode, initial.a.sample, initial.a.run, initial.a.experimentId], ['normalized', 'S03', 2, 'base']);
  assert.deepEqual([initial.b.sample, initial.b.run, initial.b.experimentId], ['S02', 2, '']);
  assert.ok(w.el('a').options.find(o => o.value === '-1:2').disabled); assert.ok(w.el('b').options.find(o => o.value === '0:2').disabled);
  w.pick('a', '-1:1'); w.pick('mode', 'raw'); assert.match(w.el('delta').textContent, /B−A.*：0 K$/);
  s.reviews.set(-1, {experiment_id: '<新编号>'}); s.curves.set(2, [extra, w.record('新复测', 6)]); w.view.setSheet(s);
  assert.deepEqual(w.reads, [latest, x2, x1]); assert.equal(w.el('b').options.at(-1).value, '2:2');
  assert.deepEqual([w.el('a').value, w.el('b').value, w.el('mode').value], ['-1:1', '-1:2', 'raw']);
  assert.ok(w.el('a').options[0].textContent.includes('<新编号>')); w.fire('export');
  const {a, b} = w.csvs.at(-1); assert.equal(a, w.draws.at(-1).a); assert.equal(b, w.draws.at(-1).b);
  assert.deepEqual([a.sample, a.run, a.experimentId, b.sample, b.run, b.experimentId], ['S02', 1, '<新编号>', 'S02', 2, '<新编号>']);
  const updated = w.record('替换的记录', 4); s.curves.set(-1, [x1, updated]); w.view.setSheet(s);
  assert.deepEqual(w.reads, [latest, x2, x1, updated]); assert.equal(w.el('b').value, '-1:2');
  assert.match(w.el('delta').textContent, /：\+3 K$/); w.fire('export'); assert.equal(w.csvs.at(-1).b.source, '替换的记录');
});

test('single specimen defaults to its last two runs; two mutually exclusive choices can be reversed, including CSV and signed delta', async () => {
  const w = bench(), one = w.record('同名', 1.5), two = w.record('同名', 3.75), three = w.record('同名', 4);
  w.view.setSheet(sheet([0], [[0, [one, two, three]]], null)); w.open();
  assert.deepEqual([w.el('a').value, w.el('b').value], ['0:2', '0:3']);
  const s = sheet([0], [[0, [one, two]]], null); w.view.setSheet(s); w.open();
  assert.match(w.el('delta').textContent, /B−A.*：\+2\.25 K$/); assert.equal(w.el('notice').textContent, '');
  w.fire('swap'); assert.deepEqual([w.el('a').value, w.el('b').value], ['0:2', '0:1']); assert.match(w.el('delta').textContent, /B−A.*：-2\.25 K$/);
  assert.ok(w.el('a').options[0].disabled); assert.ok(w.el('b').options[1].disabled);
  w.fire('export'); const {blob, name} = w.downloads.at(-1), {a, b, text} = w.csvs.at(-1);
  assert.deepEqual([a.run, b.run, a.metrics.tc50, b.metrics.tc50], [2, 1, 3.75, 1.5]); assert.match(text, /B,S01,1,,-2\.25/);
  assert.match(name, /^LMSC_rt_S01-2_vs_S01-1_[\dTZ-]+\.csv$/); assert.equal(blob.type, 'text/csv;charset=utf-8');
  assert.equal(Buffer.from(await blob.arrayBuffer()).toString('utf8'), text); // Exactly the writer's one BOM.
  w.fire('close'); assert.equal(w.focus(), w.launch); cleared(w); w.view.setSheet(s); w.open();
  assert.deepEqual([w.el('a').value, w.el('b').value], ['0:2', '0:1']);
  w.el('dialog').close(); // Native Escape/close request, without clicking the close button.
  assert.equal(w.focus(), w.launch); cleared(w);
});

test('normalized plot errors leave the current table, delta and CSV available; axis changes and resize never reparse', () => {
  const w = bench(), a = w.record('低温段', 0, {min: 3, max: 4, range: [0, 4], metrics: {tc10: 0, tc90: 2, width: 2, normal: Number.MIN_VALUE}});
  const b = w.record('另一段', null, {direction: 'cooling', min: 20, max: 21, range: [10, 21], metrics: {tc10: null, tc90: null, width: null}});
  w.view.setSheet(sheet([0, 1], [[0, [a]], [1, [b]]])); w.open();
  const table = {'Tc10（K）': ['0', '未确定'], 'Tc50（K）': ['0', '未确定'], 'Tc90（K）': ['2', '未确定'],
    '10–90% 宽度（K）': ['2', '未确定'], '参考窗（K）': ['3–4', '20–21'], 'Rn（Ω）': ['5e-324', '1'], '扫温方向': ['升温', '降温']};
  assert.deepEqual(w.criteria(), table); assert.match(w.el('delta').textContent, /B−A.*未确定$/);
  assert.equal(w.el('notice').textContent, '扫温方向不同；参考窗不同；没有共同温区。');
  assert.match(w.el('plot-note').textContent, /原始电阻/); assert.equal(w.el('plot').children.length, 0); assert.equal(w.el('export').disabled, false);
  w.fire('export'); assert.equal(w.csvs[0].a.metrics.tc50, 0); assert.equal(w.csvs[0].b.metrics.tc50, null);
  w.pick('mode', 'raw'); assert.ok(w.el('plot').children.length); assert.equal(w.el('plot-note').textContent, '');
  const before = w.draws.length; w.resize(420); assert.equal(w.draws.length, before); w.resize(315); assert.equal(w.draws.length, before + 1);
  w.pick('mode', 'normalized'); assert.equal(w.el('plot').children.length, 0); // Never leave the raw chart under normalized units.
  assert.deepEqual(w.criteria(), table); assert.deepEqual(w.reads, [a, b]); assert.equal(w.comparisons.length, 1);
  w.fire('export'); assert.equal(w.csvs.length, 2); assert.equal(w.csvs[1].a, w.csvs[0].a);
});

test('a common endpoint is distinguished from a shared sweep interval', () => {
  const w = bench(), a = w.record('a', 2, {range: [0, 5], min: 3, max: 5}), b = w.record('b', 6, {range: [5, 9]});
  w.view.setSheet(sheet([0], [[0, [a, b]]])); w.open();
  assert.match(w.el('notice').textContent, /仅在 5 K 相接/); assert.match(w.el('delta').textContent, /：\+4 K$/);
});

test('invalid and silent selections do not export old results; switching batches discards options, graph and analysis cache', () => {
  const w = bench(), broken = w.record('<bad>', null, {error: Error('无法读取记录')}), a = w.record('A', 1), b = w.record('B', 4);
  const old = sheet([0], [[0, [broken, a, b]]]); w.view.setSheet(old); w.open();
  w.el('a').value = '0:1'; w.fire('export'); // Edited before a change event was delivered.
  assert.match(w.el('status').textContent, /无法读取记录/); cleared(w); assert.equal(w.csvs.length, 0);
  w.pick('a', '0:2'); w.el('b').value = '0:2'; w.fire('b', 'change'); cleared(w); assert.match(w.el('status').textContent, /不同/);
  w.pick('b', '0:3'); w.pick('mode', 'raw'); w.fire('export'); assert.equal(w.csvs.length, 1);
  const next = sheet([-1, 0], [[0, [a, w.record('新批文件', 6)]]], new Map([[0, {experiment_id: '新批'}]]));
  w.view.setSheet(next); assert.equal(w.el('dialog').open, false); cleared(w);
  assert.equal(w.el('a').options.length, 0); assert.equal(w.el('b').options.length, 0); assert.equal(w.el('mode').value, 'normalized');
  const n = w.reads.length; w.resize(290); assert.equal(w.reads.length, n);
  w.open(); assert.equal(w.reads.length, n + 2); assert.equal(w.reads[n], a); w.fire('export');
  assert.deepEqual([w.csvs[1].a.sample, w.csvs[1].a.experimentId, w.csvs[1].b.source], ['S02', '新批', '新批文件']);
  next.curves.set(0, [a]); w.view.setSheet(next); assert.equal(w.el('dialog').open, false); assert.ok(w.launch.hidden && w.launch.disabled);
  cleared(w); assert.equal(w.focus(), w.heading); w.view.close(); w.view.setSheet(null); cleared(w);
});
