const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const vm = require('node:vm');
const math = require('../app/static/transition-math.js');
const file = path => readFileSync(join(__dirname, '../app', path), 'utf8');
const demo = file('static/examples/rt-synthetic.csv');
const template = file('templates/transition.html');

function bench(TransitionMath = math) {
  const nodes = new Map(), downloads = [];
  class Node {
    constructor(tag) { Object.assign(this, {tag, attrs: {}, children: [], events: {}, dataset: {}, value: '', files: [], clientWidth: 278}); }
    append(...nodes) { this.children.push(...nodes); }
    replaceChildren(...nodes) { this.children = nodes; }
    set textContent(text) { this.replaceChildren(String(text)); }
    get textContent() { return this.children.map(c => typeof c === 'string' ? c : c.textContent).join(''); }
    get valueAsNumber() { return this.value ? Number(this.value) : NaN; }
    setAttribute(k, v) { this.attrs[k] = String(v); }
    removeAttribute(k) { delete this.attrs[k]; }
    addEventListener(type, fn) { assert.ok(!this.events[type], 'init must not attach duplicate handlers'); this.events[type] = fn; }
    focus() { this.focused = true; }
  }
  for (const [, tag, id] of template.matchAll(/<([a-z][a-z0-9]*)\b[^>]*?\bid="(rt-[\w-]+)"/g)) nodes.set(id, new Node(tag));
  const el = id => nodes.get(`rt-${id}`);
  const ctx = vm.createContext({TransitionMath, Blob, TextDecoder, window: {confirm: () => true},
    document: {getElementById: id => nodes.get(id), createElement: tag => new Node(tag), createElementNS: (_, tag) => new Node(tag), addEventListener() {}},
    save: (blob, name) => downloads.push({blob, name}),
  });
  // Exercise the actual workspace CSV escaping, without starting the rest of the application.
  vm.runInContext(file('static/app.js') + '\ndownloadBlob = save;', ctx);
  const view = vm.runInContext(file('static/transition-view.js') + '\nTransitionView', ctx);
  view.init(); view.init();
  const fire = (id, type = 'click') => el(id).events[type]({preventDefault() {}});
  const field = (id, value) => { el(id).value = value; fire(id, 'input'); };
  const analyze = () => fire('form', 'submit');
  const choose = f => { el('file').files = [f]; return fire('file', 'change'); };
  const numbers = () => el('thresholds').children.map(row => row.children.slice(1).map(c => c.textContent));
  const csv = async () => { fire('export'); return downloads.at(-1).blob.text(); };
  return {el, fire, field, analyze, choose, downloads, numbers, csv};
}

function cleared(w) {
  assert.equal(w.el('result').hidden, true); assert.equal(w.el('empty').hidden, false);
  assert.equal(w.el('export').disabled, true); assert.equal(w.el('plot').children.length, 0);
  assert.deepEqual(w.numbers(), []);
  const n = w.downloads.length; w.fire('export'); assert.equal(w.downloads.length, n);
}
const fileOf = (text, name = 'input.csv') => Object.assign(new Blob([text]), {name});
const bounds = (w, lo, hi) => { w.field('ref-min', String(lo)); w.field('ref-max', String(hi)); };

test('initially empty; one-click labelled demo and the shipped CSV yield identical numerical results', async () => {
  const w = bench(); cleared(w); assert.equal(w.el('input').value, ''); assert.equal(w.el('ref-min').value, '');
  w.fire('demo'); assert.equal(w.el('input').value.trim(), demo.trim());
  assert.match(w.el('source').textContent, /合成演示（非实测）.*7/);
  assert.equal(w.el('normal').textContent, '1 Ω'); assert.equal(w.el('width').textContent, '2.25 K');
  assert.match(w.el('window').textContent, /6–8 K.*3 个参考点/);
  const rows = [['0.1', '3.5'], ['0.5', '4.75'], ['0.9', '5.75']]; assert.deepEqual(w.numbers(), rows);
  const svg = w.el('plot').children[0]; assert.equal(svg.attrs.role, 'img');
  assert.match(svg.textContent, /电阻 R（Ω）/); assert.match(svg.textContent, /温度 T（K）/);
  assert.equal(svg.children.filter(n => n.attrs.class === 'rt-marker').length, 3);
  assert.match(await w.csv(), /合成演示（非实测）",7,6,8,3,1,3\.5,4\.75,5\.75,2\.25,/);
  assert.equal(w.downloads[0].name, 'LMSC_rt_summary.csv');
  await w.choose(fileOf(demo, 'rt-synthetic.csv')); cleared(w); assert.equal(w.el('ref-min').value, '');
  bounds(w, 6, 8); w.analyze(); assert.deepEqual(w.numbers(), rows); assert.match(w.el('source').textContent, /本地文件：rt-synthetic.csv/);
});

test('an edit, parse / interval error, or a silent form change cannot export the previous curve', () => {
  const w = bench(); w.fire('demo'); w.field('ref-max', ''); cleared(w);
  w.analyze(); cleared(w); assert.equal(w.el('ref-max').attrs['aria-invalid'], 'true');
  w.field('ref-max', '8.5'); w.analyze(); cleared(w); assert.match(w.el('status').textContent, /温度范围/);
  w.field('ref-max', '8'); w.analyze(); assert.equal(w.el('export').disabled, false);
  w.el('ref-min').value = '7'; w.fire('export'); cleared(w);
  w.field('input', '2,0\n3,.2\n2,1'); w.analyze(); cleared(w); assert.match(w.el('status').textContent, /折返/);
});

test('unresolved criteria have no marker and an empty numeric CSV cell; an actual zero survives', async () => {
  const w = bench(); w.field('input', '0,0.1\n1,0.6\n2,0.4\n3,1\n4,1'); bounds(w, 3, 4); w.analyze();
  assert.deepEqual(w.numbers().map(r => r[1]), ['0', '未确定', '2.833333']);
  assert.equal(w.el('width').textContent, '未确定'); assert.match(w.el('notes').textContent, /50%.*多个/);
  assert.equal(w.el('plot').children[0].children.filter(n => n.attrs.class === 'rt-marker').length, 2);
  const csv = await w.csv(); assert.match(csv, /,5,3,4,2,1,0,,2\.833\d+,,/); assert.doesNotMatch(csv, /null|NaN/);
  assert.match(csv, /10%、50%、90% Rn/);
});

test('positive fractional thresholds never become zero ohms through underflow', () => {
  const w = bench(); w.field('input', '0,0\n1,5e-324\n2,5e-324'); bounds(w, 1, 2); w.analyze();
  const rows = w.numbers(); assert.match(rows[0][0], /^[1-9][.\d]*e-325$/);
  assert.deepEqual(rows.map(r => r[1]), ['0.1', '0.5', '0.9']);
});

test('slow or failed earlier file reads cannot overwrite a newer file, edited text, or the demo', async () => {
  const w = bench(); let finish, fail;
  const slow = () => w.choose({name: 'old.csv', size: 20, arrayBuffer: () => new Promise((resolve, reject) => { finish = resolve; fail = reject; })});
  let old = slow(); assert.equal(w.el('analyze').disabled, true);
  await w.choose(fileOf('4\t1\n3\t1\n2\t0', 'cooling.tsv')); fail(Error('old read failed')); await old;
  assert.match(w.el('input').value, /^4\t/); assert.doesNotMatch(w.el('status').textContent, /failed/);
  bounds(w, 3, 4); w.analyze(); assert.equal(w.el('export').disabled, false);
  old = slow(); cleared(w); w.field('input', 'new draft'); finish(new ArrayBuffer(0)); await old;
  assert.equal(w.el('input').value, 'new draft'); assert.equal(w.el('analyze').disabled, false);
  old = slow(); w.fire('demo'); fail(Error('too late')); await old;
  assert.equal(w.el('result').hidden, false); assert.equal(w.el('status').dataset.error, 'false');
});

test('size, strict UTF-8 and point limits; every point of a valid large sweep stays in one SVG polyline', async () => {
  const w = bench(); w.fire('demo'); let reads = 0;
  await w.choose({name: 'huge.csv', size: 2 ** 20 + 1, arrayBuffer() { reads++; }});
  assert.equal(reads, 0); cleared(w); assert.match(w.el('status').textContent, /1 MiB/);
  await w.choose(fileOf(Uint8Array.of(0xff))); cleared(w); assert.match(w.el('status').textContent, /UTF-8/);
  assert.equal(w.el('input').value.trim(), demo.trim()); // Failed reading doesn't destroy the draft.
  w.field('input', '\u3000'.repeat(350000)); w.analyze(); cleared(w); assert.match(w.el('status').textContent, /1 MiB/);
  const full = Array.from({length: 10000}, (_, t) => `${t},${t < 5000 ? 0 : 1}`).join('\n');
  w.field('input', full); bounds(w, 5000, 9999); w.analyze();
  const svg = w.el('plot').children[0]; assert.ok(svg.children.length < 100);
  assert.equal(svg.children.find(n => n.tag === 'polyline').attrs.points.split(' ').length, 10000);
  w.field('input', full + '\n10000,1'); w.analyze(); cleared(w); assert.match(w.el('status').textContent, /10,?000/);
});

test('file names and warnings remain text; quoted CSV warnings cannot start spreadsheet formulas', async () => {
  const w = bench({...math, analyze(...args) { return {...math.analyze(...args), notes: ['=demo("<b>")']}; }});
  await w.choose(fileOf(demo, 'a,"<em>".csv')); bounds(w, 6, 8); w.analyze();
  assert.match(w.el('source').textContent, /<em>/); assert.equal(w.el('notes').children[0].textContent, '=demo("<b>")');
  assert.match(await w.csv(), /"本地文件：a,""<em>""\.csv"/);
  assert.match(await w.csv(), /"'=demo\(""<b>""\)"/);
});
