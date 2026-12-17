const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const vm = require('node:vm');
const math = require('../app/static/transition-math.js');
const file = path => readFileSync(join(__dirname, '../app', path), 'utf8');
const demo = file('static/examples/rt-synthetic.csv');
const template = file('templates/transition.html');

function bench(TransitionMath = math, confirm = () => true) {
  const nodes = new Map(), downloads = [], pageEvents = {};
  class Node {
    constructor(tag) { Object.assign(this, {tag, attrs: {}, children: [], events: {}, dataset: {}, value: '', files: [], clientWidth: 278}); }
    append(...nodes) { this.children.push(...nodes); }
    replaceChildren(...nodes) { this.children = nodes; }
    set textContent(text) { this.replaceChildren(String(text)); }
    get textContent() { return this.children.map(c => typeof c === 'string' ? c : c.textContent).join(''); }
    set value(text) { this._value = this.tag === 'textarea' ? String(text).replace(/\r\n?/g, '\n') : String(text); }
    get value() { return this._value; }
    get valueAsNumber() { return this.value ? Number(this.value) : NaN; }
    setAttribute(k, v) { this.attrs[k] = String(v); }
    removeAttribute(k) { delete this.attrs[k]; }
    addEventListener(type, fn) { assert.ok(!this.events[type], 'init must not attach duplicate handlers'); this.events[type] = fn; }
    focus() { this.focused = true; }
  }
  for (const [, tag, id] of template.matchAll(/<([a-z][a-z0-9]*)\b[^>]*?\bid="(rt-[\w-]+)"/g)) nodes.set(id, new Node(tag));
  const el = id => nodes.get(`rt-${id}`);
  Object.defineProperty(el('file'), 'value', {
    get() { return this.files.length ? `C:\\fakepath\\${this.files[0].name}` : ''; },
    set(value) { assert.equal(value, ''); this.files = []; },
  });
  const ctx = vm.createContext({TransitionMath, Blob, TextDecoder, window: {confirm},
    addEventListener(type, fn) { pageEvents[type] = fn; },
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
  const choose = f => { el('file').files = f ? [f] : []; return fire('file', 'change'); };
  const numbers = () => el('thresholds').children.map(row => row.children.slice(1).map(c => c.textContent));
  const csv = async () => { fire('export'); return downloads.at(-1).blob.text(); };
  const warnsOnClose = () => { const event = new Event('beforeunload', {cancelable: true}); pageEvents.beforeunload(event); return event.defaultPrevented; };
  return {view, el, fire, field, analyze, choose, downloads, numbers, csv, warnsOnClose};
}

function cleared(w) {
  assert.equal(w.el('result').hidden, true);
  assert.equal(w.el('export').disabled, true); assert.equal(w.el('plot').children.length, 0);
  assert.deepEqual(w.numbers(), []);
  const n = w.downloads.length; w.fire('export'); assert.equal(w.downloads.length, n);
}
const fileOf = (text, name = 'input.csv') => Object.assign(new Blob([text]), {name});
const bounds = (w, lo, hi) => { w.field('ref-min', String(lo)); w.field('ref-max', String(hi)); };

test('format and criterion details are closed on entry; input, units, save risk and actions stay outside help', () => {
  const disclosure = template.match(/<details\b([^>]*)>\s*<summary>输入格式与判据<\/summary>([\s\S]*?)<\/details>/);
  assert.ok(disclosure); assert.doesNotMatch(disclosure[1], /\bopen\b/);
  const compact = template.replace(disclosure[0], '');
  for (const id of ['rt-format', 'rt-limit', 'rt-ref-help']) {
    assert.ok(disclosure[2].includes(`id="${id}"`)); assert.match(compact, new RegExp(`aria-describedby="[^\"]*${id}[^\"]*"`));
  }
  for (const text of ['逗号或制表符', '至少 3 点', 'UTF-8', '1 MiB', '10,000', '算术平均值', '线性插值']) {
    assert.ok(disclosure[2].includes(text)); assert.ok(!compact.includes(text));
  }
  for (const id of ['rt-file', 'rt-input', 'rt-ref-min', 'rt-ref-max', 'rt-analyze', 'rt-demo', 'rt-status']) assert.ok(compact.includes(`id="${id}"`));
  for (const text of ['温度 T（K）', '电阻 R（Ω）', '合成演示（非实测）', '不自动保存', '至少 2 点']) assert.ok(compact.includes(text));
  const picker = compact.match(/<input\b[^>]*id="rt-file"[^>]*>/)[0];
  assert.match(picker, /type="file"/); assert.doesNotMatch(picker, /\shidden\b|aria-hidden="true"|tabindex="-1"|\sdisabled\b/);
  assert.match(picker, /aria-describedby="rt-format rt-limit"/); assert.match(picker, /aria-errormessage="rt-status"/);
  assert.match(compact, /<label\b[^>]*for="rt-file"[^>]*>或选择本地 CSV \/ TSV<\/label>/);
  assert.match(compact, /<section\b[^>]*id="rt-result"[^>]*\bhidden\b/);
  assert.match(compact, /不能单独证明超导或零电阻/);
  assert.doesNotMatch(compact, /atlas-masthead|rt-empty|尚无分析结果/);
});

test('initially empty; one-click labelled demo and the shipped CSV yield identical numerical results', async () => {
  const w = bench(); cleared(w); assert.equal(w.el('input').value, ''); assert.equal(w.el('ref-min').value, '');
  w.fire('demo'); assert.equal(w.el('input').value.trim(), demo.trim());
  assert.match(w.el('source').textContent, /合成演示（非实测）.*7/);
  assert.equal(w.el('recipes').hidden, true); // A synthetic result does not invite recording a measurement.
  assert.equal(w.el('normal').textContent, '1 Ω'); assert.equal(w.el('width').textContent, '2.25 K');
  assert.match(w.el('window').textContent, /6–8 K.*3 个参考点/);
  const rows = [['0.1', '3.5'], ['0.5', '4.75'], ['0.9', '5.75']]; assert.deepEqual(w.numbers(), rows);
  const svg = w.el('plot').children[0]; assert.equal(svg.attrs.role, 'img');
  assert.match(svg.textContent, /电阻 R（Ω）/); assert.match(svg.textContent, /温度 T（K）/);
  assert.equal(svg.children.filter(n => n.attrs.class === 'rt-marker').length, 3);
  assert.match(await w.csv(), /合成演示（非实测）",7,6,8,3,1,3\.5,4\.75,5\.75,2\.25,/);
  assert.equal(w.downloads[0].name, 'LMSC_rt_summary.csv');
  await w.choose(fileOf(demo, 'rt-synthetic.csv')); cleared(w); assert.equal(w.el('ref-min').value, '');
  bounds(w, 6, 8); w.analyze(); assert.deepEqual(w.numbers(), rows); assert.match(w.el('source').textContent, /本地文件：rt-synthetic.csv.*合成演示/);
});

test('a missing math component does not replace standalone input with an unusable demo or enable registration', () => {
  const w = bench(null, () => assert.fail('do not offer to overwrite the input without the example'));
  w.field('input', '保留原始输入'); bounds(w, 3, 4); w.fire('demo');
  assert.equal(w.el('input').value, '保留原始输入'); assert.equal(w.el('ref-min').value, '3');
  assert.match(w.el('status').textContent, /分析组件未载入/); cleared(w);
  const a = specimen(w, '样品 A'); a.open(); measured(w); w.fire('attach');
  assert.match(w.el('status').textContent, /分析组件未载入/); assert.deepEqual(a.records, []);
});

test('a single sweep keeps its acquisition direction in the displayed source and the last summary column', async () => {
  const w = bench(), rows = ['1,0', '2,.5', '3,1', '4,1'];
  for (const [data, direction] of [[rows, '升温'], [rows.slice().reverse(), '降温']]) {
    w.field('input', data.join('\n')); bounds(w, 3, 4); w.analyze();
    assert.ok(w.el('source').textContent.includes(direction)); assert.equal(w.numbers()[1][1], '2');
    const [header, values] = (await w.csv()).trim().split('\r\n');
    assert.ok(header.endsWith('"原始扫温方向"')); assert.ok(values.endsWith(`"${direction}"`));
  }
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
  assert.equal(w.el('status').textContent, '正在本机读取文件');
  await w.choose(fileOf('4\t1\n3\t1\n2\t0', 'cooling.tsv')); fail(Error('old read failed')); await old;
  assert.match(w.el('input').value, /^4\t/); assert.doesNotMatch(w.el('status').textContent, /failed/);
  const caption = w.el('file-name'); assert.equal(caption.textContent, 'cooling.tsv');
  bounds(w, 3, 4); w.analyze(); assert.equal(w.el('export').disabled, false);
  old = slow(); cleared(w); assert.equal(caption.textContent, 'old.csv');
  w.field('input', 'new draft'); finish(new ArrayBuffer(0)); await old;
  assert.equal(w.el('input').value, 'new draft'); assert.equal(w.el('analyze').disabled, false); assert.equal(caption.textContent, '');
  old = slow(); w.fire('demo'); fail(Error('too late')); await old;
  assert.equal(w.el('result').hidden, false); assert.equal(w.el('status').dataset.error, 'false'); assert.equal(caption.textContent, '');
});

test('size, strict UTF-8 and point limits; every point of a valid large sweep stays in one SVG polyline', async () => {
  const w = bench(); w.fire('demo'); let reads = 0;
  await w.choose({name: 'huge.csv', size: 2 ** 20 + 1, arrayBuffer() { reads++; }});
  assert.equal(reads, 0); cleared(w); assert.match(w.el('status').textContent, /1 MiB/);
  assert.equal(w.el('file-name').textContent, ''); assert.equal(w.el('file').attrs['aria-invalid'], 'true');
  await w.choose(fileOf(Uint8Array.of(0xff))); cleared(w); assert.match(w.el('status').textContent, /UTF-8/);
  assert.equal(w.el('file-name').textContent, ''); assert.equal(w.el('file').files.length, 0);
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
  const name = 'a,"<em>…⋯...".csv';
  await w.choose(fileOf(demo, name)); bounds(w, 6, 8); w.analyze();
  assert.ok(w.el('source').textContent.includes(name)); assert.equal(w.el('notes').children[0].textContent, '=demo("<b>")');
  assert.match(await w.csv(), /"本地文件：a,""<em>…⋯\.{3}""\.csv"/);
  assert.match(await w.csv(), /"'=demo\(""<b>""\)"/);
});

const sweep = 'T_K,R_ohm\n0,0\n1,0.5\n2,1\n3,1';
function measured(w, text = sweep, lo = 2, hi = 3) {
  w.field('input', text); bounds(w, lo, hi); w.analyze();
}
function specimen(w, label, persist = () => {}) {
  const records = [], returns = [];
  const context = {label, attach(record) { persist(record); records.push({...record}); },
    back() { assert.equal(w.view.leaveSample(), true); returns.push(label); }}; // Like the planner's navigation hook.
  return {records, returns, open: (existing = null) => w.view.forSample(context, existing)};
}

test('file caption follows the literal native selection, not the draft source', async () => {
  const w = bench(), caption = w.el('file-name'), name = 'long-name'.repeat(18) + '  ...…<原样>&.csv';
  assert.equal(caption.textContent, '');
  await w.choose(fileOf(sweep, name)); bounds(w, 2, 3); w.analyze();
  assert.deepEqual(caption.children, [name]); // One plain text node, including the name's own punctuation.
  w.fire('file', 'cancel'); // Dismissing the picker with no change must not rerun validation or invalidate the result.
  assert.equal(caption.textContent, name); assert.equal(w.el('result').hidden, false);
  await w.choose(null); // A browser that clears the selection sends change with no files.
  assert.equal(caption.textContent, ''); assert.equal(w.el('input').value, sweep);
  w.analyze(); assert.ok(w.el('source').textContent.startsWith(`本地文件：${name}`));
  await w.choose(fileOf(sweep, name)); w.el('input').value += '\n4,1'; w.analyze(); // Silent form edit.
  assert.equal(caption.textContent, ''); assert.equal(w.el('file').files.length, 0);
});

test('attaching preserves exact UTF-8 file text, source and numeric references; returns once with no discard prompt', async () => {
  const w = bench(math, () => assert.fail('a saved curve does not need a discard prompt'));
  w.fire('demo');
  const a = specimen(w, '基准 <A>'); a.open();
  assert.equal(w.el('sample-label').textContent, '基准 <A>'); assert.ok(w.el('sample-heading').focused);
  assert.equal(w.el('sample').hidden, false); assert.match(w.el('sample-help').textContent, /实测.*保存文件/);
  cleared(w); assert.equal(w.el('input').value, ''); assert.equal(w.el('ref-min').value, '');
  assert.equal(w.el('attach').hidden, false); assert.equal(w.el('attach').disabled, true);
  const text = '\uFEFF' + sweep.replaceAll('\n', '\r\n') + '\r\n';
  await w.choose(fileOf(text, 'A-01.csv')); bounds(w, 2, 3); w.analyze();
  assert.equal(w.el('attach').disabled, false); assert.match(w.el('attach-note').textContent, /Tc50 = 1 K/);
  assert.equal(w.el('attach').textContent, '将 Tc50 记入 基准 <A> 并返回');
  assert.equal(w.el('back').textContent, '不追加，返回 基准 <A>');
  w.fire('attach'); w.fire('attach');
  assert.deepEqual(a.records, [{text, source: '本地文件：A-01.csv', min: 2, max: 3, tc50: 1}]);
  assert.deepEqual(a.returns, ['基准 <A>']);
  assert.ok(w.el('sample').hidden); assert.ok(w.el('attach').hidden);
  assert.equal(w.el('input').value, demo.trim()); assert.match(w.el('source').textContent, /合成演示/);
  assert.equal(w.numbers()[1][1], '4.75'); assert.equal(w.el('demo').disabled, false);
  w.field('input', sweep); assert.equal(w.el('ref-min').value, ''); // Restore the origin of the demo bounds too.
});

test('invalid, edited and silently replaced sample inputs cannot attach; a planner rejection keeps the draft', () => {
  let attempts = 0;
  const w = bench(), a = specimen(w, 'A', () => { ++attempts; throw Error('当前称量单已变化，请返回样品核对。'); }); a.open();
  measured(w, '0,1\n0,2\n2,3'); cleared(w); w.fire('attach');
  measured(w, sweep, 0, 9); cleared(w); w.fire('attach');
  measured(w); w.field('ref-min', ''); assert.ok(w.el('attach').disabled); w.fire('attach');
  for (const [id, changed] of [['ref-max', '2.5'], ['input', sweep + '\n4,1']]) {
    measured(w); w.el(id).value = changed; w.fire('attach'); cleared(w);
    assert.ok(w.el('attach').disabled); assert.match(w.el('status').textContent, /重新分析/);
    assert.equal(w.el('status').dataset.error, 'true'); assert.ok(w.el('status').focused);
  }
  assert.equal(attempts, 0); assert.deepEqual(a.records, []); assert.deepEqual(a.returns, []);
  measured(w); w.fire('attach'); assert.equal(attempts, 1);
  assert.match(w.el('attach-note').textContent, /称量单已变化/); assert.equal(w.el('attach-note').dataset.error, 'true');
  assert.ok(w.el('attach-note').focused); assert.equal(w.el('input').value, sweep); assert.equal(w.el('sample').hidden, false);
  assert.deepEqual(a.records, []); assert.deepEqual(a.returns, []);
  const b = specimen(w, 'B'); b.open(); cleared(w); w.fire('attach');
  assert.equal(w.el('input').value, ''); assert.equal(w.el('ref-max').value, ''); assert.deepEqual(b.records, []);
  measured(w); w.fire('attach'); assert.equal(b.records.length, 1); assert.deepEqual(a.records, []);
});

test('a valid unresolved midpoint attaches as null with an explanation; a resolved 0 K stays numeric zero', () => {
  const w = bench(), a = specimen(w, 'S02 · run-02');
  a.open(); measured(w, '0,0.1\n1,0.6\n2,0.4\n3,1\n4,1', 3, 4);
  assert.equal(w.el('attach').disabled, false); assert.match(w.el('attach-note').textContent, /Tc50 未确定（不是 0 K）/);
  assert.equal(w.el('attach').textContent, '将未确定的 Tc50 记入 S02 · run-02 并返回');
  w.fire('attach'); a.open(); measured(w, '0,0.5\n1,1\n2,1', 1, 2);
  assert.equal(w.el('attach').textContent, '将 Tc50 记入 S02 · run-02 并返回'); w.fire('attach');
  assert.deepEqual(a.records.map(r => r.tc50), [null, 0]);
  assert.ok(a.records.every(r => r.source === '输入文本'));
});

test('inspecting reanalyzes immutable raw data, allows export but not editing, replacement or duplication', async () => {
  const w = bench(math, () => assert.fail('read-only inspection is never a dirty draft')), a = specimen(w, '样 A');
  const existing = Object.freeze({text: sweep, source: '本地文件：A.csv', min: 2, max: 3, tc50: 999});
  a.open(existing); assert.match(w.el('sample-help').textContent, /只读/); assert.equal(w.numbers()[1][1], '1');
  assert.equal(w.el('input').value, sweep); assert.equal(w.el('ref-min').value, '2'); assert.match(w.el('source').textContent, /A\.csv/);
  for (const id of ['input', 'ref-min', 'ref-max']) assert.equal(w.el(id).readOnly, true);
  for (const id of ['file', 'analyze', 'demo', 'attach']) assert.equal(w.el(id).disabled, true);
  assert.equal(w.el('attach').hidden, true); assert.match(await w.csv(), /A\.csv/);
  await w.choose({name: 'other.csv', size: 1, arrayBuffer: () => assert.fail('read-only file picker')});
  w.analyze(); w.fire('demo'); w.fire('attach'); assert.deepEqual(a.records, []); assert.equal(w.el('input').value, sweep);
  a.open({...existing, text: '坏数据'}); cleared(w); assert.ok(w.el('attach').disabled); w.fire('back');
  assert.deepEqual(a.returns, ['样 A']); assert.deepEqual(a.records, []);
  a.open(); assert.equal(w.el('input').value, ''); assert.equal(w.el('input').readOnly, false);
});

test('cancelled navigation/return keeps the specimen draft; confirmed return restores only the standalone draft', () => {
  let allow = false; const prompts = [], w = bench(math, question => { prompts.push(question); return allow; });
  w.fire('demo'); w.el('ref-min').value = '6.1'; // A silent change must not resurrect the old chart later.
  const a = specimen(w, 'A'), b = specimen(w, 'B'); a.open();
  w.field('input', 'A 的未完成输入'); w.field('ref-min', '2');
  assert.match(w.el('status').textContent, /实测草稿尚未记入本批/);
  assert.equal(w.warnsOnClose(), true);
  assert.equal(w.view.leaveSample(), false); assert.equal(b.open(), false); w.fire('back');
  assert.equal(prompts.length, 3); assert.ok(prompts.every(q => q.includes('「A」')));
  assert.equal(w.el('sample-label').textContent, 'A'); assert.equal(w.el('input').value, 'A 的未完成输入');
  assert.equal(w.el('ref-min').value, '2'); assert.deepEqual(a.returns, []);
  allow = true; w.fire('back'); assert.deepEqual(a.returns, ['A']); assert.equal(prompts.length, 4);
  assert.equal(w.view.leaveSample(), true); assert.equal(w.warnsOnClose(), false);
  assert.deepEqual(a.records, []); assert.deepEqual(b.returns, []);
  assert.equal(w.el('input').value, demo.trim()); assert.equal(w.el('ref-min').value, '6.1'); cleared(w);
  w.analyze(); assert.equal(w.numbers()[1][1], '4.75'); assert.match(w.el('source').textContent, /合成演示/);
  a.open(); assert.equal(w.view.leaveSample(), true); assert.equal(prompts.length, 4); // Empty editor: no prompt.
});

test('the demo button and the shipped synthetic sweep (including a renamed file or a reversed paste) cannot log an experiment', async () => {
  const w = bench(), a = specimen(w, 'A'); a.open(); assert.ok(w.el('demo').disabled); w.fire('demo');
  assert.equal(w.el('input').value, '');
  for (const name of ['rt-synthetic.csv', 'renamed.csv']) {
    await w.choose(fileOf(demo, name)); bounds(w, 6, 8); w.analyze(); cleared(w);
    assert.match(w.el('status').textContent, /合成演示.*不能追加/); assert.ok(w.el('attach').disabled); w.fire('attach');
  }
  measured(w, demo.trim().split('\n').slice(1).reverse().join('\n').replaceAll(',', '\t'), 6, 8); w.fire('attach');
  assert.deepEqual(a.records, []); assert.deepEqual(a.returns, []);
});

test('late file reads do not cross standalone, specimen, read-only or leave boundaries', async () => {
  const w = bench(), a = specimen(w, 'A'), b = specimen(w, 'B');
  function delayed() {
    let resolve;
    const pending = w.choose({name: 'stale.csv', size: 8, arrayBuffer: () => new Promise(done => { resolve = done; })});
    assert.ok(w.el('analyze').disabled);
    return () => { resolve(new TextEncoder().encode('stale').buffer); return pending; };
  }
  const caption = w.el('file-name');
  await w.choose(fileOf('独立草稿', 'standalone.csv')); const first = delayed(); a.open(); await first();
  assert.equal(w.el('input').value, ''); assert.equal(w.el('analyze').disabled, false); assert.equal(caption.textContent, '');
  const second = delayed(); b.open({text: sweep, source: '样 B', min: 2, max: 3, tc50: 1}); await second();
  assert.equal(w.el('input').value, sweep); assert.equal(w.el('analyze').disabled, true); assert.equal(w.numbers()[1][1], '1');
  assert.equal(caption.textContent, ''); assert.ok(w.el('file-field').hidden);
  a.open(); const third = delayed(); assert.equal(w.view.leaveSample(), true); await third();
  assert.equal(w.el('input').value, '独立草稿'); cleared(w); assert.equal(w.el('analyze').disabled, false);
  assert.equal(caption.textContent, ''); // Restoring text and provenance does not restore a native FileList.
  assert.deepEqual(a.records, []); assert.deepEqual(b.records, []); assert.deepEqual(a.returns, []);
});
