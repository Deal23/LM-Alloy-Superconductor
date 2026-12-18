const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../app/static/app.js'), 'utf8');
function bench(predict) {
  const nodes = new Map(), downloads = [], requests = [], messages = [];
  const el = id => nodes.get(id);
  const document = { getElementById: el, activeElement: null, addEventListener() {} };
  function node(id) {
    const n = { value: '', textContent: '', hidden: false, disabled: false, events: {}, dataset: {}, style: {},
      addEventListener(event, fn) { this.events[event] = fn; }, setAttribute(key, value) { this[key] = value; },
      focus() { document.activeElement = this; } };
    nodes.set(id, n); return n;
  }
  for (const id of ['batch-input', 'batch-model', 'btn-batch-predict', 'batch-progress', 'batch-progress-bar', 'batch-progress-text']) node(id);
  const root = node('batch-result'), children = [];
  let markup = '';
  // Replacing the result container removes its controls, their listeners, and their focus.
  Object.defineProperty(root, 'innerHTML', { get: () => markup, set(html) {
    for (const id of children.splice(0)) { if (el(id) === document.activeElement) document.activeElement = null; nodes.delete(id); }
    markup = html;
    for (const entry of html.matchAll(/<(\w+)\b[^<>]*?\sid="([\w-]+)"[^<>]*>/g)) {
      const [tag, kind, id] = entry, after = html.slice(entry.index + tag.length);
      const n = node(id); children.push(id);
      n.hidden = /\shidden\b/.test(tag); n.open = /\sopen\b/.test(tag);
      if (kind === 'select') n.value = after.match(/^<option value="([^"]+)"/)?.[1];
      if (kind === 'tbody') n.innerHTML = after.split('</tbody>')[0];
      n.textContent = after.split('<', 1)[0];
    }
  } });
  const ctx = vm.createContext({ document, Blob, performance, save: (blob, filename) => downloads.push({ blob, filename }),
    note: msg => messages.push(msg), api: async (url, init) => {
      const payload = JSON.parse(init.body); requests.push({ url, payload }); return predict(payload);
    } });
  const run = code => vm.runInContext(code, ctx);
  run(source); run('downloadBlob = save; fetchJson = api; refreshStatus = () => {}; toast = note;');
  function field(name, value) {
    const n = el(`batch-filter-${name}`); n.focus(); n.value = value; n.events[name === 'min' ? 'input' : 'change']();
  }
  const numbers = () => Array.from(el('batch-rows').innerHTML.matchAll(/<tr>\s*<td>(\d+)<\/td>/g), m => Number(m[1]));
  return { el, root, field, numbers, document, downloads, requests, messages, run, render: ctx.renderBatchResults };
}

const records = Object.freeze([
  { formula: 'Ga', predicted_tc: 0, reliability: { score: null }, model_key: 'legacy' },
  { formula: '=bad,"x"', error: '@error <em>', predicted_tc: 999 },
  { formula: 'Ga', predicted_tc: '2.50', reliability: { level: '中', score: 0 }, model_key: '=key', model: 'A,"B"' },
  { formula: 'Sn', predicted_tc: 2.5 },
  ...[null, '  ', NaN, Infinity, false, undefined, -1].map((value, i) => ({ formula: `r${i}`, predicted_tc: value })),
].map(Object.freeze));

test('batch filters keep original indices, ties, partial failures and focus without replacing analysis data or requesting predictions', () => {
  const w = bench(); w.render(records);
  const details = w.el('batch-filters'), min = w.el('batch-filter-min');
  assert.equal(details.open, false); assert.match(w.root.innerHTML, /<summary>筛选结果<\/summary>/);
  for (const field of ['min', 'status', 'order']) assert.match(w.root.innerHTML, new RegExp(`<label for="batch-filter-${field}">`));
  assert.equal(w.el('btn-export-batch-view').hidden, true);
  assert.match(w.root.innerHTML, /4<\/strong> 条成功 · 7 条失败/);
  assert.match(w.root.innerHTML, /batch-ranking"><summary>本批预测 Tc 排名 · Top 4/); // The chart is available without displacing the table.
  assert.equal(w.el('batch-view-count').textContent, '当前 11 / 11 条');
  details.open = true;
  w.field('order', 'tc-desc'); assert.deepEqual(w.numbers(), [3, 4, 1, 11, 2, 5, 6, 7, 8, 9, 10]);
  assert.equal(w.el('btn-export-batch-view').hidden, false); // Sorting alone is a different CSV view.
  w.field('status', 'success'); assert.deepEqual(w.numbers(), [3, 4, 1, 11]);
  w.field('min', '0'); assert.deepEqual(w.numbers(), [3, 4, 1]);
  w.field('min', '2.50e0'); assert.deepEqual(w.numbers(), [3, 4]);
  assert.equal(w.el('batch-view-count').textContent, '当前 2 / 11 条');
  assert.equal(w.document.activeElement, min); assert.equal(w.el('batch-filter-min'), min);
  assert.equal(w.el('batch-filters'), details); assert.equal(details.open, true);
  w.field('status', 'failure'); assert.deepEqual(w.numbers(), []);
  assert.match(w.el('batch-rows').innerHTML, /没有符合条件/); assert.equal(w.el('btn-export-batch-view').disabled, true);
  w.field('min', ''); assert.deepEqual(w.numbers(), [2, 5, 6, 7, 8, 9, 10]);
  assert.match(w.el('batch-rows').innerHTML, /@error &lt;em&gt;/);
  assert.equal(w.run('state.batchResults'), records); assert.deepEqual(w.requests, []);
});

test('the analysis chart keeps the full batch and uses the same success and missing-value rules', () => {
  const w = bench(); w.render(records); w.field('status', 'failure');
  w.run(`let plotted; renderAnalysisBars = (_id, rows) => { plotted = rows; }; renderAnalysisBatch();`);
  assert.deepEqual(Array.from(w.run('plotted'), r => [r.label, r.count]), [['Ga', 2.5], ['Sn', 2.5], ['Ga', 0], ['r6', -1]]);
});

test('malformed thresholds never act like zero; clearing or starting a new batch restores the view', () => {
  const w = bench(); w.render(records); const details = w.el('batch-filters'); details.open = true;
  w.field('order', 'tc-desc'); w.field('status', 'failure');
  for (const raw of ['-1', '1e', 'NaN', 'Infinity', '12K', '0x10', '1e999', '1e-999']) {
    w.field('min', raw); assert.deepEqual(w.numbers(), []);
    assert.equal(w.el('batch-filter-min').value, raw); assert.equal(w.el('batch-filter-min')['aria-invalid'], 'true');
    assert.match(w.el('batch-filter-error').textContent, /非负.*有限数值/);
    assert.equal(w.el('batch-view-count').textContent, '当前 0 / 11 条'); assert.equal(w.el('btn-export-batch-view').disabled, true);
  }
  const clear = w.el('btn-clear-batch-filters'); clear.focus(); clear.events.click();
  assert.equal(w.document.activeElement, clear); assert.equal(details.open, true);
  assert.equal(w.el('batch-filter-min')['aria-invalid'], 'false'); assert.equal(w.el('batch-filter-error').textContent, '');
  assert.equal(w.el('batch-filter-status').value, 'all'); assert.equal(w.el('batch-filter-order').value, 'input');
  assert.equal(w.el('btn-export-batch-view').hidden, true); assert.deepEqual(w.numbers(), Array.from({ length: 11 }, (_, i) => i + 1));
  w.field('status', 'success'); w.field('min', '3');
  w.render([{ formula: 'new', error: 'no model' }]);
  assert.notEqual(w.el('batch-filters'), details); assert.equal(w.el('batch-filters').open, false);
  assert.equal(w.el('batch-filter-min').value, ''); assert.equal(w.el('batch-filter-status').value, 'all');
  assert.equal(w.el('batch-view-count').textContent, '当前 1 / 1 条'); assert.deepEqual(w.numbers(), [1]);
  w.render([]); assert.equal(w.root.style.display, 'none'); assert.equal(w.el('batch-filters'), undefined);
});

test('full and visible CSVs keep the original five columns, source, blanks and spreadsheet escaping in their respective orders', async () => {
  const w = bench(); w.render(records);
  const full = w.el('btn-export-batch'), view = w.el('btn-export-batch-view');
  assert.match(full.textContent, /全部 CSV/); assert.match(view.textContent, /当前 CSV/);
  full.events.click(); w.field('order', 'tc-desc'); w.field('min', '0'); view.events.click(); full.events.click();
  const [original, current, again] = w.downloads;
  assert.match(original.filename, /^LMSC_predictions_\d{4}-\d\d-\d\d\.csv$/); assert.match(current.filename, /_view_/);
  const bytes = new Uint8Array(await original.blob.arrayBuffer()); assert.deepEqual([...bytes.slice(0, 3)], [0xef, 0xbb, 0xbf]);
  const lines = async f => (await f.blob.text()).replace(/^\uFEFF/, '').split('\r\n');
  const [header, ...all] = await lines(original);
  assert.equal(header, '"formula","predicted_tc_K","reliability_level","reliability_score","error","input_index","model_key","model"');
  assert.equal(all.length, 11);
  assert.equal(all[0], '"Ga","0","","","","1","legacy",""');
  assert.equal(all[1], `"'=bad,""x""","","","","'@error <em>","2","",""`);
  assert.equal(all[2], `"Ga","2.50","中","0","","3","'=key","A,""B"""`);
  for (const row of all.slice(4, 10)) assert.match(row, /^"r\d+","","","","未返回有效的预测 Tc",/);
  assert.deepEqual(await lines(current), [header, all[2], all[3], all[0]]);
  assert.deepEqual(await lines(again), [header, ...all]); assert.deepEqual(w.requests, []);
});

test('mixed batch preserves ratio lines, duplicates and malformed inputs through prediction and export', async () => {
  const grouped = 'Ga：In＝3：1', pairs = 'Ga:3, In:1';
  const errors = ['Ga：3； In："<bad>"', '=bad,"x"', 'Nb;Ga:3, In:1'];
  const entries = ['Ga3In', 'Nb', grouped, pairs, 'Ga3In', ...errors];
  const w = bench(({ formulas }) => ({ results: formulas.map(formula => {
    if (errors.includes(formula)) return { error: '@解析失败' };
    if ([grouped, pairs].includes(formula)) return { predicted_tc: 2.5, input_basis: 'mass_ratio' };
    return { predicted_tc: 2.5 };
  }) }));
  w.el('batch-model').value = 'selected';
  w.el('batch-input').value = `Ga3In，Nb\r\n  ${grouped} \n${pairs}\nGa3In\n${errors.join('\n')}`;
  await w.run('handleBatchPredict()');
  assert.deepEqual(w.requests, [{ url: '/api/batch_predict', payload: { formulas: entries, model_key: 'selected' } }]);
  assert.deepEqual(Array.from(w.run('state.batchResults'), r => r.formula), entries);
  assert.match(w.root.innerHTML, /<th>输入组成<\/th>/);
  assert.match(w.el('batch-rows').innerHTML, /&quot;&lt;bad&gt;&quot;/);
  w.el('btn-export-batch').events.click();
  const [header, ...lines] = (await w.downloads[0].blob.text()).split('\r\n');
  assert.equal(header, '"composition","predicted_tc_K","reliability_level","reliability_score","error","input_index","model_key","model"');
  assert.equal(lines[3], '"Ga:3, In:1","2.5","","","","4","selected",""');
  assert.equal(lines[5], `"Ga：3； In：""<bad>""","","","","'@解析失败","6","selected",""`);
  assert.equal(lines[6], `"'=bad,""x""","","","","'@解析失败","7","selected",""`);
});

test('failed ratios without metadata determine the whole-batch schema, even when filtered out', async () => {
  for (const ratio of ['Ga:In=3:1', 'Ga：3； In：1', 'Ga:3, In', 'Ga：bad；In：bad']) {
    const w = bench();
    w.render([{ formula: ratio, error: '模型不可用' }, { formula: 'Ga3In', predicted_tc: 2 }]);
    w.field('status', 'success'); w.el('btn-export-batch-view').events.click();
    const text = await w.downloads[0].blob.text();
    assert.match(text, /^"composition",/); assert.match(text, /\r\n"Ga3In","2",/);
  }
});

test('chunked prediction binds result rows to submitted formulas even if a reply omits or rewrites one', async () => {
  const w = bench(({ formulas }) => ({ results: formulas.map((_, i) => i === 1 ? { error: '<bad>' } : { formula: 'canonical', predicted_tc: 0 }) }));
  const formulas = [...Array(10).fill('Ga'), 'Sn', 'Ga'];
  w.el('batch-model').value = 'A'; w.el('batch-input').value = formulas.join('；');
  await w.run('handleBatchPredict()');
  assert.deepEqual(w.requests.map(r => [r.url, r.payload.model_key, r.payload.formulas.length]), [['/api/batch_predict', 'A', 10], ['/api/batch_predict', 'A', 2]]);
  assert.deepEqual(Array.from(w.run('state.batchResults'), r => r.formula), formulas);
  assert.ok(Array.from(w.run('state.batchResults')).every(r => r.model_key === 'A')); // Include the attempted model on failures too.
  assert.equal(w.el('batch-progress').hidden, true);
  w.field('status', 'failure'); assert.deepEqual(w.numbers(), [2, 12]);
  assert.equal(w.requests.length, 2); assert.deepEqual(w.messages, []);

  const short = bench(() => ({ results: [{ predicted_tc: 0 }] })); short.el('batch-input').value = 'Ga,Sn';
  await short.run('handleBatchPredict()');
  assert.match(short.messages[0], /无法对应输入序号/); assert.equal(short.el('batch-filters'), undefined);
});
