const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

// Drive the same form and board handlers as the browser, without a DOM package.
function workspace(fetchSamples) {
  const elements = new Map(), tabs = [], requests = [], recipes = [];
  function $(id) {
    if (!elements.has(id)) elements.set(id, {
      value: '', innerHTML: '', textContent: '', hidden: false, style: {}, attributes: {}, events: {},
      classList: {contains: () => true},
      addEventListener(name, callback) { this.events[name] = callback; },
      setAttribute(k, v) { this.attributes[k] = v; }, getAttribute(k) { return this.attributes[k]; },
      setCustomValidity(message) { this.validityMessage = message; }, reportValidity() {},
      focus() { this.focused = true; }, select() {}, querySelector() { return null; },
    });
    return elements.get(id);
  }
  $('sample-min-tc').value = '0';
  $('sample-elements').value = 'Ga, In';
  const context = vm.createContext({
    URLSearchParams, navigator: {}, document: {addEventListener() {}},
    getSampleData(url) { const q = new URL(url, 'http://localhost').searchParams; requests.push(q); return fetchSamples(q); },
    onTab: name => tabs.push(name),
    RecipePlanner: {fromSample: sample => recipes.push(sample)},
  });
  for (const file of ['sample-report.js', 'sample-atlas.js', 'app.js']) {
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../app/static', file), 'utf8'), context);
  }
  context.document.getElementById = $;
  context.document.querySelectorAll = () => [];
  vm.runInContext('fetchJson = getSampleData; switchTab = onTab; toast = () => {}; SampleAtlas.init()', context);
  const clickRow = (id, key, row) => $(id).events.click({target: {
    closest: selector => selector === (key === 'pickRow' ? '[data-pick-row]' : '[data-remove-row]') ? {dataset: {[key]: row}} : null,
  }});
  return { $, requests, tabs, recipes, open: () => vm.runInContext('SampleAtlas.open()', context),
    pick: row => clickRow('sample-cards', 'pickRow', row), remove: row => clickRow('sample-selected', 'removeRow', row) };
}
const row = (id, formula, tc_k = 0) => ({row: id, formula, tc_k, composition: [{element: 'Ga', fraction: 1}]});
const page = (samples, n = 1, total = samples.length) => ({page: n, page_size: 6, total, samples});

test('normalizes element queries and does not allow an old response to replace newer results', async () => {
  let finishOld;
  const { $, open, requests } = workspace(q => q.get('elements') === 'Ga,In'
    ? new Promise(resolve => { finishOld = resolve; }) : page([row(4, '<updated>')]));
  const first = open();
  $('sample-elements').value = 'sn，NB sn';
  $('sample-min-tc').value = '12';
  $('sample-search').events.submit({preventDefault() {}});
  await new Promise(resolve => setImmediate(resolve));
  finishOld(page([row(2, 'old')]));
  await first;
  assert.equal(requests[1].get('elements'), 'Sn,Nb');
  assert.equal(requests[1].get('min_tc'), '12');
  assert.match($('sample-cards').innerHTML, /&lt;updated&gt;/);
  assert.doesNotMatch($('sample-cards').innerHTML, /old|<updated>/);
  $('sample-elements').value = 'Ga0.8In0.2';
  $('sample-search').events.submit({preventDefault() {}});
  assert.match($('sample-elements').validityMessage, /元素符号/);
  assert.equal(requests.length, 2);
});

test('shortlist retains separate source rows across pages but transfers only new formulas to a draft', async () => {
  const { $, open, pick, remove, requests, tabs } = workspace(q => q.get('page') === '1'
    ? page([row(2, 'Ga'), row(3, 'Ga'), row(4, 'In'), row(5, 'Sn'), row(6, 'V')], 1, 8)
    : page([row(8, 'Nb')], 2, 8));
  await open();
  assert.equal($('sample-copy').disabled, true);
  for (const id of [2, 3, 4, 5, 6]) pick(id);
  assert.equal($('sample-copy').disabled, false);
  assert.equal($('sample-selected-count').textContent, '4 / 4');
  assert.doesNotMatch($('sample-selected').innerHTML, /NaN|第 6 行/);
  await $('sample-next').events.click();
  assert.equal($('sample-selected-count').textContent, '4 / 4');
  remove(5); pick(8);
  await $('sample-copy').events.click(); // clipboard not available: use manual copy
  assert.equal($('sample-copy-manual').hidden, false);
  assert.match($('sample-summary').value, /Tc_K/);
  $('batch-input').value = 'MgB2,Ga';
  $('sample-to-batch').events.click();
  assert.equal($('batch-input').value, 'MgB2,Ga\nIn\nNb');
  assert.deepEqual(tabs, ['batch']);
  assert.equal(requests.length, 2); // no prediction or training request
});

test('atlas transfer counts a paired mass ratio as one entry and keeps the original draft', async () => {
  const { $, open, pick, requests } = workspace(() => page([row(2, 'Sn')]));
  await open(); pick(2);
  const draft = Array(998).fill('Nb').join('；') + '\nGa：3， In：1';
  $('batch-input').value = draft;
  $('sample-to-batch').events.click();
  assert.equal($('batch-input').value, draft + '\nSn');
  assert.equal($('batch-count').textContent, '已输入 1000 条组成');
  assert.equal(requests.length, 1);
});

test('the comparison board and its jump appear with a pick; removing the last row returns keyboard focus', async () => {
  const { $, open, pick, remove } = workspace(() => page([row(7, 'Ga')]));
  await open();
  for (const id of ['sample-board', 'sample-jump-board']) assert.equal($(id).hidden, true);
  assert.equal($('sample-selected').innerHTML, '');
  pick(7);
  for (const id of ['sample-board', 'sample-jump-board']) assert.equal($(id).hidden, false);
  assert.match($('sample-selected').innerHTML, /CSV 第 7 行/);
  remove(7); assert.equal($('sample-board').hidden, true); assert.ok($('sample-results-title').focused);
});

test('filter help keeps the CSV source, temperature column and row convention available on demand', () => {
  const html = fs.readFileSync(path.join(__dirname, '../app/templates/sample_atlas.html'), 'utf8');
  assert.doesNotMatch(html, /atlas-masthead/);
  assert.match(html, /<aside\b[^>]*id="sample-board"[^>]*\bhidden\b/);
  const source = [...html.matchAll(/<details\b([^>]*)>(.*?)<\/details>/gs)]
    .find(([, , body]) => body.includes('data/superconductors.csv'));
  assert.ok(source, 'CSV provenance is inside a disclosure');
  assert.doesNotMatch(source[1], /\bopen\b/);
  assert.match(source[2], /<summary>[^<]*来源[^<]*<\/summary>/);
  for (const detail of ['LM-based-SC', 'Tc_K', '不是模型预测', 'CSV 行号包含表头']) assert.ok(source[2].includes(detail));
});

test('closed cards keep the reading, CSV row and actions visible; composition expands with units', async () => {
  const sample = {row: 42, formula: 'Ga2In', tc_k: 4.5, composition: [
    {element: 'Ga', fraction: .622}, {element: 'In', fraction: .378}]};
  const { $, open } = workspace(() => page([sample]));
  await open();
  const card = $('sample-cards').innerHTML;
  const details = card.match(/<details\b([^>]*)>\s*(<summary\b[^>]*>.*?<\/summary>)(.*?)<\/details>/s);
  assert.ok(details, 'native composition disclosure');
  assert.doesNotMatch(details[1], /\bopen\b/);
  const compact = card.replace(details[0], details[2]);
  assert.match(compact, /Ga<sub>2<\/sub>In/);
  assert.match(compact, /记录 Tc.*?4\.5.*? K/s);
  assert.doesNotMatch(compact, /62\.2|37\.8/);
  assert.match(compact, /CSV 第 42 行/);
  assert.match(compact, /data-pick-row="42"/);
  assert.match(compact, /data-recipe-row="42"/);
  assert.match(details[3], /Ga 62\.2 at%/);
  assert.match(details[3], /In 37\.8 at%/);
});

test('recipe handoff preserves the stored fractions and source row, without another request', async () => {
  const sample = {row: 42, formula: 'Ga50In50', tc_k: 4, composition: [
    {element: 'Ga', fraction: .622}, {element: 'In', fraction: .378}]};
  const { $, open, recipes, requests } = workspace(() => page([sample]));
  await open();
  assert.match($('sample-cards').innerHTML, /data-recipe-row="42"/);
  $('sample-cards').events.click({target: {closest: s => s === '[data-recipe-row]' ? {dataset:{recipeRow:'42'}} : null}});
  assert.deepEqual(recipes, [sample]);
  assert.equal(requests.length, 1);
});

test('distinguishes no matches from an unavailable data source and allows retry', async () => {
  let fail = true;
  const { $, open } = workspace(() => { if (fail) throw Error('内置数据文件不存在'); return page([]); });
  await open();
  assert.equal($('sample-status').textContent, '内置数据文件不存在');
  assert.equal($('sample-status').getAttribute('data-error'), 'true');
  assert.match($('sample-cards').innerHTML, /data-sample-retry/);
  fail = false;
  await $('sample-cards').events.click({target: {closest: s => s === '[data-sample-retry]'}});
  assert.match($('sample-status').textContent, /没有符合条件的记录/);
  assert.match($('sample-cards').innerHTML, /data-sample-reset/);
  assert.equal($('sample-status').getAttribute('data-error'), 'false');
  assert.equal($('sample-pagination').hidden, true);
  assert.equal($('sample-export').disabled, true);
});
