const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

test('reference controls precede the closed rules; results identify reference Tc separately from this specimen', () => {
  const html = fs.readFileSync(path.join(__dirname, '../app/templates/recipe_reference.html'), 'utf8');
  const help = html.match(/<details class="context-help"([^>]*)>\s*<summary>([^<]+)<\/summary>([\s\S]*?)<\/details>/);
  assert.ok(help); assert.doesNotMatch(help[1], /\bopen\b/); assert.match(help[2], /匹配规则/);
  assert.match(help[3], /id="recipe-reference-hint".*原子百分点/s); assert.match(help[3], /data\/superconductors\.csv/);
  const compact = html.replace(help[0], '');
  assert.match(compact, /<select[^>]*aria-describedby="recipe-reference-hint"/);
  assert.match(compact, /id="recipe-reference-search"/); assert.match(compact, /非本样品实测/); assert.match(compact, /记录 Tc（K）/);
  assert.doesNotMatch(compact, /归一至|原子百分点|superconductors\.csv/);
});

// Drive the real handlers, with deferred replies so the old candidate finishes last.
test('reference lookup is opt-in, tied to the selected candidate and reset on every plan', async () => {
  const nodes = new Map(), pending = [];
  const get = id => {
    if (!nodes.has(id)) nodes.set(id, {dataset: {}, events: {}, addEventListener(name, fn) {
      assert.ok(!this.events[name]); this.events[name] = fn;
    }});
    return nodes.get(id);
  };
  const el = name => get(`recipe-reference-${name}`);
  const ctx = vm.createContext({document: {getElementById: get, addEventListener() {}},
    deferred: (url, opts) => new Promise((resolve, reject) => pending.push({url, opts, resolve, reject}))});
  for (const file of ['app.js', 'recipe-reference.js']) {
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../app/static', file), 'utf8'), ctx);
  }
  vm.runInContext('fetchJson = deferred; RecipeReference.init(); RecipeReference.init()', ctx);
  const ui = vm.runInContext('RecipeReference', ctx), search = el('search'), select = el('candidate');
  await search.events.click();
  const plan = {basis: 'wt', sweep: {vary: 'Sn'}, rows: [-1, 0].map(offset => ({offset, delta_pct: 2 * offset,
    components: [{element: 'Sn', at_pct: 20 + offset, mass_g: 2}, {element: 'Nb', at_pct: 80 - offset, mass_g: 8}]}))};
  ui.setPlan(plan);
  assert.equal(select.value, '0');
  assert.equal(pending.length, 0);

  const old = search.events.click();
  select.value = '-1'; select.events.change();
  assert.equal(pending.length, 1);
  assert.equal(el('status').textContent, '');
  const fresh = search.events.click();
  const {url, opts} = pending[1];
  assert.equal(url, '/api/dataset/builtin/composition-reference');
  assert.equal(opts.method, 'POST');
  assert.deepEqual(JSON.parse(opts.body).components, [{element: 'Sn', at_pct: 19}, {element: 'Nb', at_pct: 81}]);
  pending[1].resolve({system_count: 4, nearest_count: 2, distance_pp: 1e-9, min_tc_k: 0, max_tc_k: 7,
    samples: [{row: 2, formula: '<Nb>', tc_k: 0}, {row: 5, formula: 'Sn', tc_k: 7}]});
  await fresh;
  pending[0].resolve({system_count: 0});
  await old;
  assert.match(el('status').textContent, /4 条内置记录.*1e-9 原子百分点.*并列 2 条.*0–7 K/);
  assert.match(el('samples').innerHTML, /&lt;Nb&gt;<\/td><td>0</);

  ui.setPlan(plan); // Same object is still a new presentation of the plan.
  assert.equal(select.value, '0');
  assert.equal(el('samples').innerHTML, '');
  const empty = search.events.click();
  pending[2].resolve({system_count: 0}); await empty;
  assert.match(el('status').textContent, /完全相同.*不代表/);
  assert.equal(el('result').hidden, true);

  const late = search.events.click();
  ui.setPlan(null);
  pending[3].reject(Error('stale failure')); await late;
  assert.equal(el('status').textContent, '');
  assert.ok(search.disabled && select.disabled);
  await search.events.click();
  assert.equal(pending.length, 4);
});
