const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const ctx = vm.createContext({document: {addEventListener() {}}});
for (const name of ['app.js', 'recipe-sheet.js']) {
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../app/static', name), 'utf8'), ctx);
}
const sheet = vm.runInContext('RecipeSheet', ctx);
function example() {
  return {basis: 'wt', elements: ['Ga', 'In'], sample_mass_g: 10, model: null,
    sweep: {vary:'In', balance:'Ga', step:2, each_side:1}, rows: [-1, 0, 1].map(offset => ({
      offset, delta_pct: offset * 2, predicted_tc_k: null, sample_mass_g: 10,
      components: [{element:'In', wt_pct:25 + 2 * offset, at_pct:17 + offset, mass_g:2.5 + 0.2 * offset},
        {element:'Ga', wt_pct:75 - 2 * offset, at_pct:83 - offset, mass_g:7.5 - 0.2 * offset}],
    }))};
}
function readTable(csv) {
  assert.ok(csv.startsWith('\uFEFF'));
  const split = line => [...line.matchAll(/(?:^|,)(?:"((?:[^"]|"")*)"|([^",]+))/g)].map(m => (m[1] ?? m[2]).replace(/""/g, '"'));
  const [head, ...rows] = csv.slice(1).trimEnd().split('\r\n').map(split);
  return rows.map(row => { assert.equal(row.length, head.length); return Object.fromEntries(head.map((h, i) => [h, row[i]])); });
}

test('weighing sheet exports only selected specimens, in plan order, with stable IDs and writable measurement cells', () => {
  const plan = example();
  const [first, last] = readTable(sheet.toCsv(plan, [1, -1], 42));
  assert.equal(first['计划内样号'], 'S01');
  assert.equal(last['计划内样号'], 'S03');
  assert.equal(first['Ga_计划称量_g'], '7.7'); // lookup by element, not array index
  assert.equal(last['In_计划称量_g'], '2.7');
  assert.equal(first['偏移_百分点'], '-2');
  assert.equal(first['变化元素'], 'In');
  assert.equal(first['补偿元素'], 'Ga');
  assert.equal(first['每份目标质量_g'], '10');
  assert.equal(first['定量方式'], '固定总质量');
  assert.equal(first['固定元素'], '');
  assert.equal(first['每份固定元素质量_g'], '');
  assert.equal(first['输入基准'], 'wt.%');
  assert.equal(first['起点CSV行号'], '42');
  assert.match(first['起点参考文件'], /superconductors\.csv/);
  for (const name of ['实验编号','Ga_实际称量_g','实测_Tc_K','预测_Tc_K','相对基准预测温差_K','模型键']) assert.equal(first[name], '');
});

test('a fixed-element sheet exports the mass constraint and each selected specimen’s own total', () => {
  const plan = example();
  plan.sample_mass_g = null;
  plan.fixed_component = {element: 'In', mass_g: 2.5};
  for (const row of plan.rows) {
    const [indium, gallium] = row.components;
    indium.mass_g = 2.5;
    row.sample_mass_g = 2.5 / (indium.wt_pct / 100);
    gallium.mass_g = row.sample_mass_g - 2.5;
  }
  const rows = readTable(sheet.toCsv(plan, [-1, 1]));
  assert.deepEqual(rows.map(r => r['计划内样号']), ['S01', 'S03']);
  assert.notEqual(rows[0]['每份目标质量_g'], rows[1]['每份目标质量_g']);
  for (const row of rows) {
    assert.equal(row['定量方式'], '固定元素质量');
    assert.equal(row['固定元素'], 'In');
    assert.equal(row['每份固定元素质量_g'], '2.5');
    assert.equal(row['In_计划称量_g'], '2.5');
    assert.equal(row['In_实际称量_g'], '');
    assert.ok(Math.abs(Number(row['每份目标质量_g']) - Number(row['Ga_计划称量_g']) - 2.5) < 1e-9);
  }
  plan.rows[0].sample_mass_g = null;
  assert.throws(() => sheet.toCsv(plan, [-1]), /质量/);
});

test('a real zero prediction is kept, delta uses the same model baseline, and model labels stay text', () => {
  const plan = example();
  plan.model = {key:'ET_fixture', name:'  =test("one",2)'};
  plan.rows.forEach((r,i) => { r.predicted_tc_k = 2 - i; });
  const [r] = readTable(sheet.toCsv(plan, [1], 'paper-ga-in-sn'));
  assert.equal(r['预测_Tc_K'], '0');
  assert.equal(r['相对基准预测温差_K'], '-1');
  assert.equal(r['模型键'], 'ET_fixture');
  assert.equal(r['模型名称'], "'  =test(\"one\",2)");
  assert.equal(r['实测_Tc_K'], '');
  assert.match(r['起点参考文件'], /alloy_prediction\.csv$/);
  assert.equal(r['起点CSV行号'], '2');
});

test('stale selections or incomplete mass data cannot produce a plausible sheet', () => {
  const plan = example();
  assert.throws(() => sheet.toCsv(plan, []), /选择/);
  assert.throws(() => sheet.toCsv(plan, [2]), /选择/);
  plan.rows[1].components.pop();
  assert.throws(() => sheet.toCsv(plan, [0]), /不完整/);
});
