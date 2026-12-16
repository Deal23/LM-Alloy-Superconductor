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
  return {basis: 'wt', elements: ['Ga', 'In'], molar_masses_g_mol: {In: 114.818, Ga: 69.723}, sample_mass_g: 10, model: null,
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
  assert.equal('实际总质量_g' in first, false); // No reviewed rows: keep the original blank worksheet schema.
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

test('reviewed exports keep original targets, use the frozen masses and escape optional text including the Tc criterion', () => {
  const plan = example(), record = {masses_g: {In: 3, Ga: 6}, experiment_id: '  =E("1",2)', measured_tc_k: 0, note: '@50% Rn'};
  const reviews = new Map([[1, record]]);
  plan.model = {key: 'A', name: 'fixture'}; plan.rows.forEach(r => { r.predicted_tc_k = 6; });
  const [blank, r] = readTable(sheet.toCsv(plan, [1, -1], null, reviews));
  assert.deepEqual([blank['计划内样号'], r['计划内样号']], ['S01', 'S03']);
  assert.deepEqual([r['实验编号'], r['备注'], r['实测_Tc_K'], r['预测_Tc_K']], ["'  =E(\"1\",2)", "'@50% Rn", '0', '6']);
  assert.deepEqual([r['每份目标质量_g'], r['Ga_计划称量_g'], r['Ga_wt_pct'], r['Ga_at_pct']], ['10', '7.3', '73', '82']);
  assert.deepEqual([r['实际总质量_g'], r['Ga_实际称量_g'], r['In_实际称量_g']], ['9', '6', '3']);
  assert.ok(Math.abs(Number(r['Ga_实际_wt_pct']) - 100 * 6 / 9) < 1e-9);
  const molGa = 6 / 69.723, molIn = 3 / 114.818;
  assert.ok(Math.abs(Number(r['Ga_实际_at_pct']) - 100 * molGa / (molGa + molIn)) < 1e-9);
  for (const key of ['实测_Tc_K', '实验编号', '备注', '实际总质量_g', 'Ga_实际称量_g', 'In_实际_wt_pct', 'In_实际_at_pct']) assert.equal(blank[key], '');
  assert.equal(sheet.toCsv(plan, [-1], null, reviews), sheet.toCsv(plan, [-1])); // Only selected reviews affect the schema.
});

test('missing values never turn into zeros; a zero individual mass, but not a zero total, can be saved', () => {
  const plan = example(), actual = r => sheet.actualComposition(plan, r);
  for (const bad of [undefined, '', '0', null, false, -1, NaN, Infinity]) {
    assert.throws(() => actual({masses_g: {Ga: 1, In: bad}}), /In/);
    assert.throws(() => sheet.toCsv(plan, [0], null, new Map([[0, {masses_g: {Ga: 1, In: bad}}]])), /In/);
  }
  const masses_g = {Ga: 0, In: 1};
  const result = actual({masses_g});
  assert.equal(result.measured_tc_k, null); assert.equal(result.total_g, 1);
  assert.deepEqual([result.parts.get('Ga').wt_pct, result.parts.get('Ga').at_pct, result.parts.get('In').at_pct], [0, 0, 100]);
  for (const bad of [NaN, Infinity, -0.1, '', '3']) assert.throws(() => actual({masses_g, measured_tc_k: bad}), /实测 Tc/);
  assert.throws(() => actual({masses_g, experiment_id: 'x'.repeat(81)}), /编号/);
  assert.throws(() => actual({masses_g, note: 'x'.repeat(161)}), /备注/);
  for (const g of [0, Number.MAX_VALUE]) assert.throws(() => actual({masses_g: {Ga: g, In: g}}), /总质量/);
  const subnormal = actual({masses_g: {Ga: Number.MIN_VALUE, In: Number.MIN_VALUE}});
  assert.equal(subnormal.parts.get('Ga').wt_pct, 50); assert.ok(subnormal.parts.get('Ga').at_pct > 50);
  const [large] = readTable(sheet.toCsv(plan, [0], null, new Map([[0, {masses_g: {Ga: Number.MAX_VALUE, In: 0}, measured_tc_k: Number.MAX_VALUE}]])));
  assert.ok(Number.isFinite(Number(large['实测_Tc_K']))); assert.equal(large['Ga_实际_at_pct'], '100');
  delete plan.molar_masses_g_mol.In;
  assert.throws(() => actual({masses_g}), /In.*原子量/); // Never infer atomic weights from (possibly zero) target fractions.
});

test('stale selections or incomplete mass data cannot produce a plausible sheet', () => {
  const plan = example();
  assert.throws(() => sheet.toCsv(plan, []), /选择/);
  assert.throws(() => sheet.toCsv(plan, [2]), /选择/);
  plan.rows[1].components.pop();
  assert.throws(() => sheet.toCsv(plan, [0]), /不完整/);
});
