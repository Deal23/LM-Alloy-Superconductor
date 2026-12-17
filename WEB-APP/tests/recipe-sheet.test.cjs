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

test('curve columns cover selected specimens only; preserve manual Tc, a true zero, and an unresolved last measurement', () => {
  const plan = example(), reviews = new Map([[0, {masses_g: {In: 2.5, Ga: 7.5}, measured_tc_k: 7}]]);
  const r = {source: '本地文件：冷却.csv', min: 6, max: 8, tc50: null};
  const curves = new Map([[0, [{...r, tc50: 5}, r]], [1, [{...r, tc50: 0}]]]);
  const rows = readTable(sheet.toCsv(plan, [-1, 0, 1], null, reviews, curves));
  assert.deepEqual(rows.map(row => row['R-T曲线次数']), ['0', '2', '1']);
  assert.deepEqual(rows.map(row => row['最近曲线_Tc50_K']), ['', '', '0']);
  assert.deepEqual(rows.map(row => row['实测_Tc_K']), ['', '7', '']);
  assert.equal(rows[1]['最近曲线_参考下限_K'], '6'); assert.equal(rows[2]['最近曲线_来源'], r.source);
  assert.equal(sheet.toCsv(plan, [-1], null, reviews, curves), sheet.toCsv(plan, [-1]));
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

function stockExample(basis = 'wt') {
  const elements = ['Ga', 'In', 'Sn'], weights = {Ga: 69.723, In: 114.818, Sn: 118.71};
  // A 1:1 atomic alloy has the same mass fractions as GaIn, NOT a 50:50 wt.% stock.
  const ga = basis === 'wt' ? 0.75 : weights.Ga / (weights.Ga + weights.In);
  const percentGa = basis === 'wt' ? 75 : 50;
  const stock = {basis, mass_g: 8, policy: basis === 'wt' ? 'minimum' : 'outside', wt_fractions: {Ga: ga, In: 1 - ga},
    ...(basis === 'formula' ? {formula: 'GaIn'} : {components: [{element: 'Ga', percent: percentGa}, {element: 'In', percent: 100 - percentGa}]})};
  const row = (offset, additions) => {
    const parts = elements.map((element, i) => {
      const stock_g = 8 * (stock.wt_fractions[element] ?? 0), add_g = additions[i];
      return {element, stock_g, add_g, mass_g: stock_g + add_g};
    });
    const sample_mass_g = 8 + additions.reduce((s, g) => s + g, 0), mol = parts.reduce((s, c) => s + c.mass_g / weights[c.element], 0);
    for (const c of parts) {
      c.wt_pct = 100 * c.mass_g / sample_mass_g;
      c.at_pct = 100 * (c.mass_g / weights[c.element]) / mol;
    }
    return {offset, delta_pct: 2 * offset, sample_mass_g, predicted_tc_k: null, components: parts.reverse()};
  };
  return {elements, basis: 'wt', fixed_stock: stock, fixed_component: null, sample_mass_g: null, molar_masses_g_mol: weights, model: null,
    sweep: basis === 'wt' ? {vary: 'Ga', balance: 'Sn', each_side: 1, step: 2} : null,
    rows: [row(0, [0, 0, 2]), ...(basis === 'wt' ? [row(1, [0.2, 0, 1.8])] : [])]};
}
const stockRecord = () => ({stock_mass_g: 7.8, masses_g: {Ga: 0, In: 0, Sn: 2.2}});
const ratios = amounts => Object.entries(amounts).map(([element, ratio]) => ({element, ratio}));
function ratioPlan() {
  const plan = stockExample();
  Object.assign(plan.fixed_stock, {basis: 'mass_ratio', components: ratios({Ga: 3, In: 1})});
  return plan;
}

// Git normalizes the shipped CSV fixtures to LF; the downloadable bytes always use BOM + CRLF.
const csvFixture = name => fs.readFileSync(path.join(__dirname, '..', name), 'utf8').replace(/\r?\n/g, '\r\n');
test('the shipped legacy blank and reviewed sheets are still byte-identical at export', () => {
  const plan = example(), row = plan.rows[1];
  plan.sweep = null; plan.rows = [row];
  const atomicPct = (parts, weights) => {
    const mol = parts.reduce((s, c) => s + c.wt_pct / weights[c.element], 0);
    for (const c of parts) c.at_pct = (c.wt_pct / weights[c.element]) / mol * 100;
  };
  atomicPct(row.components, plan.molar_masses_g_mol);
  const reviews = new Map([[0, {masses_g: {Ga: 7.45, In: 2.55}, experiment_id: 'DEMO-Ga-In', note: '合成称量演示；并非实验记录。'}]]);
  assert.equal(sheet.toCsv(plan, [0], null, reviews), csvFixture('app/static/examples/ga-in-weigh-demo.csv'));
  const paper = example(); paper.elements.push('Sn'); paper.molar_masses_g_mol.Sn = 118.71;
  for (const r of paper.rows) {
    r.components = [67 - r.delta_pct, 20.5 + r.delta_pct, 12.5].map((wt_pct, i) => ({element: paper.elements[i], wt_pct, mass_g: wt_pct / 10}));
    atomicPct(r.components, paper.molar_masses_g_mol);
  }
  assert.equal(sheet.toCsv(paper, [-1, 0, 1], 'paper-ga-in-sn'), csvFixture('docs/ga-in-sn-weighing.csv'));
});

test('reviewed fixed-element and legacy wt/at/formula stock sheets retain their pre-ratio bytes', () => {
  // Byte goldens from before the new target column (including BOM, quoting, field order and CRLF).
  const digest = (plan, record) => require('node:crypto').createHash('sha256')
    .update(sheet.toCsv(plan, [0], null, new Map([[0, record]]))).digest('hex');
  const fixed = example(); fixed.fixed_component = {element: 'In', mass_g: 2.5};
  fixed.sample_mass_g = fixed.sweep = null; fixed.rows = [fixed.rows[1]];
  assert.equal(digest(fixed, {masses_g: {In: 2.5, Ga: 7.5}, experiment_id: 'DEMO-Fixed'}), '36c574c8607be2a1d5031738f0f50de2677a5cf95174ffc6793a88358769eabf');
  for (const [basis, expected] of Object.entries({wt: '6b088a423583452b1c1a5869f99e712691a0ede15efdf6ba538f39fca581d258',
    at: '216466ce90436c99cf5bfb9aa8abc233338fd6c4790479e9a1455f26a6a4be62', formula: '21b45ebcc1373407ee1a17b37cf4614e0be4a49a114777f200d365d1a94fb36f'})) {
    const plan = stockExample(basis); plan.sweep = null; plan.rows = [plan.rows[0]];
    if (basis !== 'wt') plan.basis = 'at';
    if (basis === 'formula') plan.target_formula = 'GaInSn';
    assert.equal(digest(plan, {...stockRecord(), experiment_id: 'DEMO-Stock', note: '合成称量演示；并非实验记录。'}), expected, basis);
  }
});

test('formula targets retain their own CSV column, distinct from the compound used on the balance', () => {
  const plan = stockExample('formula'); plan.target_formula = 'GaInSn';
  const [r] = readTable(sheet.toCsv(plan, [0]));
  assert.equal(r['固定原料定义'], 'GaIn'); assert.equal(r['目标化学式'], 'GaInSn');
  delete plan.target_formula;
  assert.ok(!('目标化学式' in readTable(sheet.toCsv(plan, [0]))[0]));
});

test('the published mass-ratio example is an actual reviewed export with the original parts and no invented Tc', () => {
  const plan = ratioPlan(); plan.sweep = null; plan.rows = [plan.rows[0]];
  plan.target_mass_ratio = ratios({Ga: 60, In: 20, Sn: 20});
  const review = {...stockRecord(), experiment_id: 'DEMO-Stock', note: '合成称量演示；并非实验记录。'};
  const csv = sheet.toCsv(plan, [0], null, new Map([[0, review]])), [r] = readTable(csv);
  assert.deepEqual([r['固定原料基准'], r['固定原料定义'], r['输入基准'], r['目标质量比']], ['质量比', 'Ga:In=3:1', '质量比', 'Ga:In:Sn=60:20:20']);
  assert.deepEqual([r['固定原料_实际称量_g'], r['Sn_实际纯料补加_g'], r['实际总质量_g']], ['7.8', '2.2', '10']);
  assert.deepEqual([r['Ga_实际元素当量_g'], r['In_实际元素当量_g'], r['Sn_实际元素当量_g']], ['5.85', '1.95', '2.2']);
  assert.deepEqual([r['实测_Tc_K'], r['预测_Tc_K'], r['相对基准预测温差_K']], ['', '', '']);
  assert.equal(csv, csvFixture('app/static/examples/ga-in-stock-demo.csv'));
});

test('pasted ratio definitions round-trip in their original order; only the baseline carries the ratio target', () => {
  const plan = ratioPlan();
  plan.fixed_stock.components = ratios({In: 1.25, Ga: 3.75});
  plan.target_mass_ratio = ratios({Sn: 2.5, Ga: 7.5, In: 2.5});
  const csv = sheet.toCsv(plan, [0, 1]), [base, shifted] = readTable(csv);
  assert.deepEqual([base['固定原料定义'], base['目标质量比']], ['In:Ga=1.25:3.75', 'Sn:Ga:In=2.5:7.5:2.5']);
  assert.deepEqual([shifted['固定原料定义'], shifted['目标质量比'], shifted['输入基准']], [base['固定原料定义'], '', '质量比']);
  assert.deepEqual(readTable(sheet.toCsv(plan, [1])), [shifted]);
  const paste = text => {
    const [symbols, values] = text.split('=').map(side => side.split(':'));
    assert.equal(symbols.length, values.length);
    return symbols.map((element, i) => ({element, ratio: Number(values[i])}));
  };
  assert.deepEqual(paste(base['固定原料定义']), plan.fixed_stock.components);
  assert.deepEqual(paste(base['目标质量比']), plan.target_mass_ratio);
  plan.fixed_stock.components = paste(base['固定原料定义']); plan.target_mass_ratio = paste(base['目标质量比']);
  assert.equal(sheet.toCsv(plan, [0, 1]), csv);
});

test('target and stock bases are independent, and actual weighings use the frozen fractions, not the raw definition', () => {
  const plan = ratioPlan(); plan.basis = 'at';
  const [manual] = readTable(sheet.toCsv(plan, [0]));
  assert.equal(manual['固定原料基准'], '质量比'); assert.equal(manual['输入基准'], 'at.%');
  assert.ok(!('目标质量比' in manual) && !('目标化学式' in manual));
  // A small tolerated difference is enough to distinguish reading the frozen fractions from recomputing them.
  const fractions = plan.fixed_stock.wt_fractions = {Ga: 0.75 + 1e-14, In: 0.25 - 1e-14, Sn: 0};
  const actual = sheet.actualComposition(plan, stockRecord());
  assert.equal(actual.parts.get('Ga').stock_g, 7.8 * fractions.Ga);
  assert.notEqual(actual.parts.get('Ga').stock_g, 7.8 * 0.75);

  const compound = stockExample('formula'), parts = compound.rows[0].components;
  compound.target_mass_ratio = parts.map(({element, mass_g}) => ({element, ratio: mass_g}));
  const [r] = readTable(sheet.toCsv(compound, [0]));
  assert.deepEqual([r['固定原料基准'], r['固定原料定义'], r['输入基准'], r['目标质量比']], ['化学式', 'GaIn', '质量比', sheet.ratioText(compound.target_mass_ratio)]);
  const total = example(); total.target_mass_ratio = ratios({Ga: 3, In: 1});
  const [noStock] = readTable(sheet.toCsv(total, [0]));
  assert.equal(noStock['目标质量比'], 'Ga:In=3:1'); assert.ok(!('固定原料定义' in noStock));
});

test('stock CSV distinguishes physical stock and pure additions from total elemental equivalents, predictions and measurements', () => {
  const plan = stockExample(), record = {...stockRecord(), experiment_id: '  =ID("a",2)', measured_tc_k: 0, note: '@synthetic'};
  plan.model = {key: 'model', name: '=name'}; plan.rows.forEach((r, i) => { r.predicted_tc_k = 4 + i; });
  const reviews = new Map([[0, record]]), [r, blank] = readTable(sheet.toCsv(plan, [1, 0], 42, reviews));
  assert.deepEqual([r['计划内样号'], blank['计划内样号']], ['S01', 'S02']);
  assert.deepEqual([r['固定原料基准'], r['固定原料定义'], r['补加策略'], r['定量方式'], r['起点CSV行号']], ['wt.%', 'Ga:75, In:25', 'minimum', '固定原料质量', '42']);
  assert.deepEqual([r['每份目标质量_g'], r['实际总质量_g'], r['固定原料_计划称量_g'], r['固定原料_实际称量_g']], ['10', '10', '8', '7.8']);
  const fields = (suffix, specimen = r) => plan.elements.map(e => specimen[`${e}_${suffix}`]);
  assert.deepEqual(fields('计划纯料补加_g'), ['0', '0', '2']); assert.deepEqual(fields('实际纯料补加_g'), ['0', '0', '2.2']);
  assert.deepEqual(fields('目标元素当量_g'), ['6', '2', '2']); assert.deepEqual(fields('实际元素当量_g'), ['5.85', '1.95', '2.2']);
  assert.deepEqual(fields('目标_wt_pct'), ['60', '20', '20']); assert.deepEqual(fields('实际_wt_pct'), ['58.5', '19.5', '22']);
  const mol = [5.85 / 69.723, 1.95 / 114.818, 2.2 / 118.71], molSum = mol.reduce((a, b) => a + b);
  fields('实际_at_pct').forEach((v, i) => assert.ok(Math.abs(Number(v) - 100 * mol[i] / molSum) < 1e-9));
  assert.deepEqual([r['实验编号'], r['模型名称'], r['备注'], r['预测_Tc_K'], r['相对基准预测温差_K'], r['实测_Tc_K']], ["'  =ID(\"a\",2)", "'=name", "'@synthetic", '4', '0', '0']);
  assert.ok(!('Ga_实际称量_g' in r) && !('固定元素' in r));
  assert.deepEqual(fields('计划纯料补加_g', blank), ['0.2', '0', '1.8']);
  for (const [key, val] of Object.entries(blank)) if (/实际|实测|实验编号|备注/.test(key)) assert.equal(val, '', key);
  assert.deepEqual([blank['预测_Tc_K'], blank['相对基准预测温差_K']], ['5', '1']);
  // Even an invalid unselected record does not leak into or prevent the other specimen's blank worksheet.
  assert.equal(sheet.toCsv(plan, [1], null, new Map([[0, {}]])), sheet.toCsv(plan, [1]));
  assert.deepEqual(readTable(sheet.toCsv(plan, [1], 42, reviews)), [blank]);
});

test('formula and at.% stocks export their original definition, but actual equivalents use their frozen MASS fractions', () => {
  for (const basis of ['formula', 'at']) {
    const plan = stockExample(basis); plan.basis = 'at';
    plan.fixed_stock.wt_fractions.Sn = 0; // Both an absent key and an explicit zero mean outside the stock.
    const record = {stock_mass_g: 4, masses_g: {Ga: 0.5, In: 0, Sn: 0}}; // Record even an unplanned top-up honestly.
    const [r] = readTable(sheet.toCsv(plan, [0], null, new Map([[0, record]])));
    assert.deepEqual([r['固定原料基准'], r['固定原料定义'], r['补加策略'], r['输入基准']], [basis === 'formula' ? '化学式' : 'at.%', basis === 'formula' ? 'GaIn' : 'Ga:50, In:50', 'outside', 'at.%']);
    assert.equal(r['实际总质量_g'], '4.5'); assert.equal(r['Ga_计划纯料补加_g'], '0'); assert.equal(r['Ga_实际纯料补加_g'], '0.5');
    const expected = 4 * 69.723 / (69.723 + 114.818) + 0.5;
    assert.ok(Math.abs(Number(r['Ga_实际元素当量_g']) - expected) < 1e-10);
    assert.ok(Math.abs(Number(r['Ga_实际_wt_pct']) - 100 * expected / 4.5) < 1e-9);
    assert.deepEqual([r['Sn_实际元素当量_g'], r['Sn_实际_at_pct'], r['预测_Tc_K'], r['实测_Tc_K']], ['0', '0', '', '']);
  }
});

test('stock and every pure addition are explicit finite measurements; a zero stock or a zero addition is valid', () => {
  const plan = stockExample(), actual = r => sheet.actualComposition(plan, r), masses_g = {Ga: 0, In: 0, Sn: 1};
  for (const bad of [undefined, '', '0', null, false, -1, NaN, Infinity]) {
    assert.throws(() => actual({stock_mass_g: bad, masses_g}), /原料.*非负/);
    assert.throws(() => actual({stock_mass_g: 8, masses_g: {...masses_g, In: bad}}), /In.*补加/);
  }
  assert.throws(() => actual({stock_mass_g: 8, masses_g: {...masses_g, Zn: 1}}), /配方以外/);
  const zeroStock = {stock_mass_g: 0, masses_g}, a = actual(zeroStock);
  assert.equal(a.total_g, 1); assert.equal(a.parts.get('Sn').mass_g, 1); assert.equal(a.parts.get('Ga').wt_pct, 0);
  const [r] = readTable(sheet.toCsv(plan, [0], null, new Map([[0, zeroStock]])));
  assert.deepEqual([r['固定原料_实际称量_g'], r['Sn_实际_at_pct'], r['Ga_实际纯料补加_g']], ['0', '100', '0']);
  assert.throws(() => actual({stock_mass_g: 0, masses_g: {...masses_g, Sn: 0}}), /总质量/);
  delete plan.molar_masses_g_mol.Ga;
  assert.throws(() => actual(zeroStock), /Ga.*原子量/);
});

test('extreme stock weighings either conserve the split or report a precision / range error, never a false zero or Infinity', () => {
  const plan = stockExample(), run = (stock_mass_g, Sn = 0) => sheet.actualComposition(plan, {stock_mass_g, masses_g: {Ga: 0, In: 0, Sn}});
  const tiny = Number.MIN_VALUE, large = Number.MAX_VALUE;
  assert.throws(() => run(large, large), /总质量/);
  for (const g of [tiny, 2 * tiny, 3 * tiny]) assert.throws(() => run(g), /精度/); // Even a nonzero but mispartitioned subnormal split is not valid.
  const exact = run(4 * tiny); assert.equal(exact.total_g, 4 * tiny); assert.equal(exact.parts.get('Ga').wt_pct, 75); assert.equal(exact.parts.get('In').mass_g, tiny);
  const huge = run(large); assert.equal(huge.total_g, large); assert.ok(Math.abs(huge.parts.get('Ga').wt_pct - 75) < 1e-10);
  assert.ok(Number.isFinite(huge.parts.get('Ga').at_pct));
  assert.throws(() => run(large, tiny), /总质量/); // No headroom even if binary64 rounds the sum back down to MAX_VALUE.
  assert.throws(() => run(large / 2, tiny), /Sn.*精度/);
  const trace = run(100, tiny).parts.get('Sn'); assert.equal(trace.wt_pct, tiny); assert.ok(trace.at_pct > 0);
  // A rounded-up wt.% must not manufacture a representable at.% for this smaller atomic share.
  assert.throws(() => sheet.actualComposition(plan, {stock_mass_g: 0, masses_g: {Ga: 180, In: 0, Sn: tiny}}), /Sn.*精度/);
});

test('shared ratio checks normalize finite decimal mass parts without overflow, including parts that do not sum to 100', () => {
  for (const [ga, indium] of [[3, 1], [300, 100], [1.5e308, 5e307], [3.3e-322, 1.1e-322]]) {
    const parts = ratios({Ga: ga, In: indium});
    assert.equal(sheet.ratiosMatch(parts, {In: 0.25, Ga: 0.75, Sn: 0}), true);
    assert.equal(sheet.ratiosMatch(parts, {In: 25, Ga: 75}, 100), true);
    assert.equal(sheet.ratioText(parts), `Ga:In=${ga}:${indium}`);
  }
  const sameParts = ratios({Ga: 1, In: 1});
  assert.equal(sheet.ratiosMatch(sameParts, {Ga: 0.5, In: 0.5}), true);
  assert.equal(sheet.ratiosMatch(sameParts, stockExample('at').fixed_stock.wt_fractions), false); // Same atom counts, different mass shares.
  for (const size of [1, 6, 7]) {
    const parts = ['Al', 'Ti', 'Nb', 'Sn', 'Ga', 'In', 'Fe'].slice(0, size).map(element => ({element, ratio: Number.MAX_VALUE}));
    assert.equal(sheet.ratiosMatch(parts, Object.fromEntries(parts.map(p => [p.element, 1 / size]))), size === 6);
  }
  // A positively representable wt.% need not be representable as a fraction first.
  const trace = ratios({Ga: 1e308, Sn: 4.9406564584124654e-18});
  assert.equal(sheet.ratiosMatch(trace, {Ga: 100, Sn: Number.MIN_VALUE}, 100), true);
  assert.equal(sheet.ratiosMatch(trace, {Ga: 1, Sn: Number.MIN_VALUE}), false);
  assert.equal(sheet.ratiosMatch(trace, {Ga: 100, Sn: 0}, 100), false);
});

test('invalid or ambiguous ratio definitions cannot silently produce plausible reviewed sheets', () => {
  const valid = ratios({Ga: 3, In: 1}), wt = {Ga: 0.75, In: 0.25};
  for (const bad of [null, {}, [], valid.slice(0, 1), [valid[0], valid[0]], [null, valid[1]],
    [valid[0], {element: 'In', percent: 1}], ...[0, -1, NaN, Infinity, '1', true].map(v => ratios({Ga: 3, In: v}))]) {
    assert.equal(sheet.ratiosMatch(bad, wt), false);
  }
  for (const output of [null, [], {Ga: 0.75}, {...wt, Sn: 1e-50}, {...wt, Ga: NaN}, {...wt, In: '0.25'},
    {Ga: 0.25, In: 0.75}, stockExample('at').fixed_stock.wt_fractions]) assert.equal(sheet.ratiosMatch(valid, output), false);
  for (const n of [0, -1, Infinity, NaN, '1']) assert.equal(sheet.ratiosMatch(valid, wt, n), false);
  const plan = ratioPlan(); plan.fixed_stock.components = ratios({Ga: 1, In: 1});
  assert.throws(() => sheet.actualComposition(plan, stockRecord()), /固定原料.*质量比/);
  assert.throws(() => sheet.toCsv(plan, [0]), /固定原料.*质量比/);
  plan.fixed_stock.components = valid; plan.target_mass_ratio = ratios({Ga: 3, In: 1});
  assert.throws(() => sheet.toCsv(plan, [1]), /目标质量比/); // A target needs every element, even when exporting only an offset.
  plan.target_mass_ratio = ratios({Ga: 1, In: 1, Sn: 1});
  assert.throws(() => sheet.toCsv(plan, [0]), /目标质量比/); // Not the normalized baseline.
  plan.target_mass_ratio = ratios({Ga: 3, In: 1, Sn: 1}); plan.target_formula = 'Ga3InSn';
  assert.throws(() => sheet.toCsv(plan, [0]), /目标质量比/);
});

test('a stock worksheet refuses incomplete definitions and inconsistent physical vs elemental mass columns', () => {
  for (const damage of [p => { delete p.fixed_stock.wt_fractions; }, p => { p.fixed_stock.wt_fractions.In = 25; },
    p => { p.fixed_stock.wt_fractions.Zn = 0.25; }, p => { delete p.fixed_stock.components; }, p => { p.fixed_stock.components.pop(); },
    p => { p.fixed_stock.components[0] = p.fixed_stock.components[1]; }, p => { p.fixed_stock.policy = 'bad'; },
    p => { p.fixed_component = {element: 'Ga', mass_g: 6}; }, p => { p.rows[0].sample_mass_g = 18; },
    p => { delete p.rows[0].components[0].add_g; }, p => { p.rows[0].components[0].stock_g = -1; }, p => { p.rows[0].components[0].mass_g += 1; }]) {
    const plan = stockExample(); damage(plan); assert.throws(() => sheet.toCsv(plan, [0]), /原料/);
  }
});
