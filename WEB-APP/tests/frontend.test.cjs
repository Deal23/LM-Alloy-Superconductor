const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function createContext() {
  const elements = new Map();
  const document = {
    addEventListener() {},
    querySelectorAll() { return []; },
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, {
        innerHTML: '', textContent: '', hidden: true, style: {},
        addEventListener() {},
      });
      return elements.get(id);
    },
  };
  const context = vm.createContext({ document, console, setTimeout, clearTimeout });
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../app/static/app.js'), 'utf8'), context);
  return { run: code => vm.runInContext(code, context), elements };
}

test('metrics retain integer zeros and handle unavailable values', () => {
  const { run } = createContext();
  assert.equal(run('formatMetric(120, 0)'), '120');
  assert.equal(run('formatMetric(0, 0)'), '0');
  assert.equal(run('formatMetric(1.230)'), '1.23');
  assert.equal(run('formatMetric(null)'), '-');
  assert.equal(run('formatMetric(Infinity)'), '-');
});

test('cold model menus keep the ET default without loading it and prioritise an active selection', async () => {
  const {run} = createContext();
  run(`let picks = [], endpoints = [], options = ['A', 'ET', 'ET_web'].map(key => ({key}));
    fetchJson = async url => { endpoints.push(url); return {options}; };
    loadModelOptions = (_id, key) => picks.push(key);
    for (const id of ['btn-predict', 'btn-batch-predict']) $(id).getAttribute = () => null;`);
  for (const [setup, key] of [['', 'ET_web'], ['state.model = {key:"A"}', 'A'], ['state.model = {}; options.pop()', 'ET']]) {
    run(`${setup}; picks = []; endpoints = [];`);
    await run('refreshAllModelSelects()');
    assert.deepEqual(Array.from(run('picks')), Array(5).fill(key));
    assert.deepEqual(Array.from(run('endpoints')), ['/api/model_options']);
  }
});

test('custom training offers a composition holdout by default and an explicit, slower opt-in comparison', () => {
  const html = fs.readFileSync(path.join(__dirname, '../app/templates/index.html'), 'utf8');
  const select = html.match(/<select id="train-validation-mode"[^>]*>[\s\S]*?<\/select>/)[0];
  assert.match(select, /value="composition" selected>按配方分组留出/);
  assert.match(select, /value="row">按行随机留出/);
  assert.doesNotMatch(html.match(/<input[^>]*id="train-auto-tune"[^>]*>/)[0], /\bchecked\b/);
  assert.match(html, /自动比较树参数（更耗时）/);
  const help = html.match(/{% call help\('训练说明'\) %}([\s\S]*?){% endcall %}/)[1];
  for (const id of ['train-validation-hint', 'train-tuning-hint']) assert.ok(help.includes(`id="${id}"`));
  assert.match(help, /只在训练集内按配方做 3 折比较[^<]*48 棵[^<]*少于 6 组/);
  const advanced = html.match(/<details[^>]*id="train-tree-options"[^>]*>[\s\S]*?<\/details>/)[0];
  assert.doesNotMatch(advanced.split('>')[0], /\bopen\b/);
  for (const id of ['train-estimators', 'train-max-depth', 'train-min-split', 'train-min-leaf']) assert.ok(advanced.includes(`id="${id}"`));
  const home = fs.readFileSync(path.join(__dirname, '../app/templates/workspace_home.html'), 'utf8');
  assert.match(home, /<details[^>]*><summary>默认训练设置[\s\S]*?不自动比较树参数/);
  assert.doesNotMatch(home, /id="train-validation-mode"|id="train-auto-tune"/);
  assert.match(home, /id="dash-formula" list="formula-examples"/);
  assert.match(html, /id="predict-input" list="formula-examples"/);
  const examples = html.match(/<datalist id="formula-examples">[\s\S]*?<\/datalist>/)[0];
  for (const formula of ['Nb3Sn', 'MgB2', 'Ga0.8In0.2V3', 'Ba0.5In0.5']) assert.ok(examples.includes(`value="${formula}"`));
});

test('quick, single and batch inputs distinguish atomic formulas from explicit mass ratios', () => {
  const template = name => fs.readFileSync(path.join(__dirname, '../app/templates', name), 'utf8');
  const html = template('index.html'), home = template('workspace_home.html');
  for (const [page, id] of [[home, 'dash-formula'], [html, 'predict-input']]) {
    const field = page.match(new RegExp(`<input[^>]+id="${id}"[^>]*>`))[0];
    assert.match(field, /list="formula-examples"/);
    const hintId = field.match(/aria-describedby="([^"]+)"/)[1];
    const hint = page.match(new RegExp(`<p[^>]+id="${hintId}"[^>]*>(.*?)</p>`))[1];
    assert.match(hint, /Ga3In.*原子比/); assert.match(hint, /Ga:In=3:1.*Ga:3, In:1.*质量比/);
  }
  const options = html.match(/<datalist id="formula-examples">[\s\S]*?<\/datalist>/)[0];
  for (const text of ['Ga3In', 'Ga:In=3:1', 'Ga:3, In:1']) assert.ok(options.includes(`value="${text}"`));
  assert.match(html, /<label for="batch-input">[^<]*质量比/);
  assert.match(html, /质量比独占一行[^<]*纯化学式行[^<]*逗号或分号/);
});

test('a hidden invalid tree parameter is revealed before submitting training', async () => {
  const {run, elements} = createContext();
  run(`const invalid = {focus() { this.focused = true; }, reportValidity() { this.reported = true; }};
    $('train-tree-options').querySelector = sel => sel === 'input:invalid' ? invalid : null;
    fetchJson = () => { throw Error('unexpected request'); };`);
  await run('handleTrain(false)');
  assert.equal(elements.get('train-tree-options').open, true);
  assert.equal(run('invalid.focused && invalid.reported'), true);
  assert.equal(elements.has('train-progress'), false);
});

test('quick and custom training send their own validation settings to the job endpoint', async () => {
  const {run, elements} = createContext();
  run(`const requests = [];
    $('dash-train-name').value = ' 首页 '; $('train-name').value = ' 自定义 ';
    $('train-tree-options').querySelector = () => null;
    $('train-algo').value = 'RF'; $('train-dataset').value = 'mydata'; $('train-estimators').value = '20';
    $('train-validation-mode').value = 'row'; $('train-auto-tune').checked = true;
    setTimeout = resolve => resolve(); setLoading = (btn, loading) => { btn.disabled = loading; };
    renderStatus = refreshStatus = refreshAllModelSelects = loadModels = toast = () => {};
    fetchJson = async (url, options) => {
      if (options) { requests.push({url, method: options.method, ...JSON.parse(options.body)}); return {job_id:'demo'}; }
      return {status:'completed', progress:100, result:{name:'测试', model_key:'demo',
        validation:{mode:requests.at(-1).validation_mode, overlap_groups:0}, metrics:{group_MAE:1.25}}};
    };`);
  await run('handleTrain(true)'); // Even with custom controls set to row + tune.
  assert.match(elements.get('dash-train-result').textContent, /按配方分组留出.*1\.25 K/);
  assert.equal(elements.get('dash-train-details').hidden, false);
  assert.equal(elements.get('dash-train-progress').hidden, true);
  await run('handleTrain(false)');
  assert.deepEqual(JSON.parse(run(`JSON.stringify(requests.map(r => [r.url, r.method, r.model_type, r.n_estimators,
    r.dataset_id, r.display_name, r.validation_mode, r.auto_tune]))`)), [
    ['/api/training_jobs', 'POST', 'ET', 300, null, '首页', 'composition', false],
    ['/api/training_jobs', 'POST', 'RF', 20, 'mydata', '自定义', 'row', true],
  ]);
});

test('chemical formula input accepts common separators without deduplicating', () => {
  const { run } = createContext();
  assert.equal(run('JSON.stringify(parseBatchInput("MgB2，YBa2Cu3O7;\\nMgB2；Ba0.5In0.5"))'),
    '["MgB2","YBa2Cu3O7","MgB2","Ba0.5In0.5"]');
  assert.equal(run('parseBatchInput(" , ;； ").length'), 0);
});

test('HTML escaping protects text and quoted attributes', () => {
  const { run } = createContext();
  assert.equal(run('escapeHtml(null)'), '');
  assert.equal(run('escapeHtml(`<img src="x" onerror=\'alert(1)\'>&`)'),
    '&lt;img src=&quot;x&quot; onerror=&#39;alert(1)&#39;&gt;&amp;');
});

test('CSV exports quote data and neutralize spreadsheet formulas', () => {
  const { run } = createContext();
  assert.equal(run('csvCell("MgB2")'), '"MgB2"');
  assert.equal(run('csvCell("=1+1")'), '"\'=1+1"');
  assert.equal(run('csvCell(`a,"b"`)'), '"a,""b"""');
});

test('batch view reports partial failures and escapes error content', () => {
  const { run, elements } = createContext();
  run(`renderBatchResults([
    { formula: 'MgB2', predicted_tc: 38.5, reliability: { level: '高', score: 80 } },
    { formula: '<bad>', error: '<img src=x onerror=alert(1)>' }
  ])`);
  const html = elements.get('batch-result').innerHTML;
  assert.match(html, /1<\/strong> 条成功 · 1 条失败/);
  assert.match(html, /38.5 K/);
  assert.match(html, /Top 1/);
  assert.match(html, /&lt;img/);
  assert.doesNotMatch(html, /<img/);
});

test('batch view handles an entirely invalid batch without a chart', () => {
  const { run, elements } = createContext();
  run(`renderBatchResults([{ formula: 'bad', error: 'Invalid formula' }])`);
  assert.match(elements.get('batch-result').innerHTML, /0<\/strong> 条成功 · 1 条失败/);
  assert.doesNotMatch(elements.get('batch-result').innerHTML, /class="chart-wrap"/);
});

test('prediction errors are rendered as text rather than executable markup', () => {
  const { run, elements } = createContext();
  run(`renderPredictionResult({ error: '<script>alert(1)</script>' })`);
  assert.match(elements.get('predict-result').innerHTML, /&lt;script&gt;/);
  assert.doesNotMatch(elements.get('predict-result').innerHTML, /<script>/);
});

test('quick and single predictions send original compositions with the selected model and reuse them in history', async () => {
  const {run, elements} = createContext();
  run(`let sent = [], tabs = [];
    switchTab = tab => tabs.push(tab); $('predict-input').focus = () => {};
    setLoading = refreshStatus = () => {}; $('predict-model').value = 'selected';
    fetchJson = async (url, opts) => {
      const payload = JSON.parse(opts.body); sent.push([url, opts.method, payload]);
      if (payload.formula === 'Ga:In=bad') return { error: '<质量比无效>' };
      const mass = payload.formula !== 'Ga3In';
      return { formula: payload.formula, model: 'model', predicted_tc: mass ? 6 : 3,
        ...(mass && {input_basis:'mass_ratio', atomic_fractions:{Ga:0.831658928, In:0.168341072}}) };
    };`);
  const converted = () => assert.match(elements.get('predict-result').innerHTML, /at\.%.*Ga 83\.17.*In 16\.83/);
  const group = 'Ga：In＝3：1', pairs = 'Ga:3, In:1';
  await run(`$('dash-formula').value = ' ${group} '; quickPredict()`);
  assert.deepEqual(Array.from(run('tabs')), ['predict']); assert.equal(elements.get('predict-input').value, group);
  assert.match(elements.get('predict-result').innerHTML, /原始质量比：Ga：In＝3：1/); converted();
  await run(`$('predict-input').value = ' ${pairs} '; handlePredict()`); converted();
  assert.match(elements.get('history-list').innerHTML, /data-formula="Ga：In＝3：1" data-target="predict-input"/);
  assert.match(elements.get('history-list').innerHTML, /data-formula="Ga:3, In:1" data-target="predict-input"/);
  await run(`$('predict-input').value = 'Ga3In'; handlePredict()`);
  assert.doesNotMatch(elements.get('predict-result').innerHTML, /原始质量比|at\.%/);
  await run(`$('predict-input').value = 'Ga:In=bad'; handlePredict()`);
  assert.match(elements.get('predict-result').innerHTML, /&lt;质量比无效&gt;/);
  assert.deepEqual(Array.from(run('state.predictions'), r => r.formula), ['Ga3In', pairs, group]);
  assert.deepEqual(JSON.parse(run('JSON.stringify(sent)')), [group, pairs, 'Ga3In', 'Ga:In=bad'].map(formula =>
    ['/api/predict', 'POST', {formula, model_key: 'selected'}]));
});

test('single mass results escape original inputs, element labels and history attributes', () => {
  const {run, elements} = createContext();
  run(`const sample = {input_basis:'mass_ratio', formula:'Ga:3, In:"<note>"', predicted_tc:1,
    atomic_fractions:{Ga:1, '<trace>':1e-10}};
    renderPredictionResult(sample); state.predictions = [sample]; renderPredictionHistory();`);
  const html = elements.get('predict-result').innerHTML;
  assert.match(html, /&quot;&lt;note&gt;&quot;/); assert.match(html, /&lt;trace&gt; 1\.00e-8/);
  assert.doesNotMatch(html, /<trace>|<note>/);
  assert.match(elements.get('history-list').innerHTML, /data-formula="Ga:3, In:&quot;&lt;note&gt;&quot;"/);
});

test('missing validation metrics are not rendered as a zero reliability score', () => {
  const {run, elements} = createContext();
  run(`renderPredictionResult({formula:'Ga', predicted_tc:1.2, reliability:{level:'未评估', score:null}})`);
  let html = elements.get('predict-result').innerHTML;
  assert.match(html, /1\.2/);
  assert.match(html, /未评估/);
  assert.doesNotMatch(html, /role="meter"|badge-danger/);
  assert.match(html, /<details[^>]*><summary>查看预测依据<\/summary>/);
  run(`renderPredictionResult({formula:'Ga', predicted_tc:1.2, reliability:{level:'低', score:0}})`);
  html = elements.get('predict-result').innerHTML;
  assert.match(html, /aria-valuenow="0"/);
});

test('prediction evidence uses measured training neighbors, distinguishing exact, tiny and unavailable distances', () => {
  const {run, elements} = createContext();
  run(`function proximity(details, note) { renderPredictionResult({formula:'Ga', predicted_tc:2,
    reliability:{score:null, level:'未评估', details, proximity_note:note}}); }`);
  const body = () => elements.get('predict-result').innerHTML;
  run(`proximity({training_proximity:92.6, nearest_distance_pp:2.25, neighbor_count:3})`);
  assert.match(body(), /class="num">92\.6%<\//);
  assert.match(body(), /class="num">2\.25 个百分点<\//);
  assert.match(body(), /class="num">3 个<\//);
  assert.match(body(), /实际用于训练的不同配方/);
  assert.match(body(), /不是实验成功概率/);
  assert.doesNotMatch(body(), /role="meter"/); // Similarity is independent of the overall rating.
  run(`proximity({training_proximity:100, nearest_distance_pp:0, neighbor_count:1})`);
  assert.match(body(), /class="num">0 个百分点<\//);
  run(`proximity({training_proximity:100, nearest_distance_pp:0.00000012, neighbor_count:1})`);
  assert.match(body(), /class="num">1\.20e-7 个百分点<\//);
  assert.doesNotMatch(body(), /class="num">0 个百分点<\//);
  run(`proximity({training_proximity:null, nearest_distance_pp:null, neighbor_count:0}, '<old>')`);
  assert.match(body(), /训练邻近度<\/div><div class="num">未记录/);
  assert.match(body(), /最近训练配方距离<\/div><div class="num">未记录/);
  assert.match(body(), /用于比较的最近配方数<\/div><div class="num">0 个/); // None compared, not a zero distance.
  assert.match(body(), /&lt;old&gt;/);
  assert.doesNotMatch(body(), /<old>|class="num">0(?:%| 个百分点)/);
  run(`proximity({training_proximity:50})`); // No training reference behind this legacy default.
  assert.match(body(), /用于比较的最近配方数<\/div><div class="num">未记录/);
  assert.doesNotMatch(body(), /class="num">50%/);
});

test('model details open an accessible dialog without a second request', () => {
  const { run, elements } = createContext();
  run(`$('model-dialog').dataset = {}; $('model-dialog').showModal = function () { this.shown = true; };
    state.models = [{key:'chosen', name:'实验模型', metrics:{R2:0, RMSE:1.2}, hyperparameters:{trees:'<kept as text>'}}];
    showModelDetails('chosen')`);
  assert.equal(elements.get('model-dialog').shown, true);
  assert.equal(elements.get('model-dialog').dataset.key, 'chosen');
  assert.equal(elements.get('model-dialog-title').textContent, '实验模型');
  const body = elements.get('model-dialog-body').innerHTML;
  assert.match(body, /class="num">0<\//);
  assert.match(body, /<details[^>]*><summary>训练参数与来源/);
  assert.match(body, /&lt;kept as text&gt;/);
});

test('the comparison starts hidden in the batch bar and uses its own labelled native dialog with a keyboard scroll region', () => {
  const html = fs.readFileSync(path.join(__dirname, '../app/templates/index.html'), 'utf8');
  const bar = html.match(/<div[^>]+id="models-batch-bar"[^>]*>[\s\S]*?<\/div>/)[0];
  assert.match(bar, /<button[^>]+id="btn-models-compare"[^>]+aria-controls="model-compare-dialog"[^>]+hidden[^>]*>对比模型<\/button>/);
  const dialog = html.match(/<dialog[^>]+id="model-compare-dialog"[^>]*>[\s\S]*?<\/dialog>/)[0];
  assert.match(dialog, /aria-labelledby="model-compare-title"/);
  assert.match(dialog, /<form method="dialog"><button[^>]* autofocus>关闭<\/button>/);
  assert.match(dialog, /<div[^>]+class="table-scroll"[^>]+tabindex="0"[^>]*><table/);
});

test('comparison accepts two to four exact selections; select-all and stale keys never produce a partial comparison', () => {
  const {run, elements} = createContext();
  run(`state.models = Array.from({length:5}, (_, i) => ({key:'m'+i, name:'同名'}));
    let opened = 0, warning = ''; toast = message => { warning = message; };
    $('model-compare-dialog').showModal = () => { opened++; };`);
  for (const n of [0, 1, 2, 3, 4, 5]) {
    if (n === 5) run('handleSelectAllModels(true)');
    else run(`state.modelsSelected = new Set(state.models.slice(0, ${n}).map(m => m.key)); renderModels()`);
    const valid = n >= 2 && n <= 4;
    assert.equal(elements.get('models-batch-bar').style.display, n ? 'flex' : 'none');
    assert.equal(elements.get('btn-models-compare').hidden, n < 2);
    assert.equal(elements.get('btn-models-compare').disabled, !valid);
    const before = run('opened');
    run('showModelComparison()');
    assert.equal(run('opened'), before + Number(valid));
    assert.equal(run('state.modelsSelected.size'), n);
  }
  assert.equal(elements.get('models-select-all').checked, true);
  assert.match(elements.get('models-selected-count').textContent, /已选 5 个模型.*最多 4 个/);
  run(`state.modelsSelected = new Set(['m1','missing']); showModelComparison()`);
  assert.equal(run('opened'), 3);
  assert.match(run('warning'), /不在列表/);
  assert.deepEqual(Array.from(run('state.modelsSelected')), ['m1','missing']);
  run('clearModelSelection()');
  assert.equal(elements.get('btn-models-compare').hidden, true);
});

test('comparison shows only selected keys and their recorded metrics without loading, sorting by score or filling legacy gaps', () => {
  const {run, elements} = createContext();
  run(`const shared = {name:'<同名>', dataset:{name:'<数据>', path:'data/a&b.csv'},
      validation:{mode:'composition', train_groups:8, test_groups:2, overlap_groups:0, seed:42}};
    state.model = {key:'ET_other'};
    state.models = [{...shared, key:'ET_other', metrics:{group_MAE:987}},
      {...shared, key:'ET', metrics:{group_MAE:1.2, MAE:0, RMSE:1.25, R2:0}},
      {key:'legacy', metrics:{RMSE:2}}, {...shared, key:'constant', metrics:{R2:null}},
      {...shared, key:'ET_<run>', metrics:{group_MAE:0, MAE:0.0000001, RMSE:0, R2:-0.2},
       tuning:{candidates:[{group_MAE:999}]}}];
    state.modelsSelected = new Set(['ET_<run>','ET','constant','legacy']);
    let requests = 0; fetchJson = () => { requests++; };
    $('model-compare-dialog').showModal = () => {}; showModelComparison();`);
  const html = elements.get('model-compare-table').innerHTML;
  const row = label => {
    const cells = html.split(`<th scope="row">${label}</th>`)[1].split('</tr>')[0];
    return Array.from(cells.matchAll(/<td>(.*?)<\/td>/g), m => m[1]);
  };
  assert.deepEqual(row('模型键'), ['ET_&lt;run&gt;', 'ET', 'constant', 'legacy']);
  assert.match(html, /<th scope="col">&lt;同名&gt;<\/th>/);
  assert.deepEqual(row('数据集'), ['&lt;数据&gt;', '&lt;数据&gt;', '&lt;数据&gt;', '未记录']);
  assert.deepEqual(row('数据路径'), ['data/a&amp;b.csv', 'data/a&amp;b.csv', 'data/a&amp;b.csv', '未记录']);
  assert.deepEqual(row('验证方式'), ['按配方分组留出', '按配方分组留出', '按配方分组留出', '未记录']);
  for (const [label, n] of [['训练配方数', 8], ['测试配方数', 2], ['重叠配方数', 0]]) {
    assert.deepEqual(row(label), [`${n} 组`, `${n} 组`, `${n} 组`, '未记录']);
  }
  assert.deepEqual(row('配方等权 MAE'), ['0 K', '1.2 K', '未记录', '未记录']);
  assert.deepEqual(row('逐行 MAE'), ['1.00e-7 K', '0 K', '未记录', '未记录']);
  assert.deepEqual(row('RMSE'), ['0 K', '1.25 K', '未记录', '2 K']);
  assert.deepEqual(row('R²'), ['-0.2', '0', '不可计算', '未记录']);
  assert.doesNotMatch(html, /<同名>|<数据>|<run>|ET_other|999|987|赢家|最佳/);
  assert.equal(run('requests'), 0);
  assert.equal(run('state.model.key'), 'ET_other');
  assert.deepEqual(Array.from(run('state.modelsSelected')), ['ET_<run>','ET','constant','legacy']);
});

test('comparison cautions on conflicting or unrecorded provenance and never certifies a shared holdout', () => {
  const {run} = createContext();
  run(`const data = {name:'同名数据', path:'a/same.csv'}, v = {mode:'row', test_groups:2, overlap_groups:1, seed:42};
    const pairNote = (dataset = data, validation = v) => modelComparisonNote([{dataset:data, validation:v}, {dataset, validation}]);`);
  assert.equal(run('pairNote()'), '');
  for (const change of ["{...data, path:'b/same.csv'}", "data, {...v, mode:'composition'}", 'data, {...v, seed:7}']) {
    assert.match(run(`pairNote(${change})`), /不宜直接比较/);
  }
  assert.match(run(`modelComparisonNote([1,2].map(() => ({dataset:{name:'同名数据'}, validation:v})))`), /记录不全/);
  assert.match(run(`modelComparisonNote([1,2].map(() => ({dataset:data, validation:{mode:'row'}})))`), /记录不全/);
  assert.match(run(`modelComparisonNote([4,6].map(n => ({dataset:data, validation:v, train_info:{n_samples_test:n}})))`), /不宜直接比较/);
});

test('training result and saved model show final holdout errors apart from the train-only pilot scores', () => {
  const {run, elements} = createContext();
  run(`const fitted = {model_key:'<model>', name:'ET', metrics:{group_MAE:1.8, MAE:0.75, RMSE:2, R2:-0.2},
    validation:{mode:'composition', train_groups:9, test_groups:3, overlap_groups:0, group_decimals:12, seed:42},
    tuning:{status:'selected', selected:0.5, folds:3, pilot_trees:20,
      candidates:[{max_features:'<candidate>', group_MAE:6.25}, {max_features:0.5, group_MAE:3.5}]}};
    renderTrainResult(fitted); state.models = [{key:'chosen', ...fitted}];
    $('model-dialog').dataset = {}; $('model-dialog').showModal = () => {}; showModelDetails('chosen');`);
  for (const id of ['train-result', 'model-dialog-body']) {
    const html = elements.get(id).innerHTML;
    const summary = html.split('<details class="context-help"><summary>训练参数与来源</summary>')[0];
    assert.doesNotMatch(summary, /先在配方内|max_features|3 折|<details/);
    const [final, inner] = html.split('<details class="context-help"><summary>自动比较树参数：已选择</summary>');
    assert.match(final, /最终留出测试集.*验证方式：按配方分组留出/s);
    assert.match(final, /训练配方：9 组 · 测试配方：3 组 · 重叠配方：0 组/);
    assert.match(final, /配方等权 MAE[^<]*<\/div><div class="num">1\.8 K/);
    assert.match(final, /逐行 MAE<\/div><div class="num">0\.75 K/);
    assert.match(final, /RMSE<\/div><div class="num">2 K/);
    assert.match(final, /class="num">-0\.2<\//);
    assert.doesNotMatch(final, /6\.25 K|3\.5 K/);
    assert.match(inner, /max_features）：<code>0\.5<\/code>/);
    assert.match(inner, /训练集内[^<]*3 折[^<]*20 棵树/);
    assert.match(inner, /&lt;candidate&gt;<\/td><td>6\.25 K/);
    assert.match(inner, /12 位小数 · 划分种子：42/);
    assert.match(inner, /&lt;model&gt;/);
    assert.doesNotMatch(html, /<candidate>|<model>/);
  }
});

test('row holdout reports overlap; skipped, off and unrecorded comparisons stay distinct', () => {
  const {run} = createContext();
  run(`const report = info => renderModelEvaluation(info) + renderTrainingRecord(info);`);
  const row = run(`report({validation:{mode:'row', overlap_groups:2}, metrics:{MAE:0, R2:null},
    tuning:{status:'insufficient_groups', selected:'sqrt', candidates:[]}})`);
  assert.match(row, /验证方式：按行随机留出.*重叠配方：2 组/);
  assert.match(row, /未记录.*0 K.*不可计算/s);
  assert.match(row, /已跳过（训练配方少于 6 组）.*<code>sqrt<\/code>/s);
  assert.doesNotMatch(row, /训练集内配方等权 MAE/);
  assert.match(run(`renderTuning({status:'off', selected:'sqrt'})`), /未启用.*<code>sqrt<\/code>/s);
  assert.match(run(`report({tuning:{status:'off', selected:null}, hyperparameters:{max_features:'log2'}})`), /未启用.*<code>log2<\/code>/s);
  const legacy = run(`report({metrics:{RMSE:1.5}, hyperparameters:{test_size:0.2, random_state:42}})`);
  assert.match(legacy, /验证方式：未记录/);
  assert.doesNotMatch(legacy, /重叠配方：0/);
  assert.match(legacy, /配方等权 MAE<\/div><div class="num">未记录/);
  assert.match(legacy, /1\.5 K/);
  assert.match(legacy, /自动比较树参数：未记录/);
  assert.doesNotMatch(legacy, /按配方分组留出|按行随机留出|最终留出测试集|0 K|未启用/);
  const counts = run(`renderTuning({status:'selected', selected:1, features_per_split:81, candidates:[
    {max_features:1, features_per_split:1, group_MAE:3}, {max_features:1, features_per_split:81, group_MAE:2}]})`);
  assert.match(counts, /<code>1<\/code>（81 个候选特征）/);
  assert.match(counts, /<td>1（1 个候选特征）<\/td>/);
  assert.match(run(`renderTuning({status:'off', selected:null})`), /<code>未记录<\/code>/);
  const partial = run(`renderModelEvaluation({validation:{mode:'composition'}})`);
  assert.match(partial, /按配方分组留出.*重叠配方：未记录/); // Report the overlap check, never assume zero.
});

test('downloadable R–T example reproduces the documented readings in both sweep directions', () => {
  const assets = path.join(__dirname, '../app/static');
  const context = vm.createContext({TextEncoder});
  vm.runInContext(fs.readFileSync(path.join(assets, 'transition-math.js'), 'utf8'), context);
  const math = vm.runInContext('TransitionMath', context);
  const [heading, ...rows] = fs.readFileSync(path.join(assets, 'examples/rt-synthetic.csv'), 'utf8').trim().split(/\r?\n/);
  for (const samples of [rows, [...rows].reverse()]) {
    const result = math.analyze(math.parse([heading, ...samples].join('\n')), 6, 8);
    assert.equal(result.refCount, 3);
    for (const [key, expected] of Object.entries({normal: 1, tc10: 3.5, tc50: 4.75, tc90: 5.75, width: 2.25})) {
      assert.ok(Number.isFinite(result[key]) && Math.abs(result[key] - expected) < 1e-12, key);
    }
  }
});

test('phase slices show fixed percentages only for named extra elements and ignore hidden drafts', async () => {
  const {run, elements} = createContext();
  run(`$('phase-steps').value = '4'; $('phase-model').value = 'selected'; $('phase-dpi').value = '72';
    $('phase-elements').value = 'Ga In Sn Bi Zn'; $('phase-fixed').value = '10, 5'; updatePhaseEstimate();
    const sent = [], probes = []; phaseProbe = {setResult: r => probes.push(r?.job_id ?? null)};
    setLoading = () => {}; setTimeout = resolve => resolve();
    fetchJson = async (url, opts) => opts ? (sent.push(JSON.parse(opts.body)), {job_id:'test' + sent.length}) :
      {status:'completed', completed:15, total:15, min_tc:0, max_tc:5, image:'img'};`);
  assert.equal(elements.get('phase-fixed-field').hidden, false);
  assert.equal(elements.get('phase-fixed-label').textContent, '固定 Bi、Zn（at.%）');
  await run(`generatePhase()`);
  run(`$('phase-elements').value = 'Ga,In,Sn'; updatePhaseEstimate();`);
  assert.equal(elements.get('phase-fixed-field').hidden, true);
  await run(`generatePhase()`);
  assert.equal(run(`JSON.stringify(sent.map(call => call.fixed_percentages))`), '[[10,5],[]]');
  assert.equal(run('JSON.stringify(probes)'), '[null,"test1",null,"test2"]'); // Clear the previous reading before each job.
  run(`toast = () => {}; fetchJson = async () => { throw Error('计算失败'); };`);
  await run('generatePhase()');
  assert.equal(run('probes.at(-1)'), null);
  assert.ok(elements.get('phase-image-wrap').hidden && elements.get('btn-phase-csv').disabled);
  assert.equal(elements.get('phase-fixed').disabled, true);
  assert.equal(elements.get('phase-fixed').value, '10, 5');
});

test('editing the Tc filter invalidates dataset exports and late replies but leaves the batch chart alone', async () => {
  const {run} = createContext();
  run(`document.querySelector = selector => selector.startsWith('.analysis-download') ? $(selector) : null;
    $('analysis-dataset').value = 'builtin'; $('analysis-threshold').valueAsNumber = 5; $('viz-elements').value = 'Ga,In';
    const sample = {name:'演示数据', count:1, min:7, max:7, mean:7,
      histogram:[{label:'7 K',count:1}], elements:[{label:'Ga',count:1}], components:[{label:'1',count:1}]};
    let respond; fetchJson = async () => sample;
    renderAnalysisBars('analysis-batch', [{label:'Ga',count:2}]);`);
  await run('loadDatasetAnalysis()');
  assert.match(run("$('analysis-status').textContent"), /≥ 5 K/);
  assert.deepEqual(Array.from(run('Object.keys(analysisCharts).sort()')), ['analysis-batch', 'analysis-components', 'analysis-elements', 'analysis-tc']);
  const pending = run('fetchJson = () => new Promise(resolve => { respond = resolve; }); loadDatasetAnalysis()');
  run(`$('analysis-threshold').valueAsNumber = NaN; invalidateDatasetPlots(); respond(sample);`);
  await pending;
  assert.ok(run('Number.isNaN(getVizParams().tc_threshold)')); // Empty is not the 0 K filter for PNGs either.
  assert.deepEqual(Array.from(run('Object.keys(analysisCharts)')), ['analysis-batch']);
  assert.equal(run(`document.querySelector('.analysis-download[data-chart="analysis-tc"]').disabled`), true);
  assert.match(run("$('analysis-status').textContent"), /更新分析/);
});

test('dataset description renders markdown safely', () => {
  const { run } = createContext();
  const html = run('renderDescriptionMarkdown("## 数据说明\\n- **目标**：`Tc_K`\\n- <img src=x onerror=alert(1)>")');
  assert.match(html, /<h4>数据说明<\/h4>/);
  assert.match(html, /<strong>目标<\/strong>/);
  assert.match(html, /<code>Tc_K<\/code>/);
  assert.match(html, /&lt;img/);
  assert.doesNotMatch(html, /<img/);
});
