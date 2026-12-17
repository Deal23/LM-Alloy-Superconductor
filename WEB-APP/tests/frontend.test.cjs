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
