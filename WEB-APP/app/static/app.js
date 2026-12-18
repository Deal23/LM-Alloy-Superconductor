/**
 * LMSC Lightweight SPA
 */

const API = {
  health: '/api/health',
  status: '/api/model_status',
  options: '/api/model_options',
  loadModel: '/api/load_model',
  predict: '/api/predict',
  batchPredict: '/api/batch_predict',
  train: '/api/train',
  trainingJobs: '/api/training_jobs',
  trainingJob: id => `/api/training_jobs/${encodeURIComponent(id)}`,
  datasets: '/api/dataset/list',
  uploadDataset: '/api/dataset/upload',
  deleteDataset: id => `/api/dataset/${id}`,
  previewDataset: id => `/api/dataset/${id}/preview`,
  runTask: '/api/run_task',
  taskStatus: id => `/api/task_status/${id}`,
  stopTask: id => `/api/stop_task/${id}`,
  taskResult: name => `/api/task_result/${name}`,
  taskDownload: name => `/api/task_download/${name}`,
  reliability: '/api/reliability_explanation',
  visualize: id => `/api/visualize/${id}`,
  models: '/api/models',
  loadModelByKey: key => `/api/models/${encodeURIComponent(key)}/load`,
  deleteModel: key => `/api/models/${encodeURIComponent(key)}`,
  renameModel: key => `/api/models/${encodeURIComponent(key)}/rename`,
  batchDeleteModels: '/api/models/batch_delete',
};

const state = {
  currentTab: 'dashboard',
  model: { loaded: false, name: '未加载' },
  datasets: [],
  task: { id: null, timer: null, name: null },
  models: [],
  modelsSort: { field: 'created_at', order: 'desc' },
  modelsSelected: new Set(),
  predictions: [],
  batchResults: [],
};

// ------------------------------------------------------------------
// Utils
// ------------------------------------------------------------------

const $ = id => document.getElementById(id);
const $$ = (sel, root = document) => root.querySelectorAll(sel);
const sleep = ms => new Promise(r => setTimeout(r, ms));
let availableUpdate = null;

async function checkUpdate() {
  const button = $('btn-check-update');
  setLoading(button, true, '检查中');
  $('btn-apply-update').hidden = true;
  availableUpdate = null;
  try {
    const info = await fetchJson('/api/updates');
    if (!info.latest) $('update-status').textContent = info.notes;
    else if (!info.newer) $('update-status').textContent = `已是最新版本（v${info.current}）`;
    else if (!info.ready) $('update-status').textContent = `发现 v${info.latest}，暂时无法更新`;
    else {
      availableUpdate = info.latest;
      $('update-status').textContent = `发现 v${info.latest}。更新会覆盖程序文件并删除远端不存在的程序文件，保留用户数据。`;
      $('btn-apply-update').hidden = false;
    }
  } catch (error) { $('update-status').textContent = error.message; }
  finally { setLoading(button, false); }
}

async function applyUpdate() {
  if (!availableUpdate || !confirm(`确定更新到 v${availableUpdate}？请先导出页面上的称量记录和曲线分析结果，并备份本地代码修改。更新会覆盖或删除程序文件。`)) return;
  const button = $('btn-apply-update');
  setLoading(button, true, '更新中');
  try {
    const result = await fetchJson('/api/updates/apply', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({version: availableUpdate}), timeout: 120000,
    });
    $('update-status').textContent = result.restarting ? `已更新至 v${result.version}，服务正在重启；若未恢复请手动启动。依赖变化时请重新运行安装脚本。` : `已更新至 v${result.version}，请手动重启服务；依赖变化时请重新运行安装脚本。`;
    availableUpdate = null;
    button.hidden = true;
    $('btn-check-update').disabled = true;
  } catch (error) { $('update-status').textContent = error.message; }
  finally { setLoading(button, false); }
}
let machineResources = null;
function duration(seconds) {
  if (!Number.isFinite(seconds)) return '估算中';
  seconds = Math.max(0, Math.ceil(seconds));
  return seconds >= 60 ? `${Math.floor(seconds / 60)} 分 ${seconds % 60} 秒` : `${seconds} 秒`;
}
function etaText(seconds) {
  if (seconds == null || !Number.isFinite(seconds)) return '预计剩余：估算中';
  return `预计剩余：${duration(seconds)}${seconds > 600 ? ' · 预计超过 10 分钟' : ''}`;
}
async function loadResourceInfo() {
  try {
    machineResources = await fetchJson('/api/resources');
    const cpus = machineResources.logical_cpus;
    const memory = machineResources.memory_bytes ? `${(machineResources.memory_bytes / 1073741824).toFixed(1)} GB 内存` : '内存信息不可用';
    const host = `本机 ${cpus} 逻辑核 · ${memory}`;
    $('train-resource').textContent = $('dash-train-resource').textContent = `${host} · 剩余用时在训练中估算`;
    $('batch-resource').textContent = `${host} · 批量预测逐批运行 · 用时：首批完成后估算`;
    $('workflow-resource').textContent = `${host} · 筛选最多使用 ${Math.min(4, cpus)} 个工作进程，内存随模型和任务变化 · 用时：运行中估算`;
    $('viz-resource').textContent = `${host} · 图表逐张生成 · 用时：首张完成后估算`;
  } catch (_) {
    ['train-resource', 'dash-train-resource', 'batch-resource', 'workflow-resource', 'viz-resource'].forEach(id => { $(id).textContent = '本机资源信息不可用 · 用时将在运行中估算'; });
  }
}

function formatMetric(value, digits = 3) {
  if (value === null || value === undefined || value === '' || Number.isNaN(Number(value))) return '-';
  const n = Number(value);
  if (!isFinite(n)) return '-';
  if (Math.abs(n) >= 1e6) return n.toExponential(Math.max(1, digits - 1));
  const fixed = n.toFixed(digits);
  const trimmed = fixed.includes('.') ? fixed.replace(/\.?0+$/, '') : fixed;
  return trimmed;
}

function recordedNumber(value, digits = 3, unit = '') {
  if (!Number.isFinite(value)) return '未记录';
  const formatted = formatMetric(value, digits);
  return (value !== 0 && Number(formatted) === 0 ? value.toExponential(2) : formatted) + unit;
}

function recordedR2(metrics) {
  return metrics?.R2 === null ? '不可计算' : recordedNumber(metrics?.R2);
}

function metricRow(entries) {
  return `<div class="metric-row">${entries.map(([label, value]) => `<div class="metric-box" title="${escapeHtml(value)}"><div class="label">${escapeHtml(label)}</div><div class="num">${escapeHtml(value)}</div></div>`).join('')}</div>`;
}

let toastTimer;
function toast(message, type = 'info') {
  const el = $('toast');
  el.textContent = message;
  el.className = `toast ${type}`;
  requestAnimationFrame(() => el.classList.add('show'));
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), type === 'error' ? 6000 : 3500);
}

async function fetchJson(url, options = {}) {
  const controller = new AbortController();
  const timeout = options.timeout ?? 30000;
  const timer = setTimeout(() => controller.abort(), timeout);
  const { timeout: _timeout, signal, ...requestOptions } = options;
  try {
    const res = await fetch(url, { ...requestOptions, signal: signal || controller.signal });
    if (!res.ok) {
      const text = await res.text().catch(() => '');
      let message = `请求失败（HTTP ${res.status}）`;
      try { message = JSON.parse(text).error || message; } catch (_) { /* plain text */ }
      throw new Error(message || `HTTP ${res.status}`);
    }
    return await res.json();
  } catch (e) {
    if (e.name === 'AbortError') throw new Error('请求超时，请稍后重试。训练或复杂图表可能需要更长时间。');
    if (e instanceof TypeError) throw new Error('无法连接本地服务，请确认服务仍在运行。');
    throw e;
  } finally {
    clearTimeout(timer);
  }
}

function setLoading(btn, loading = true, text = '') {
  if (!btn) return;
  btn.disabled = loading;
  btn.setAttribute('aria-busy', String(loading));
  if (loading) {
    btn.dataset.originalText = btn.textContent;
    btn.innerHTML = `<span class="spinner"></span> ${text || '处理中'}`;
  } else {
    btn.textContent = btn.dataset.originalText || btn.textContent;
  }
}

// ------------------------------------------------------------------
// Navigation
// ------------------------------------------------------------------

function closeHelp(except = null) {
  $$('.help-popover[open]').forEach(d => { if (d !== except) d.open = false; });
}

function switchTab(name, initial = false) {
  if (!$(`section-${name}`)) name = 'dashboard';
  const changed = state.currentTab !== name;
  if (changed && state.currentTab === 'transition' && typeof TransitionView !== 'undefined' && !TransitionView.leaveSample()) {
    if (window.location.hash !== '#transition') history.replaceState(null, '', '#transition');
    return;
  }
  if (changed && state.currentTab === 'recipes' && typeof RecipeWorkflow !== 'undefined') RecipeWorkflow.closeAnalyses();
  if (changed) closeHelp();
  state.currentTab = name;

  $$('.section').forEach(s => s.classList.remove('active'));
  const section = $(`section-${name}`);
  if (section) section.classList.add('active');
  $('model-pill').hidden = !['predict', 'batch', 'train', 'models', 'workflow', 'phase'].includes(name);

  $$('.nav-item').forEach(n => { n.classList.remove('active'); n.removeAttribute('aria-current'); });
  const nav = $(`nav-${name === 'visualization' ? 'data' : name}`);
  if (nav) { nav.classList.add('active'); nav.setAttribute('aria-current', 'page'); }

  const titleText = name === 'visualization' ? '数据集 / 可视化分析' : (nav?.dataset.title || nav?.textContent?.trim() || '');
  $('page-title').textContent = titleText;

  // Close mobile sidebar
  setSidebarOpen(false);
  if (window.location.hash !== `#${name}`) history.replaceState(null, '', `#${name}`);
  if (changed) {
    // A handoff from a card near the bottom should land at the new task's title.
    window.scrollTo({top: 0, behavior: 'instant'});
    $('page-title').focus({preventScroll: true});
  }

  // Refresh on tab entry. Initialization already fetches datasets and model status once.
  if (name === 'data' && !initial) loadDatasets();
  if (name === 'explore') SampleAtlas.open();
  if (name === 'recipes') RecipePlanner.open();
  if (name === 'dashboard' && !initial) refreshStatus();
  if (name === 'models') loadModels();
  if (name === 'visualization') { populateAnalysisDatasets(); loadDatasetAnalysis(); renderAnalysisBatch(); }
}

function setSidebarOpen(open) {
  const sidebar = $('sidebar');
  sidebar.classList.toggle('open', open);
  $('sidebar-backdrop').hidden = !open;
  $('menu-toggle').setAttribute('aria-expanded', String(open));
  $('menu-toggle').setAttribute('aria-controls', 'sidebar');
  document.querySelector('main').inert = open;
  if (open) sidebar.querySelector('[aria-current="page"]').focus();
}

// ------------------------------------------------------------------
// Model status
// ------------------------------------------------------------------

async function refreshStatus() {
  try {
    const status = await fetchJson(API.status);
    state.model = status;
    renderStatus();
  } catch (e) {
    $('model-pill').querySelector('span:not(.dot)').textContent = '服务未连接';
    $('model-pill').title = e.message;
  }
}

function renderStatus() {
  const pill = $('model-pill');
  const badge = pill.querySelector('.dot');
  const text = pill.querySelector('span:not(.dot)');

  pill.removeAttribute('title'); // A previous connection error may have set a diagnostic title.
  if (state.model.loaded) {
    pill.classList.remove('loading');
    badge.style.background = 'var(--success)';
    text.textContent = state.model.name || state.model.key || '已加载';
  } else {
    pill.classList.add('loading');
    badge.style.background = 'var(--warning)';
    text.textContent = state.model.name || '未加载';
  }

  // Don't fill the first visit with empty model metrics.
  $('dashboard-model-stats').hidden = !state.model.loaded;
  const cardName = $('dash-model-name');
  const cardR2 = $('dash-model-r2');
  const cardRmse = $('dash-model-rmse');
  const cardMae = $('dash-model-group-mae');
  if (cardName) cardName.textContent = state.model.name || '-';
  if (cardR2) cardR2.textContent = recordedR2(state.model.metrics);
  if (cardRmse) cardRmse.textContent = recordedNumber(state.model.metrics?.RMSE);
  if (cardMae) cardMae.textContent = recordedNumber(state.model.metrics?.group_MAE);
}

async function loadModelOptions(selectId, selected, availableOptions) {
  try {
    const options = availableOptions || (await fetchJson(API.options)).options;
    const select = $(selectId);
    if (!select) return options;
    select.innerHTML = '';
    select.disabled = !options.length;
    if (!options.length) {
      select.add(new Option('暂无模型，请先训练', ''));
      return options;
    }
    options.forEach(opt => {
      const el = document.createElement('option');
      el.value = opt.key;
      el.textContent = opt.name || opt.key;
      select.appendChild(el);
    });
    if (selected && options.some(o => o.key === selected)) {
      select.value = selected;
    } else if (state.model?.key && options.some(o => o.key === state.model.key)) {
      select.value = state.model.key;
    }
    return options;
  } catch (e) {
    console.error('Failed to load model options', e);
    return [];
  }
}

async function loadModelByKey(key, silent = false) {
  if (!key) return false;
  try {
    const data = await fetchJson(API.loadModelByKey(key), { method: 'POST' });
    if (data.success) {
      state.model = data.model_info;
      renderStatus();
      if (!silent) toast(`模型已加载: ${data.model_info.name}`, 'success');
      syncModelSelects();
      return true;
    }
    throw new Error(data.error || '加载失败');
  } catch (e) {
    if (!silent) toast(e.message, 'error');
    return false;
  }
}

function syncModelSelects() {
  const key = state.model?.key;
  if (!key) return;
  ['select-model', 'predict-model', 'batch-model', 'workflow-model', 'phase-model'].forEach(id => {
    const sel = $(id);
    if (sel && [...sel.options].some(o => o.value === key)) sel.value = key;
  });
  // Updating .value in code doesn't fire a native selection event.
  document.dispatchEvent(new Event('lmsc:models-synced'));
}

async function refreshAllModelSelects() {
  try {
    const { options } = await fetchJson(API.options);
    // Keep the previous ET default selected without loading an estimator just to display a menu.
    const selected = state.model?.key || (options.some(m => m.key === 'ET_web') ? 'ET_web' : 'ET');
    await Promise.all(['select-model', 'predict-model', 'batch-model', 'workflow-model', 'phase-model']
      .map(id => loadModelOptions(id, selected, options)));
    $('btn-load-model').disabled = !options.length;
    $('model-notice').hidden = $('batch-model-empty').hidden = Boolean(options.length);
    for (const id of ['btn-predict', 'btn-batch-predict']) {
      const button = $(id);
      if (button.getAttribute('aria-busy') !== 'true') button.disabled = !options.length;
    }
  } catch (e) {
    toast(e.message, 'error');
  }
}

async function handleLoadModel() {
  const key = $('select-model')?.value || 'ET';
  const btn = $('btn-load-model');
  setLoading(btn, true, '加载中');
  const ok = await loadModelByKey(key);
  setLoading(btn, false);
  if (ok) loadModels();
}

// ------------------------------------------------------------------
// Local model management
// ------------------------------------------------------------------

async function loadModels() {
  const tbody = $('models-body');
  if (!tbody) return;
  try {
    const data = await fetchJson(API.models);
    state.models = data.models || [];
    // Drop selections that no longer exist
    const keys = new Set(state.models.map(m => m.key));
    state.modelsSelected = new Set([...state.modelsSelected].filter(k => keys.has(k)));
    renderModels();
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="8" class="empty"><div class="empty-icon">⚠️</div>${escapeHtml(e.message)}</td></tr>`;
  }
}

function formatBytes(bytes) {
  if (!bytes || bytes <= 0) return '-';
  if (bytes >= 1024 * 1024) return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  return `${(bytes / 1024).toFixed(0)} KB`;
}

function sortModels(models, field, order) {
  const dir = order === 'asc' ? 1 : -1;
  const val = m => {
    switch (field) {
      case 'name': return (m.name || '').toLowerCase();
      case 'type': return (m.type || '').toLowerCase();
      case 'created_at': return m.created_at || '';
      case 'r2': return Number(m.metrics?.R2 ?? -Infinity);
      case 'rmse': return Number(m.metrics?.RMSE ?? Infinity);
      case 'dataset': return (m.dataset?.name || '').toLowerCase();
      default: return m.created_at || '';
    }
  };
  return [...models].sort((a, b) => {
    const va = val(a), vb = val(b);
    if (va < vb) return -1 * dir;
    if (va > vb) return 1 * dir;
    return a.key.localeCompare(b.key);
  });
}

function renderSortIndicators() {
  $$('#models-table th.sortable').forEach(th => {
    const indicator = th.querySelector('.sort-indicator');
    if (!indicator) return;
    if (th.dataset.sort === state.modelsSort.field) {
      indicator.textContent = state.modelsSort.order === 'asc' ? '▲' : '▼';
      th.classList.add('sort-active');
      th.setAttribute('aria-sort', state.modelsSort.order === 'asc' ? 'ascending' : 'descending');
    } else {
      indicator.textContent = '';
      th.classList.remove('sort-active');
      th.removeAttribute('aria-sort');
    }
  });
}

function handleSortModels(field) {
  if (state.modelsSort.field === field) {
    state.modelsSort.order = state.modelsSort.order === 'asc' ? 'desc' : 'asc';
  } else {
    state.modelsSort = { field, order: field === 'name' || field === 'type' || field === 'dataset' ? 'asc' : 'desc' };
  }
  renderModels();
}

const MODEL_COMPARE_LIMIT = 4;

function updateBatchBar() {
  const bar = $('models-batch-bar');
  const countEl = $('models-selected-count');
  if (!bar) return;
  const n = state.modelsSelected.size;
  bar.style.display = n > 0 ? 'flex' : 'none';
  const overLimit = n > MODEL_COMPARE_LIMIT;
  if (countEl) countEl.textContent = `已选 ${n} 个模型` + (overLimit ? ` · 对比最多 ${MODEL_COMPARE_LIMIT} 个` : '');
  const compare = $('btn-models-compare');
  if (compare) {
    compare.hidden = n < 2;
    compare.disabled = n < 2 || overLimit;
  }
  const selectAll = $('models-select-all');
  if (selectAll) {
    selectAll.checked = state.models.length > 0 && n === state.models.length;
    selectAll.indeterminate = n > 0 && n < state.models.length;
  }
}

function renderModels() {
  const tbody = $('models-body');
  const models = state.models;
  if (!models.length) {
    tbody.innerHTML = `<tr><td colspan="8" class="empty">暂无模型，请先在「训练模型」页训练</td></tr>`;
    renderSortIndicators();
    updateBatchBar();
    return;
  }
  const sorted = sortModels(models, state.modelsSort.field, state.modelsSort.order);
  const activeKey = state.model?.key;
  tbody.innerHTML = sorted.map(m => {
    const created = m.created_at ? m.created_at.replace('T', ' ').slice(0, 16) : '-';
    const dataset = m.dataset?.name || (m.dataset?.path ? m.dataset.path.split('/').pop() : '-');
    const checked = state.modelsSelected.has(m.key) ? 'checked' : '';
    const choiceLabel = m.name && m.name !== m.key ? `${m.name}（${m.key}）` : m.key;
    return `
    <tr style="${m.key === activeKey ? 'outline:2px solid var(--primary);outline-offset:-2px' : ''}">
      <td><input type="checkbox" class="model-check" data-key="${escapeHtml(m.key)}" aria-label="选择 ${escapeHtml(choiceLabel)}" ${checked}></td>
      <td><span class="list-name" data-full-name>${escapeHtml(m.name || m.key)}</span>${m.key === activeKey ? ' <span class="badge badge-success">当前</span>' : ''}</td>
      <td>${escapeHtml(m.type)}</td>
      <td>${escapeHtml(created)}</td>
      <td>${recordedR2(m.metrics)}</td>
      <td>${recordedNumber(m.metrics?.RMSE)}</td>
      <td><span class="list-name" data-full-name>${escapeHtml(dataset)}</span></td>
      <td>
        <button type="button" class="btn btn-secondary btn-sm" data-model-load="${escapeHtml(m.key)}">加载</button>
        <button type="button" class="text-button" data-model-details="${escapeHtml(m.key)}" aria-haspopup="dialog">详情</button>
      </td>
    </tr>`;
  }).join('');

  // Bind checkbox events
  $$('#models-body .model-check').forEach(cb => {
    cb.addEventListener('change', e => {
      const key = e.target.dataset.key;
      if (e.target.checked) state.modelsSelected.add(key);
      else state.modelsSelected.delete(key);
      updateBatchBar();
    });
  });

  renderSortIndicators();
  updateBatchBar();
}

async function renameModel(key) {
  const model = state.models.find(m => m.key === key);
  const name = prompt('输入模型显示名称（最多 80 字）：', model?.name || '');
  if (name === null) return;
  if (!name.trim() || name.trim().length > 80) return toast('名称不能为空且最多 80 字', 'error');
  try {
    await fetchJson(API.renameModel(key), { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: name.trim() }) });
    await refreshStatus();
    await Promise.all([loadModels(), refreshAllModelSelects()]);
    toast('模型名称已更新', 'success');
  } catch (e) { toast(e.message, 'error'); }
}

function handleSelectAllModels(checked) {
  if (checked) state.models.forEach(m => state.modelsSelected.add(m.key));
  else state.modelsSelected.clear();
  renderModels();
}

function clearModelSelection() {
  state.modelsSelected.clear();
  renderModels();
}

async function handleBatchDeleteModels() {
  const keys = [...state.modelsSelected];
  if (!keys.length) return toast('请先勾选要删除的模型', 'error');
  const activeKey = state.model?.key;
  const includesActive = keys.includes(activeKey);
  const msg = `删除选中的 ${keys.length} 个模型及其文件？` +
    (includesActive ? '\n其中包含当前模型。' : '');
  if (!confirm(msg)) return;

  const btn = $('btn-models-batch-delete');
  setLoading(btn, true, '删除中');
  try {
    const data = await fetchJson(API.batchDeleteModels, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ keys }),
    });
    const deleted = data.deleted || [];
    const failed = data.failed || [];
    if (data.model_info) state.model = data.model_info;
    renderStatus();
    state.modelsSelected.clear();
    await Promise.all([loadModels(), refreshAllModelSelects()]);

    if (failed.length) {
      toast(`已删除 ${deleted.length} 个，失败 ${failed.length} 个: ${failed.map(f => f.key).join(', ')}`, 'error');
    } else {
      toast(`已批量删除 ${deleted.length} 个模型`, 'success');
    }
  } catch (e) {
    toast(e.message, 'error');
  } finally {
    setLoading(btn, false);
  }
}

function modelComparisonNote(models) {
  const varies = get => new Set(models.map(get)).size > 1;
  const splitFields = ['mode', 'seed', 'group_decimals', 'train_groups', 'test_groups', 'overlap_groups'];
  if (varies(m => m.dataset?.path) || varies(m => m.dataset?.name) || varies(m => m.hyperparameters?.test_size) ||
      ['n_samples_train', 'n_samples_test'].some(field => varies(m => m.train_info?.[field])) ||
      splitFields.some(field => varies(m => m.validation?.[field]))) {
    return '数据来源或验证划分记录不一致，指标不宜直接比较。';
  }
  if (models.some(m => !m.dataset?.path || validationMethod(m.validation?.mode) === '未记录' ||
      !Number.isFinite(m.validation.seed) || !Number.isFinite(m.validation.test_groups))) {
    return '验证方式或数据来源记录不全，指标仅供参考。';
  }
  // Matching metadata is not proof of identical test samples.
  return '';
}

function showModelComparison() {
  const keys = [...state.modelsSelected];
  if (keys.length < 2 || keys.length > MODEL_COMPARE_LIMIT) return toast(`请勾选 2 至 ${MODEL_COMPARE_LIMIT} 个模型进行对比`, 'error');
  const models = keys.map(key => state.models.find(m => m.key === key));
  if (models.some(m => !m)) return toast('所选模型已不在列表中，请重新勾选', 'error');

  const rows = [
    ['数据集', m => m.dataset?.name || '未记录'],
    ['验证方式', m => validationMethod(m.validation?.mode)],
    ['配方等权 MAE', m => recordedNumber(m.metrics?.group_MAE, 3, ' K')],
    ['逐行 MAE', m => recordedNumber(m.metrics?.MAE, 3, ' K')],
    ['RMSE', m => recordedNumber(m.metrics?.RMSE, 3, ' K')],
    ['R²', m => recordedR2(m.metrics)],
    ['训练配方数', m => recordedNumber(m.validation?.train_groups, 0, ' 组')],
    ['测试配方数', m => recordedNumber(m.validation?.test_groups, 0, ' 组')],
    ['重叠配方数', m => recordedNumber(m.validation?.overlap_groups, 0, ' 组')],
    ['模型键', m => m.key], ['数据路径', m => m.dataset?.path || '未记录'],
  ];
  $('model-compare-table').innerHTML = `<thead><tr><th scope="col">模型</th>${models.map(m => `<th scope="col">${escapeHtml(m.name || m.key)}</th>`).join('')}</tr></thead>
    <tbody>${rows.map(([label, get]) => `<tr><th scope="row">${label}</th>${models.map(m => `<td>${escapeHtml(get(m))}</td>`).join('')}</tr>`).join('')}</tbody>`;
  $('model-compare-note').textContent = modelComparisonNote(models);
  $('model-compare-dialog').showModal();
}

function showModelDetails(key) {
  const m = state.models.find(x => x.key === key);
  if (!m) return toast('未找到该模型', 'error');
  const dialog = $('model-dialog');
  dialog.dataset.key = m.key;
  $('model-dialog-title').textContent = m.name || m.key;
  $('model-dialog-body').innerHTML = renderModelEvaluation(m) + renderTrainingRecord(m);
  dialog.showModal();
}

async function handleDeleteModel(key) {
  if (!confirm(`删除模型 ${key} 及其文件？`)) return;
  try {
    const data = await fetchJson(API.deleteModel(key), { method: 'DELETE' });
    if (data.success) {
      toast('模型已删除', 'success');
      if (data.model_info) state.model = data.model_info;
      renderStatus();
      state.modelsSelected.delete(key);
      await Promise.all([loadModels(), refreshAllModelSelects()]);
    } else {
      throw new Error(data.error || '删除失败');
    }
  } catch (e) {
    toast(e.message, 'error');
  }
}

// ------------------------------------------------------------------
// Prediction
// ------------------------------------------------------------------

function quickPredict() {
  const formula = $('dash-formula').value.trim();
  if (!formula) { $('dash-formula').focus(); return toast('请输入化学式或元素质量比。'); }
  $('predict-input').value = formula;
  switchTab('predict');
  $('predict-input').focus();
  return handlePredict();
}

async function handlePredict() {
  if ($('btn-predict').disabled) return;
  const input = $('predict-input');
  const formula = input.value.trim();
  if (!formula) return toast('请输入化学式或元素质量比', 'error');
  if ($('predict-model').disabled && !$('predict-model').value) return toast('预测需要本地模型。可先训练，也可去样本馆查看数据记录。');

  const btn = $('btn-predict');
  setLoading(btn, true, '预测中');
  try {
    const modelKey = $('predict-model')?.value || undefined;
    const payload = { formula };
    if (modelKey) payload.model_key = modelKey;
    const result = await fetchJson(API.predict, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    renderPredictionResult(result);
    if (!result.error) {
      state.predictions = [result, ...state.predictions.filter(r => r.formula !== result.formula)].slice(0, 8);
      renderPredictionHistory();
      refreshStatus();
    }
  } catch (e) {
    $('predict-result').style.display = 'none';
    toast(e.message, 'error');
  } finally {
    setLoading(btn, false);
  }
}

function reliabilityBadge(level) {
  return level === '高' ? 'badge-success' : level === '中' ? 'badge-warning' : level === '低' ? 'badge-danger' : '';
}

function atomicPercentText(fractions) {
  return Object.entries(fractions || {}).map(([element, fraction]) =>
    `${element} ${recordedNumber(Number.isFinite(fraction) ? fraction * 100 : null, 2)}`
  ).join(' · ') || '未记录';
}

function renderPredictionResult(res) {
  const container = $('predict-result');
  if (res.error) {
    container.innerHTML = `<div class="result" role="alert"><p style="color:var(--danger)">${escapeHtml(res.error)}</p></div>`;
    container.style.display = 'block';
    return;
  }

  const r = res.reliability || {}, d = r.details || {};
  // Older responses could carry a neutral/proxy percentage without any measured training distance.
  const hasReference = Number.isFinite(d.nearest_distance_pp);
  const levelClass = reliabilityBadge(r.level);
  const score = Number.isFinite(r.score) ? Math.max(0, Math.min(100, r.score)) : null;
  const mass = res.input_basis === 'mass_ratio';

  container.innerHTML = `
    <div class="result">
      <div class="result-header">
        <div>
          <div class="result-formula">${mass ? '原始质量比：' : ''}${escapeHtml(res.formula)}</div>
          ${mass ? `<div class="prediction-model">换算原子百分比（at.%）：${escapeHtml(atomicPercentText(res.atomic_fractions))}</div>` : ''}
          <div class="prediction-model">模型：${escapeHtml(res.model)}</div>
        </div>
        <div style="text-align:right">
          <div class="result-tc" title="${escapeHtml(res.predicted_tc)} K">${formatMetric(res.predicted_tc, 2)} <span style="font-size:0.9rem;color:var(--muted)">K</span></div>
          <span class="badge ${levelClass}" style="margin-top:6px">启发式可靠度：${escapeHtml(r.level || '未评估')}${score === null ? '' : ` · ${formatMetric(score, 1)}`}</span>
        </div>
      </div>
      <details class="context-help prediction-details"><summary>查看预测依据</summary>
      <p>${escapeHtml(res.interpretation || r.reason || '预测 Tc 是模型估计值，不能证明超导性。')}</p>
      <p>启发式评分不是实验成功概率，树间离散范围不是经校准的置信区间。</p>
      ${score === null ? '' : `<div class="reliability-meter" role="meter" aria-label="启发式可靠度评分" aria-valuenow="${score}" aria-valuemin="0" aria-valuemax="100"><div style="width:${score}%"></div></div>`}
      ${metricRow([
        ['训练邻近度', recordedNumber(hasReference ? d.training_proximity : null, 1, '%')],
        ['最近训练配方距离', recordedNumber(d.nearest_distance_pp, 3, ' 个百分点')],
        ['用于比较的最近配方数', recordedNumber(d.neighbor_count, 0, ' 个')],
      ])}
      <p>${hasReference ? '只对照本模型实际用于训练的不同配方。各元素原子百分比的绝对差之和除以 2，即为距离（百分点）；邻近度由最近最多 5 个配方的平均距离换算。最近距离为 0 只表示归一化原子分数在 12 位小数精度下相同，不代表 Tc 相同。' : escapeHtml(r.proximity_note || '未记录可用的训练配方参照，无法计算邻近度。')}</p>
      ${metricRow([
        ['树间标准差', recordedNumber(d.ensemble_std, 3, ' K')],
        ...(r.confidence_interval ? [['树间离散范围（±1.96σ）', r.confidence_interval]] : []),
        ['模型 R²', recordedNumber(d.model_r2)], ['模型 RMSE', recordedNumber(d.rmse, 3, ' K')],
      ])}</details>
    </div>
  `;
  container.style.display = 'block';
}

function renderPredictionHistory() {
  $('prediction-history').hidden = !state.predictions.length;
  $('history-list').innerHTML = state.predictions.map(r => `<button type="button" class="history-item" data-formula="${escapeHtml(r.formula)}" data-target="predict-input">${escapeHtml(r.formula)}<span>${formatMetric(r.predicted_tc, 2)} K</span></button>`).join('');
}

function parseBatchInput(raw) {
  // Keep a ratio (even a malformed one) intact for the service to interpret.
  return raw.split(/[\r\n]+/).flatMap(line => /[:：=＝]/.test(line) ? [line] : line.split(/[,，;；]+/))
    .map(s => s.trim()).filter(Boolean);
}

function updateBatchCount() {
  const count = parseBatchInput($('batch-input').value).length;
  $('batch-count').textContent = count ? `已输入 ${count} 条组成` : '0 条';
}

async function handleBatchPredict() {
  if ($('btn-batch-predict').disabled) return;
  const area = $('batch-input');
  const raw = area.value.trim();
  if (!raw) return toast('请输入化学式或元素质量比列表', 'error');
  if ($('batch-model').disabled && !$('batch-model').value) return toast('请先训练或加载本地模型，配方会保留在这里。');

  const formulas = parseBatchInput(raw);
  if (!formulas.length) return toast('未找到可提交的组成', 'error');
  if (formulas.length > 1000) return toast('一次最多预测 1000 条组成，请分批提交。', 'error');

  const btn = $('btn-batch-predict');
  setLoading(btn, true, '批量预测中');
  $('batch-result').style.display = 'none';
  $('batch-progress').hidden = false;
  $('batch-progress-bar').value = 0;
  $('batch-progress-text').textContent = '准备预测 · 预计剩余：估算中';
  const started = performance.now();
  try {
    const modelSelect = $('batch-model');
    const modelKey = modelSelect.value || undefined;
    const requestedModel = modelKey ? { model_key: modelKey, model: modelSelect.selectedOptions?.[0]?.text } : {};
    const results = [];
    for (let offset = 0; offset < formulas.length; offset += 10) {
      const batch = formulas.slice(offset, offset + 10);
      const payload = { formulas: batch };
      if (modelKey) payload.model_key = modelKey;
      const data = await fetchJson(API.batchPredict, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload), timeout: 300000 });
      if (data.error) throw new Error(data.error);
      if (!Array.isArray(data.results) || data.results.length !== batch.length) throw new Error('返回条数与提交的组成数量不符，无法对应输入序号。');
      results.push(...data.results.map((result, index) => ({
        ...(!result?.model_key ? requestedModel : {}), ...result, formula: batch[index],
      })));
      const elapsed = (performance.now() - started) / 1000;
      const remaining = elapsed / results.length * (formulas.length - results.length);
      $('batch-progress-bar').value = results.length / formulas.length * 100;
      $('batch-progress-text').textContent = `${results.length}/${formulas.length} · 已用 ${duration(elapsed)} · ${etaText(remaining)}`;
    }
    renderBatchResults(results);
    $('batch-progress').hidden = true;
    refreshStatus();
  } catch (e) {
    $('batch-result').style.display = 'none';
    $('batch-progress-text').textContent = `预测中断：${e.message}`;
    toast(e.message, 'error');
  } finally {
    setLoading(btn, false);
  }
}

function batchNumber(value) {
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (typeof value !== 'string') return null;
  const decimal = /^[-+]?(\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?$/i.exec(value.trim());
  if (!decimal) return null;
  const n = Number(decimal[0]);
  // A nonzero decimal outside the representable range isn't a measured zero.
  return Number.isFinite(n) && (n !== 0 || !/[1-9]/.test(decimal[1])) ? n : null;
}

function indexedBatchRows(results) {
  return results.map((result, i) => ({ result, number: i + 1, tc: result.error ? null : batchNumber(result.predicted_tc) }));
}

function compareBatchTc(a, b) {
  if (a.tc === b.tc) return a.number - b.number;
  if (a.tc === null) return 1;
  if (b.tc === null) return -1;
  return b.tc - a.tc;
}

const batchFailure = result => result.error || '未返回有效的预测 Tc';

function batchTableRow({ result, number, tc }) {
  const formula = escapeHtml(result.formula), reliability = result.reliability;
  const cells = tc === null ? `<td colspan="3" class="batch-failure">${escapeHtml(batchFailure(result))}</td>` : `
    <td><strong>${recordedNumber(tc, 2)}</strong> K</td>
    <td><span class="badge ${reliabilityBadge(reliability?.level)}">${escapeHtml(reliability?.level || '-')}</span></td>
    <td>${formatMetric(batchNumber(reliability?.score), 1)}</td>`;
  return `<tr><td>${number}</td><td>${formula}</td>${cells}</tr>`;
}

function renderBatchResults(results) {
  state.batchResults = results;
  const container = $('batch-result');
  if (!results.length) { container.innerHTML = ''; container.style.display = 'none'; return; }

  const rows = indexedBatchRows(results), valid = rows.filter(row => row.tc !== null);
  const top = valid.sort(compareBatchTc).slice(0, 10);
  const max = Math.max(top[0]?.tc ?? 0, 1);
  const chart = top.map(({ result, number, tc }) => `<div class="comparison-row"><span class="comparison-name" data-full-name>#${number} ${escapeHtml(result.formula)}</span><div class="comparison-track"><div class="comparison-bar" style="width:${Math.max(0, tc) / max * 100}%"></div></div><span class="comparison-value">${recordedNumber(tc, 2)} K</span></div>`).join('');
  container.innerHTML = `
    <div class="batch-summary">本批：<strong>${valid.length}</strong> 条成功 · ${rows.length - valid.length} 条失败${top.length ? ` · 最高 Tc <strong>${recordedNumber(top[0].tc, 2)} K</strong>` : ''}</div>
    <div class="batch-options">
    <details id="batch-filters" class="context-help batch-filters"><summary>筛选结果</summary>
      <div class="batch-filter-fields">
        <div class="form-group"><label for="batch-filter-min">最低预测 Tc（K）</label><input id="batch-filter-min" type="text" inputmode="decimal" placeholder="不限" aria-describedby="batch-filter-error"></div>
        <div class="form-group"><label for="batch-filter-status">状态</label><select id="batch-filter-status"><option value="all">全部</option><option value="success">成功</option><option value="failure">失败</option></select></div>
        <div class="form-group"><label for="batch-filter-order">排序</label><select id="batch-filter-order"><option value="input">按输入顺序</option><option value="tc-desc">预测 Tc 降序</option></select></div>
        <button type="button" id="btn-clear-batch-filters" class="text-button">清除筛选</button>
      </div>
      <p id="batch-filter-error" class="batch-failure" role="status"></p>
    </details>
    ${chart ? `<details class="context-help batch-ranking"><summary>本批预测 Tc 排名 · Top ${top.length}（K）</summary><div class="chart-wrap">${chart}</div></details>` : ''}
    </div>
    <div class="batch-toolbar"><span id="batch-view-count" role="status">当前 ${rows.length} / ${rows.length} 条</span>
      <div class="batch-exports"><button type="button" class="btn btn-secondary btn-sm" id="btn-export-batch">导出全部 CSV</button>
        <button type="button" class="btn btn-secondary btn-sm" id="btn-export-batch-view" aria-label="导出当前 CSV，按所见行与顺序" hidden>导出当前 CSV</button></div>
    </div>
    <div class="table-scroll"><table class="data-table" aria-label="批量预测结果">
      <thead><tr><th>输入序号</th><th>输入组成</th><th>Tc (K)</th><th>可靠度</th><th>评分</th></tr></thead>
      <tbody id="batch-rows">${rows.map(batchTableRow).join('')}</tbody>
    </table></div>`;

  const min = $('batch-filter-min'), status = $('batch-filter-status'), order = $('batch-filter-order');
  const exportView = $('btn-export-batch-view');
  let visible = rows;
  function updateView() {
    const raw = min.value.trim(), threshold = batchNumber(raw);
    const invalid = raw !== '' && (threshold === null || threshold < 0);
    min.setAttribute('aria-invalid', String(invalid));
    $('batch-filter-error').textContent = invalid ? '最低预测 Tc 请输入非负的有限数值，或留空。' : '';
    visible = invalid ? [] : rows.filter(({ tc }) => (status.value !== 'success' || tc !== null)
      && (status.value !== 'failure' || tc === null) && (threshold === null || (tc !== null && tc >= threshold)));
    if (order.value === 'tc-desc') visible.sort(compareBatchTc);
    // Replace only the table body: the disclosure, focused control and input caret stay in place.
    $('batch-rows').innerHTML = visible.map(batchTableRow).join('') || `<tr><td colspan="5" class="empty">${invalid ? '请先更正最低预测 Tc。' : '没有符合条件的结果。'}</td></tr>`;
    $('batch-view-count').textContent = `当前 ${visible.length} / ${rows.length} 条`;
    exportView.hidden = !raw && status.value === 'all' && order.value === 'input';
    exportView.disabled = !visible.length;
  }
  min.addEventListener('input', updateView);
  status.addEventListener('change', updateView);
  order.addEventListener('change', updateView);
  $('btn-clear-batch-filters').addEventListener('click', () => {
    min.value = ''; status.value = 'all'; order.value = 'input'; updateView();
  });
  $('btn-export-batch').addEventListener('click', () => exportBatchCsv(rows));
  exportView.addEventListener('click', () => exportBatchCsv(visible, true, rows));
  container.style.display = 'block';
}

function csvCell(value) {
  const text = String(value ?? '');
  // Prevent spreadsheet formula execution when exported user input is opened.
  const safe = /^(?:\s*[=+\-@]|[\t\r\n])/.test(text) ? `'${text}` : text;
  return `"${safe.replace(/"/g, '""')}"`;
}

function isMassRatioRow({ formula, input_basis }) {
  // Even on failure, an element followed by ':' (or 'Ga/In=…') starts a mass declaration, not a formula.
  return input_basis === 'mass_ratio' || /^\s*[A-Z][a-z]?\s*(?:[:：]|[/／].*[=＝])/.test(formula);
}

function exportBatchCsv(entries = indexedBatchRows(state.batchResults), currentView = false, allRows = entries) {
  if (!entries.length) return;
  // A filtered view keeps the schema of the whole batch, even if all ratio rows are hidden.
  const inputColumn = allRows.some(({ result }) => isMassRatioRow(result)) ? 'composition' : 'formula';
  const rows = [[inputColumn, 'predicted_tc_K', 'reliability_level', 'reliability_score', 'error', 'input_index', 'model_key', 'model'],
    ...entries.map(({ result: r, number, tc }) => {
      const score = r.reliability?.score;
      const prediction = tc === null ? [null, null, null, batchFailure(r)]
        : [r.predicted_tc, r.reliability?.level, batchNumber(score) === null ? null : score, null];
      return [r.formula, ...prediction, number, r.model_key, r.model];
    })];
  const blob = new Blob(['\uFEFF' + rows.map(row => row.map(csvCell).join(',')).join('\r\n')], { type: 'text/csv;charset=utf-8;' });
  downloadBlob(blob, `LMSC_predictions${currentView ? '_view' : ''}_${new Date().toISOString().slice(0, 10)}.csv`);
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ------------------------------------------------------------------
// Training
// ------------------------------------------------------------------

async function handleTrain(quick = false) {
  if ($('btn-train').disabled || $('btn-dash-train').disabled) return;
  if (!quick) {
    const options = $('train-tree-options');
    const invalid = options.querySelector('input:invalid');
    if (invalid) { options.open = true; invalid.focus(); invalid.reportValidity(); return; }
  }
  const payload = quick ? {
    model_type: 'ET', n_estimators: 300, min_samples_split: 2, min_samples_leaf: 1,
    dataset_id: null, display_name: $('dash-train-name').value.trim(),
    validation_mode: 'composition', auto_tune: false,
  } : {
    validation_mode: $('train-validation-mode').value, auto_tune: $('train-auto-tune').checked,
    model_type: $('train-algo').value,
    n_estimators: Number($('train-estimators').value),
    max_depth: $('train-max-depth').value ? Number($('train-max-depth').value) : null,
    min_samples_split: Number($('train-min-split').value || 2),
    min_samples_leaf: Number($('train-min-leaf').value || 1),
    dataset_id: $('train-dataset').value || null,
    display_name: $('train-name').value.trim(),
  };

  const btn = $('btn-train');
  setLoading(btn, true, '训练中');
  setLoading($('btn-dash-train'), true, '训练中');
  $('train-progress').hidden = false;
  $('dash-train-progress').hidden = false;
  $('dash-train-result').textContent = '';
  $('dash-train-details').hidden = true;
  $('dash-train-stage').textContent = $('train-stage').textContent = '提交训练任务';
  $('dash-train-percent').textContent = $('train-percent').textContent = '0%';
  $('dash-train-bar').value = $('train-progress-bar').value = 0;
  $('train-result').style.display = 'none';
  try {
    const data = await fetchJson(API.trainingJobs, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    let job;
    do {
      await sleep(1000);
      job = await fetchJson(API.trainingJob(data.job_id));
      $('train-stage').textContent = job.stage;
      $('train-percent').textContent = `${job.progress}%`;
      $('train-progress-bar').value = job.progress;
      const detail = job.elapsed_seconds != null ? ` · 已用 ${duration(job.elapsed_seconds)} · ${etaText(job.eta_seconds)}` : '';
      $('train-stage').textContent = job.stage + detail;
      $('dash-train-stage').textContent = job.stage + detail;
      $('dash-train-percent').textContent = `${job.progress}%`;
      $('dash-train-bar').value = job.progress;
    } while (job.status === 'running');
    if (job.status === 'completed') {
      const info = job.result;
      state.model = { ...info, loaded: true, key: info.model_key };
      renderStatus();
      renderTrainResult(info);
      $('train-progress').hidden = $('dash-train-progress').hidden = true;
      $('dash-train-result').textContent = `${info.name} 已加载 · ${validationMethod(info.validation?.mode)} · 配方等权 MAE ${recordedNumber(info.metrics?.group_MAE, 3, ' K')}`;
      $('dash-train-details').hidden = false;
      await Promise.all([refreshStatus(), refreshAllModelSelects(), loadModels()]);
      toast(`训练完成: ${info.name}`, 'success');
    } else {
      throw new Error(job.error || '训练失败');
    }
  } catch (e) {
    $('train-stage').textContent = `训练状态：${e.message}`;
    $('dash-train-stage').textContent = `训练状态：${e.message}`;
    toast(e.message, 'error');
  } finally {
    setLoading(btn, false);
    setLoading($('btn-dash-train'), false);
  }
}

function validationMethod(mode) {
  return mode === 'composition' ? '按配方分组留出' : mode === 'row' ? '按行随机留出' : '未记录';
}

function renderTuning(tuning, hyperparameters) {
  const status = tuning?.status;
  if (!['selected', 'off', 'insufficient_groups'].includes(status)) return '<p class="research-note">自动比较树参数：未记录</p>';
  const label = status === 'selected' ? '已选择' : status === 'off' ? '未启用' : '已跳过（训练配方少于 6 组）';
  const maxFeatures = value => escapeHtml(value === null ? '全部特征（None）' : value ?? '未记录');
  // JSON numbers cannot distinguish sklearn's integer 1 (one feature) from float 1.0 (all features).
  const featureCount = n => Number.isInteger(n) && n > 0 ? `（${n} 个候选特征）` : '';
  let comparison = '';
  if (status === 'selected') {
    const rows = (Array.isArray(tuning.candidates) ? tuning.candidates : []).map(c => `<tr><td>${maxFeatures(c?.max_features)}${featureCount(c?.features_per_split)}</td><td>${recordedNumber(c?.group_MAE, 3, ' K')}</td></tr>`).join('');
    comparison = `<p>仅用训练集内的配方做 ${recordedNumber(tuning.folds, 0, ' 折')} 分组验证，每次试训 ${recordedNumber(tuning.pilot_trees, 0, ' 棵树')}。以下误差只用于选择参数，不是最终测试误差。</p>
      ${rows ? `<table class="data-table"><thead><tr><th scope="col">候选 max_features</th><th scope="col">训练集内配方等权 MAE</th></tr></thead><tbody>${rows}</tbody></table>` : '<p>候选结果：未记录</p>'}`;
  }
  const used = status !== 'selected' && tuning.selected == null ? hyperparameters?.max_features : tuning.selected;
  return `<details class="context-help"><summary>自动比较树参数：${label}</summary><p>最终模型每次分裂考虑的特征参数（max_features）：<code>${maxFeatures(used)}</code>${featureCount(tuning.features_per_split)}</p>${comparison}</details>`;
}

function renderModelEvaluation(info) {
  const v = info.validation, m = info.metrics || {};
  const method = validationMethod(v?.mode);
  const hasSplit = method !== '未记录' || [v?.train_groups, v?.test_groups, v?.overlap_groups].some(Number.isFinite);
  const split = hasSplit ? `验证方式：${method} · 训练配方：${recordedNumber(v?.train_groups, 0, ' 组')} · 测试配方：${recordedNumber(v?.test_groups, 0, ' 组')} · 重叠配方：${recordedNumber(v?.overlap_groups, 0, ' 组')}` : '验证方式：未记录';
  return `<h4>${method === '未记录' ? '模型评估指标' : '最终留出测试集的误差'}</h4>
    ${metricRow([
      ['配方等权 MAE', recordedNumber(m.group_MAE, 3, ' K')], ['逐行 MAE', recordedNumber(m.MAE, 3, ' K')],
      ['RMSE', recordedNumber(m.RMSE, 3, ' K')], ['R²', recordedR2(m)],
    ])}
    <p class="validation-summary">${split}</p>`;
}

function renderTrainingRecord(info) {
  const train = info.train_info || info, v = info.validation;
  const hpRows = Object.entries(info.hyperparameters || {}).map(([k, val]) => `<tr><td>${escapeHtml(k)}</td><td>${escapeHtml(val === null ? 'None' : val ?? '未记录')}</td></tr>`).join('');
  return `<details class="context-help"><summary>训练参数与来源</summary>
    <p>MAE 是预测与记录值的平均绝对误差（K）。配方等权先在配方内平均，再对不同配方平均；逐行 MAE 对每条记录平均。RMSE 是均方根误差。${v?.mode === 'row' ? '按行留出时，同一配方可同时出现在训练集和测试集。' : ''}</p>
    ${renderTuning(info.tuning, info.hyperparameters)}
    <p>模型键：<code>${escapeHtml(info.model_key ?? info.key)}</code><br>创建时间：${escapeHtml(String(info.created_at || '未记录').replace('T', ' ').slice(0, 19))}<br>数据集：${escapeHtml(info.dataset?.name || '未记录')} ${escapeHtml(info.dataset?.path)}</p>
    <p>训练 / 测试行数：${recordedNumber(train.n_samples_train, 0)} / ${recordedNumber(train.n_samples_test, 0)} · 耗时：${recordedNumber(train.train_time, 2, ' s')}</p>
    <p>配方分组精度（原子分数）：${recordedNumber(v?.group_decimals, 0, ' 位小数')} · 划分种子：${recordedNumber(v?.seed, 0)}</p>
    ${info.file_size != null ? `<p>特征数：${recordedNumber(info.feature_count || null, 0)} · 文件大小：${escapeHtml(formatBytes(info.file_size))}</p>` : ''}
    ${hpRows ? `<table class="data-table"><thead><tr><th>超参数</th><th>值</th></tr></thead><tbody>${hpRows}</tbody></table>` : ''}
    </details>`;
}

function renderTrainResult(info) {
  $('train-result').innerHTML = `<div class="result">
    <div class="result-header"><div class="result-formula" data-full-name>${escapeHtml(info.name)}</div></div>
    ${renderModelEvaluation(info)}${renderTrainingRecord(info)}</div>`;
  $('train-result').style.display = 'block';
}

// ------------------------------------------------------------------
// Datasets
// ------------------------------------------------------------------

async function loadDatasets() {
  try {
    const data = await fetchJson(API.datasets);
    state.datasets = data.datasets || [];
    const builtin = state.datasets.find(ds => ds.builtin);
    $('dashboard-dataset-info').textContent = builtin && builtin.rows != null
      ? `默认数据：LM-based-SC · ${builtin.rows.toLocaleString()} 条记录`
      : '默认数据：LM-based-SC · 数据不可用';
    renderDatasets();
    populateDatasetSelects();
    populateAnalysisDatasets();
  } catch (e) {
    $('dashboard-dataset-info').textContent = '默认数据：LM-based-SC · 数据不可用';
    console.error(e);
  }
}

function populateAnalysisDatasets() {
  const select = $('analysis-dataset');
  if (!select) return;
  const current = select.value || 'builtin';
  select.innerHTML = '';
  (state.datasets.length ? state.datasets : [{ id: 'builtin', name: 'LM-based 基础数据集' }]).forEach(ds => {
    const option = document.createElement('option');
    option.value = ds.id;
    option.textContent = ds.name;
    select.appendChild(option);
  });
  select.value = [...select.options].some(o => o.value === current) ? current : 'builtin';
}

const analysisCharts = {};
function renderAnalysisBars(id, rows, unit = '') {
  const container = $(id);
  analysisCharts[id] = { rows, unit };
  const button = document.querySelector?.(`.analysis-download[data-chart="${id}"]`);
  if (button) button.disabled = !rows.length;
  if (!rows.length) { container.textContent = '当前条件下没有数据。'; return; }
  const max = Math.max(...rows.map(row => Number(row.count)), 1);
  container.innerHTML = rows.map(row => `<div class="comparison-row"><span class="comparison-name" data-full-name>${escapeHtml(row.label)}</span><div class="comparison-track"><div class="comparison-bar" style="width:${Math.max(0, Number(row.count)) / max * 100}%"></div></div><span class="comparison-value">${formatMetric(row.count, 0)}${unit}</span></div>`).join('');
}

function downloadAnalysisChart(id) {
  const chart = analysisCharts[id];
  if (!chart?.rows.length) return;
  const titles = { 'analysis-tc': 'Tc 分布（K）', 'analysis-elements': '元素出现频次', 'analysis-components': '化学式元素数量', 'analysis-batch': '批量预测 Tc（K）' };
  const rows = chart.rows, max = Math.max(...rows.map(r => Number(r.count)), 1);
  const height = 105 + rows.length * 32;
  const subtitle = id === 'analysis-batch' ? '当前会话' : $('analysis-status').textContent;
  const bars = rows.map((r, i) => {
    const y = 80 + i * 32, width = Math.max(0, Number(r.count)) / max * 430;
    return `<text x="160" y="${y + 12}" text-anchor="end" font-size="13" fill="#40546a">${escapeHtml(r.label)}</text><rect x="175" y="${y}" width="430" height="16" rx="8" fill="#edf1f5"/><rect x="175" y="${y}" width="${width}" height="16" rx="8" fill="#078b91"/><text x="615" y="${y + 12}" font-size="13" fill="#40546a">${escapeHtml(formatMetric(r.count, 2) + chart.unit)}</text>`;
  }).join('');
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="760" height="${height}" viewBox="0 0 760 ${height}"><rect width="100%" height="100%" fill="white"/><g font-family="Arial, sans-serif"><text x="30" y="30" font-size="19" font-weight="bold" fill="#1d2b40">${escapeHtml(titles[id])}</text><text x="30" y="54" font-size="12" fill="#68788e">${escapeHtml(subtitle)}</text>${bars}</g></svg>`;
  const url = URL.createObjectURL(new Blob([svg], { type: 'image/svg+xml;charset=utf-8' }));
  const link = document.createElement('a');
  link.href = url; link.download = `LMSC_${id}.svg`; document.body.appendChild(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

let analysisRequest = 0;
async function loadDatasetAnalysis() {
  invalidateDatasetPlots();
  const request = analysisRequest, id = $('analysis-dataset').value || 'builtin';
  const threshold = $('analysis-threshold').valueAsNumber;
  if (!Number.isFinite(threshold) || threshold < 0) return toast('请输入非负 Tc 阈值', 'error');
  $('analysis-status').textContent = '正在分析数据集';
  try {
    const data = await fetchJson(`/api/dataset/${encodeURIComponent(id)}/analysis?threshold=${encodeURIComponent(threshold)}`, { timeout: 120000 });
    if (request !== analysisRequest) return;
    const selection = `${data.name} · Tc ≥ ${threshold} K`;
    $('analysis-status').textContent = data.count ? `${selection} · ${data.count} 条记录 · Tc ${formatMetric(data.min, 2)}–${formatMetric(data.max, 2)} K · 平均 ${formatMetric(data.mean, 2)} K` : `${selection} · 没有符合阈值的记录。`;
    renderAnalysisBars('analysis-tc', data.histogram);
    renderAnalysisBars('analysis-elements', data.elements);
    renderAnalysisBars('analysis-components', data.components);
  } catch (e) {
    if (request !== analysisRequest) return;
    $('analysis-status').textContent = e.message;
    ['analysis-tc', 'analysis-elements', 'analysis-components'].forEach(id => { $(id).textContent = '分析不可用'; });
  }
}

function renderAnalysisBatch() {
  const valid = indexedBatchRows(state.batchResults).filter(row => row.tc !== null);
  if (!valid.length) {
    delete analysisCharts['analysis-batch'];
    const button = document.querySelector('.analysis-download[data-chart="analysis-batch"]');
    if (button) button.disabled = true;
    $('analysis-batch').innerHTML = '暂无批量结果。<button class="text-button" type="button" data-open-tab="batch">前往批量预测 →</button>';
    return;
  }
  const rows = valid.sort(compareBatchTc).slice(0, 10).map(({ result, tc }) => ({ label: result.formula, count: tc }));
  renderAnalysisBars('analysis-batch', rows, ' K');
}

function renderDatasets() {
  const tbody = $('datasets-body');
  if (!state.datasets.length) {
    tbody.innerHTML = `<tr><td colspan="5" class="empty">暂无数据集</td></tr>`;
    return;
  }
  tbody.innerHTML = state.datasets.map(ds => `
    <tr>
      <td><span class="list-name" data-full-name>${escapeHtml(ds.name)}</span> ${ds.builtin ? '<span class="badge badge-success">基础数据</span>' : ''}${ds.available === false ? ' <span class="badge badge-danger">文件缺失</span>' : ''}</td>
      <td>${ds.rows ?? '-'}</td>
      <td>${ds.valid_rows ?? '-'}</td>
      <td>${ds.created_at?.slice(0, 10) || '-'}</td>
      <td>
        <button class="btn btn-secondary btn-sm dataset-detail-button" data-id="${escapeHtml(ds.id)}">详情</button>
        ${ds.builtin ? '' : `<button class="btn btn-secondary btn-sm dataset-delete-button" data-id="${escapeHtml(ds.id)}">删除</button>`}
      </td>
    </tr>
  `).join('');
}

function populateDatasetSelects() {
  const selects = ['train-dataset', 'workflow-dataset'];
  selects.forEach(id => {
    const sel = $(id);
    if (!sel) return;
    const current = sel.value;
    sel.innerHTML = '<option value="">LM 基础数据</option>';
    state.datasets.filter(ds => !ds.builtin).forEach(ds => {
      const opt = document.createElement('option');
      opt.value = ds.id;
      opt.textContent = `${ds.name} (${ds.rows} 行)`;
      sel.appendChild(opt);
    });
    sel.value = current;
  });
}

function initUpload() {
  const zone = $('dropzone');
  const input = $('dataset-file');
  if (!zone || !input) return;

  zone.addEventListener('click', () => input.click());
  zone.addEventListener('keydown', e => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); }
  });
  zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('dragover'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('dragover');
    if (e.dataTransfer.files.length) input.files = e.dataTransfer.files;
    updateDropzoneText();
  });
  input.addEventListener('change', updateDropzoneText);
}

function updateDropzoneText() {
  const input = $('dataset-file');
  const zone = $('dropzone-text');
  if (input.files && input.files[0]) {
    zone.innerHTML = `<strong>${escapeHtml(input.files[0].name)}</strong><br><span style="font-size:0.85rem">${formatBytes(input.files[0].size)} · 点击或拖拽替换文件</span>`;
    $('upload-status').textContent = '文件已选择';
  }
}

async function handleUpload() {
  const input = $('dataset-file');
  const nameInput = $('dataset-name');
  if (!input.files || !input.files[0]) return toast('请选择文件', 'error');

  const form = new FormData();
  form.append('file', input.files[0]);
  form.append('name', nameInput.value.trim() || input.files[0].name);

  const btn = $('btn-upload');
  setLoading(btn, true, '校验中');
  $('upload-status').textContent = '正在读取并逐行校验';
  try {
    const data = await fetchJson(API.uploadDataset, {
      method: 'POST',
      body: form,
      timeout: 120000,
    });
    if (data.success) {
      toast('数据集上传成功', 'success');
      input.value = '';
      $('dropzone-text').innerHTML = '点击或拖拽 CSV / Excel 文件至此';
      nameInput.value = '';
      $('upload-status').textContent = `${data.dataset.name} · ${data.dataset.rows} 行 · 已导入`;
      await loadDatasets();
    } else {
      throw new Error(data.error || '上传失败');
    }
  } catch (e) {
    $('upload-status').textContent = e.message;
    toast(e.message, 'error');
  } finally {
    setLoading(btn, false);
  }
}

let datasetDetail = { id: null, page: 1, total: 0, pageSize: 20 };
function renderDescriptionMarkdown(markdown) {
  // The local README uses a small Markdown subset. Escape before formatting;
  // links are shown as labels, never interpreted as untrusted HTML or URLs.
  const inline = value => escapeHtml(value)
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  let inList = false;
  const output = [];
  for (const raw of String(markdown || '').split('\n')) {
    const line = raw.trim();
    const item = line.match(/^-\s+(.+)/);
    if (item) {
      if (!inList) { output.push('<ul>'); inList = true; }
      output.push(`<li>${inline(item[1])}</li>`);
      continue;
    }
    if (inList) { output.push('</ul>'); inList = false; }
    const heading = line.match(/^#{1,3}\s+(.+)/);
    if (heading) output.push(`<h4>${inline(heading[1])}</h4>`);
    else if (line) output.push(`<p>${inline(line)}</p>`);
  }
  if (inList) output.push('</ul>');
  return output.join('');
}
async function previewDataset(id, page = 1) {
  try {
    const data = await fetchJson(`${API.previewDataset(encodeURIComponent(id))}?page=${page}`);
    if (!data.success) throw new Error(data.error);
    const rows = (data.preview || []).map(row => `<tr>${Object.values(row).map(v => `<td>${escapeHtml(v ?? '')}</td>`).join('')}</tr>`).join('');
    const cols = Object.keys(data.preview[0] || {}).map(c => `<th>${escapeHtml(c)}</th>`).join('');
    const stats = data.stats || {};
    datasetDetail = { id, page: data.page, total: data.total, pageSize: data.page_size };
    $('dataset-list-view').hidden = true;
    $('dataset-detail-view').hidden = false;
    $('dataset-detail-title').textContent = data.info.name;
    $('dataset-detail-path').textContent = data.info.file_path || '';
    $('dataset-detail-summary').textContent = `${stats.count} 行 · Tc ${formatMetric(stats.min, 2)}–${formatMetric(stats.max, 2)} K · 平均 ${formatMetric(stats.mean, 2)} K`;
    $('dataset-detail-description').innerHTML = renderDescriptionMarkdown(data.description);
    $('dataset-detail-head').innerHTML = `<tr>${cols}</tr>`;
    $('dataset-detail-body').innerHTML = rows || '<tr><td class="empty">没有数据</td></tr>';
    $('dataset-page').textContent = `第 ${data.page} / ${Math.max(1, Math.ceil(data.total / data.page_size))} 页`;
    $('dataset-prev').disabled = data.page <= 1;
    $('dataset-next').disabled = data.page * data.page_size >= data.total;
    window.scrollTo(0, 0);
  } catch (e) {
    toast(e.message, 'error');
  }
}

async function deleteDataset(id) {
  if (!confirm('删除该数据集及其本地文件？')) return;
  try {
    const data = await fetchJson(API.deleteDataset(id), { method: 'DELETE' });
    if (data.success) {
      toast('已删除', 'success');
      loadDatasets();
    } else {
      throw new Error(data.error);
    }
  } catch (e) {
    toast(e.message, 'error');
  }
}

// ------------------------------------------------------------------
// Workflow / screening
// ------------------------------------------------------------------

async function handleRunTask(taskName) {
  if (state.task.timer) {
    clearInterval(state.task.timer);
    state.task.timer = null;
  }

  const params = {};
  let body = {};

  if (taskName === 'alloy_predict') {
    const elements = $('workflow-elements').value.trim();
    if (!elements) return toast('请输入目标元素', 'error');
    params.elements = elements.split(/[,\s]+/).filter(Boolean);
    params.num_elements = parseInt($('workflow-num-elements').value) || 3;
    params.num_formulas = parseInt($('workflow-num-formulas').value) || 500;
    params.num_workers = Math.min(4, machineResources?.logical_cpus || 1);
    params.stability_check = $('workflow-stability').checked;
    params.model_key = $('workflow-model').value || undefined;
    params.dataset_id = $('workflow-dataset').value || undefined;
    body = { task_name: 'alloy_predict', params };
  } else {
    body = { task_name: taskName, params: {} };
  }

  const btn = $(`btn-${taskName}`);
  setLoading(btn, true, '启动中');
  $('workflow-log').textContent = '等待启动\n';
  $('workflow-progress').textContent = '正在启动 · 预计剩余：估算中';
  $('workflow-result').style.display = 'none';

  try {
    const data = await fetchJson(API.runTask, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    state.task.id = data.task_id;
    state.task.name = taskName;
    state.task.started = performance.now();
    toast(`任务已启动：${data.task_id}`, 'success');
    startPolling();
  } catch (e) {
    toast(e.message, 'error');
  } finally {
    setLoading(btn, false);
  }
}

function startPolling() {
  const log = $('workflow-log');
  log.textContent = '正在筛选\n';
  state.task.timer = setInterval(async () => {
    try {
      const data = await fetchJson(API.taskStatus(state.task.id));
      const p = data.progress || {};
      const amount = p.total != null ? `${p.completed}/${p.total} 组 · ` : '';
      $('workflow-progress').textContent = `${amount}已用 ${duration((performance.now() - state.task.started) / 1000)} · ${etaText(p.eta_seconds)}`;
      const rawStatus = data.status || 'running';
      if (rawStatus.startsWith('completed')) log.textContent = '筛选完成';
      else if (rawStatus.startsWith('failed') || rawStatus.startsWith('timeout')) log.textContent = rawStatus;
      else if (rawStatus.startsWith('stopped')) log.textContent = '任务已停止';
      else log.textContent = '正在筛选';
      log.scrollTop = log.scrollHeight;

      if (data.status && (data.status.startsWith('completed') || data.status.startsWith('failed') || data.status.startsWith('timeout'))) {
        clearInterval(state.task.timer);
        state.task.timer = null;
        if (data.status.startsWith('completed')) {
          toast('任务完成', 'success');
          loadTaskResult(state.task.name);
        } else {
          toast('任务失败/超时', 'error');
        }
      }
    } catch (e) {
      $('workflow-progress').textContent = `查询进度失败：${e.message}`;
      log.textContent += `\n查询失败: ${e.message}`;
    }
  }, 2000);
}

async function loadTaskResult(taskName) {
  try {
    const data = await fetchJson(API.taskResult(taskName));
    if (!data.ready) {
      $('workflow-result').innerHTML = `<p style="color:var(--danger)">${data.error}</p>`;
      $('workflow-result').style.display = 'block';
      return;
    }
    const rows = (data.top10 || []).map((r, i) => `<tr>
      <td>${i + 1}</td>
      <td>${escapeHtml(r.Elements || r.elements || r.formula || '-')}</td>
      <td><strong>${r.Predicted_Tc?.toFixed?.(2) ?? r.Predicted_Tc}</strong></td>
      <td>${r.stability_variance?.toFixed?.(2) ?? '-'}</td>
    </tr>`).join('');

    $('workflow-result').innerHTML = `
      <div class="panel-title">Top 10 候选 <a class="btn btn-secondary" style="padding:6px 12px;font-size:0.8rem" href="${API.taskDownload(taskName)}">下载 CSV</a></div>
      <table class="data-table">
        <thead><tr><th>#</th><th>Formula</th><th>Predicted Tc</th><th>Stability</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
      <p style="color:var(--muted);font-size:0.82rem;margin-top:8px">共 ${data.total} 条结果 · ${data.file}</p>
    `;
    $('workflow-result').style.display = 'block';
  } catch (e) {
    console.error(e);
  }
}

function stopTask() {
  if (!state.task.id) return;
  fetch(API.stopTask(state.task.id), { method: 'POST' });
  if (state.task.timer) clearInterval(state.task.timer);
  toast('已发送停止命令', 'info');
}

// ------------------------------------------------------------------
// Visualization
// ------------------------------------------------------------------

let phaseResult = null, phaseProbe = null;

function clearPhaseResult() {
  phaseResult = null;
  phaseProbe?.setResult(null);
  $('phase-image-wrap').hidden = true;
  $('btn-phase-png').disabled = true;
  $('btn-phase-csv').disabled = true;
}

function updatePhaseEstimate() {
  const elements = $('phase-elements').value.split(/[,，\s]+/).filter(Boolean);
  const validElements = elements.length >= 2 && elements.length <= 10 && new Set(elements).size === elements.length && elements.every(e => /^[A-Z][a-z]?$/.test(e));
  const fixed = validElements ? elements.slice(3) : [];
  $('phase-fixed-field').hidden = $('phase-fixed').disabled = !fixed.length;
  $('phase-fixed-label').textContent = fixed.length ? `固定 ${fixed.join('、')}（at.%）` : '固定组分（at.%）';
  const steps = Number($('phase-steps').value);
  if (!validElements || !Number.isInteger(steps) || steps < 4 || steps > (elements.length === 2 ? 1000 : 10000)) { $('phase-estimate').textContent = '请检查元素和网格等分数。'; return; }
  const points = elements.length === 2 ? steps + 1 : (steps + 1) * (steps + 2) / 2;
  const bytes = points * (elements.length + 1) * 20;
  const size = bytes < 1024 ? `${bytes} B` : bytes >= 2 ** 30 ? `${(bytes / 2 ** 30).toFixed(1)} GB` : formatBytes(bytes);
  $('phase-estimate').textContent = `${points.toLocaleString()} 点 · CSV 约 ${size}${points > 100000 ? ' · 耗时可能很长' : ''}`;
}
async function generatePhase() {
  const elements = $('phase-elements').value.split(/[,，\s]+/).filter(Boolean);
  const steps = Number($('phase-steps').value), dpi = Number($('phase-dpi').value);
  const fixed = elements.length > 3 ? $('phase-fixed').value.split(/[,，\s]+/).filter(Boolean).map(Number) : [];
  const key = $('phase-model').value;
  if (!key) return toast('请先训练或加载模型', 'error');
  if (elements.length < 2 || elements.length > 10 || new Set(elements).size !== elements.length || elements.some(e => !/^[A-Z][a-z]?$/.test(e))) return toast('请输入 2–10 个不同的元素符号', 'error');
  if (!Number.isInteger(steps) || steps < 4 || steps > (elements.length === 2 ? 1000 : 10000) || !Number.isInteger(dpi) || dpi < 72 || dpi > 600 || fixed.length !== Math.max(0, elements.length - 3) || fixed.some(x => !Number.isFinite(x) || x < 0) || fixed.reduce((a,b) => a+b, 0) >= 100) return toast('请检查网格、DPI 和固定组分', 'error');
  const count = elements.length === 2 ? steps + 1 : (steps + 1) * (steps + 2) / 2;
  if (count > 100000 && !confirm(`将计算 ${count.toLocaleString()} 个点并保存完整 CSV，可能耗时很长且占用大量磁盘。继续？`)) return;
  const btn = $('btn-phase');
  setLoading(btn, true, '计算中');
  clearPhaseResult();
  ['phase-elements', 'phase-model', 'phase-steps', 'phase-fixed', 'phase-dpi'].forEach(id => { $(id).disabled = true; });
  $('phase-progress').hidden = false;
  $('phase-progress').value = 0;
  $('phase-status').textContent = `正在预测 ${count} 个成分点`;
  try {
    const started = await fetchJson('/api/visualize/phase/jobs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ elements, model_key: key, steps, fixed_percentages: fixed, dpi }) });
    let data;
    do {
      await sleep(1000);
      data = await fetchJson(`/api/visualize/phase/jobs/${started.job_id}`);
      $('phase-progress').value = data.completed / data.total * 100;
      $('phase-status').textContent = `${data.stage || '计算中'} · ${data.completed.toLocaleString()}/${data.total.toLocaleString()} · ${etaText(data.eta_seconds)}`;
    } while (data.status === 'running');
    if (data.status !== 'completed') throw new Error(data.error || '计算失败');
    data.job_id = started.job_id;
    phaseResult = data;
    $('phase-image').src = `data:image/png;base64,${data.image}`;
    phaseProbe?.setResult(data);
    $('phase-image-wrap').hidden = false;
    $('btn-phase-png').disabled = false;
    $('btn-phase-csv').disabled = false;
    $('phase-status').textContent = `${data.model} · ${data.total.toLocaleString()} 点 · Tc ${formatMetric(data.min_tc, 2)}–${formatMetric(data.max_tc, 2)} K · 图片显示 ${Math.min(steps, 1000)} 等分`;
  } catch (e) { $('phase-status').textContent = e.message; toast(e.message, 'error'); }
  finally {
    setLoading(btn, false);
    ['phase-elements', 'phase-model', 'phase-steps', 'phase-dpi'].forEach(id => { $(id).disabled = false; });
    updatePhaseEstimate(); // Restore only the component controls used by this slice.
  }
}

function downloadPhase(type) {
  if (!phaseResult) return;
  const link = document.createElement('a');
  if (type === 'png') link.href = `data:image/png;base64,${phaseResult.image}`;
  else link.href = `/api/visualize/phase/jobs/${phaseResult.job_id}/download`;
  link.download = `LMSC_${phaseResult.elements.join('-')}.${type}`;
  document.body.appendChild(link); link.click(); link.remove();
}

const vizCache = {};
const vizInFlight = new Set();
let vizGeneratingAll = false;
function invalidateDatasetPlots() {
  ++analysisRequest; // Don't let an old reply re-enable downloads after an input edit.
  for (const id of ['analysis-tc', 'analysis-elements', 'analysis-components']) {
    delete analysisCharts[id];
    $(id).textContent = '';
    document.querySelector(`.analysis-download[data-chart="${id}"]`).disabled = true;
  }
  $('analysis-status').textContent = '条件已更改，请点「更新分析」。';
  vizOrder.forEach(plotId => {
    delete vizCache[plotId];
    const card = document.querySelector(`.plot-card[data-plot="${plotId}"]`);
    if (!card) return;
    card.querySelector('.plot-image').style.display = 'none';
    card.querySelector('.plot-placeholder').textContent = '选择生成图表';
    card.querySelector('.plot-placeholder').style.display = 'block';
    card.querySelector('.btn-viz-download').disabled = true;
  });
  $('viz-status').textContent = '';
}
const vizOrder = ['fig2a', 'fig2b', 'fig2c'];
const vizNames = {
  fig2a: 'Tc 分布直方图',
  fig2b: '元素数量统计',
  fig2c: '元素周期表热图',
  fig4b: '数据收敛曲线',
  fig4c: '二元合金 Tc 热图',
  fig5: '预测 vs 实验',
  fig5d: 'RF / ET / 实验对比',
  ternary: 'Ga-In-Sn 三元相图',
};

function getVizParams() {
  return {
    model_type: $('viz-model')?.value || 'ET',
    tc_threshold: $('analysis-threshold').valueAsNumber,
    dataset_id: $('analysis-dataset').value || 'builtin',
    dpi: Number($('viz-dpi')?.value),
    elements: $('viz-elements').value.split(/[,，\s]+/).map(s => s.trim()).filter(Boolean),
  };
}

function setVizLoading(plotId, loading) {
  const card = document.querySelector(`.plot-card[data-plot="${plotId}"]`);
  if (!card) return;
  card.querySelector('.plot-loading').style.display = loading ? 'flex' : 'none';
  card.setAttribute('aria-busy', String(loading));
  const placeholder = card.querySelector('.plot-placeholder');
  if (placeholder) placeholder.style.display = loading ? 'none' : placeholder.style.display;
}

function showVizError(plotId, message) {
  const card = document.querySelector(`.plot-card[data-plot="${plotId}"]`);
  if (!card) return;
  setVizLoading(plotId, false);
  const img = card.querySelector('.plot-image');
  img.style.display = 'none';
  const placeholder = card.querySelector('.plot-placeholder');
  placeholder.className = 'plot-placeholder plot-error';
  placeholder.textContent = message;
  placeholder.style.display = 'block';
  card.querySelector('.btn-viz-download').disabled = true;
}

function displayVizImage(plotId, base64, info = '') {
  const card = document.querySelector(`.plot-card[data-plot="${plotId}"]`);
  if (!card) return;
  setVizLoading(plotId, false);
  const img = card.querySelector('.plot-image');
  img.src = `data:image/png;base64,${base64}`;
  img.alt = vizNames[plotId];
  img.title = '点击放大查看';
  img.tabIndex = 0;
  img.setAttribute('role', 'button');
  img.setAttribute('aria-label', `放大查看：${vizNames[plotId]}`);
  img.style.display = 'block';
  const placeholder = card.querySelector('.plot-placeholder');
  placeholder.style.display = 'none';
  placeholder.className = 'plot-placeholder';
  placeholder.textContent = '未生成';
  vizCache[plotId] = base64;
  card.querySelector('.btn-viz-download').disabled = false;
}

function syncVizButtons() {
  const busy = vizGeneratingAll || vizInFlight.size > 0;
  $$('.btn-viz-single').forEach(btn => { btn.disabled = busy; });
  $('btn-viz-generate').disabled = busy;
  $('btn-viz-reset').disabled = busy;
  ['viz-model', 'viz-threshold', 'viz-dpi', 'viz-elements', 'analysis-dataset', 'analysis-threshold', 'btn-analysis'].forEach(id => { $(id).disabled = busy; });
}

async function generateVizPlot(plotId) {
  const card = document.querySelector(`.plot-card[data-plot="${plotId}"]`);
  if (!card || vizInFlight.has(plotId)) return false;
  const params = getVizParams();
  if (!Number.isInteger(params.dpi) || params.dpi < 72 || params.dpi > 600 || !Number.isFinite(params.tc_threshold) || params.tc_threshold < 0) {
    toast('请填写有效参数：DPI 为 72–600 的整数，Tc 阈值不小于 0。', 'error');
    return false;
  }
  if (plotId === 'ternary' && (params.elements.length !== 3 || new Set(params.elements).size !== 3 || params.elements.some(e => !/^[A-Z][a-z]?$/.test(e)))) {
    showVizError(plotId, '请输入三个不同的元素符号，例如 Ga,In,Sn');
    return false;
  }
  vizInFlight.add(plotId);
  syncVizButtons();
  setVizLoading(plotId, true);
  let url = `/api/visualize/dataset/${encodeURIComponent(plotId)}?dpi=${params.dpi}&threshold=${encodeURIComponent(params.tc_threshold)}&dataset_id=${encodeURIComponent(params.dataset_id)}`;
  if (['fig4c', 'fig5', 'ternary'].includes(plotId)) url += `&model_type=${params.model_type}`;
  if (plotId === 'ternary') url += `&elements=${encodeURIComponent(params.elements.join(','))}`;

  try {
    const data = await fetchJson(url, { timeout: 300000 });
    if (data.success) {
      if (plotId === 'ternary') {
        vizNames.ternary = `${params.elements.join('-')} 三元相图`;
        card.querySelector('.plot-title').textContent = vizNames.ternary;
      }
      displayVizImage(plotId, data.image, data.data_info ? JSON.stringify(data.data_info) : '');
      return true;
    } else {
      showVizError(plotId, data.error || '生成失败');
    }
  } catch (e) {
    const msg = e.message?.includes('404') || e.message?.includes('not loaded')
      ? '图表模块未启用，请重新安装项目依赖后重启服务。'
      : `生成失败: ${e.message}`;
    showVizError(plotId, msg);
  } finally {
    vizInFlight.delete(plotId);
    syncVizButtons();
  }
  return false;
}

async function handleGenerateAllViz(btn) {
  if (vizGeneratingAll || vizInFlight.size) return;
  vizGeneratingAll = true;
  syncVizButtons();
  const status = $('viz-status');
  status.style.color = '';
  status.textContent = '正在生成图表';
  const started = performance.now();
  setLoading(btn, true, '生成中');
  try {
    let succeeded = 0;
    for (const plotId of vizOrder) {
      const done = vizOrder.indexOf(plotId);
      const elapsed = (performance.now() - started) / 1000;
      status.textContent = `生成 ${done + 1}/${vizOrder.length}：${vizNames[plotId]} · ${etaText(done ? elapsed / done * (vizOrder.length - done) : null)}`;
      if (await generateVizPlot(plotId)) succeeded++;
    }
    status.style.color = succeeded === vizOrder.length ? 'var(--success)' : 'var(--warning)';
    status.textContent = `生成结束：${succeeded}/${vizOrder.length} 张成功${succeeded < vizOrder.length ? '，失败图表可单独重试。' : '。点击图片放大，或保存 PNG。'}`;
  } catch (e) {
    status.style.color = 'var(--danger)';
    status.textContent = `生成中断: ${e.message}`;
  } finally {
    setLoading(btn, false);
    vizGeneratingAll = false;
    syncVizButtons();
  }
}

function handleDownloadViz(plotId) {
  const base64 = vizCache[plotId];
  if (!base64) return toast('图片未生成', 'error');
  const link = document.createElement('a');
  link.href = `data:image/png;base64,${base64}`;
  link.download = `LMSC_${plotId}_${new Date().toISOString().slice(0,10)}.png`;
  document.body.appendChild(link);
  link.click();
  link.remove();
}

function handleResetViz() {
  if (vizGeneratingAll || vizInFlight.size) return;
  $('viz-model').value = 'ET';
  $('viz-threshold').value = '5';
  $('viz-dpi').value = '300';
  $('viz-elements').value = 'Ga,In,Sn';
  vizNames.ternary = 'Ga-In-Sn 三元相图';
  document.querySelector('.plot-card[data-plot="ternary"] .plot-title').textContent = vizNames.ternary;
  const status = $('viz-status');
  status.textContent = '';
  status.style.color = '';
  document.querySelectorAll('.plot-card').forEach(card => {
    const plotId = card.dataset.plot;
    delete vizCache[plotId];
    card.querySelector('.plot-image').style.display = 'none';
    const placeholder = card.querySelector('.plot-placeholder');
    placeholder.textContent = '未生成';
    placeholder.className = 'plot-placeholder';
    placeholder.style.display = 'block';
    card.querySelector('.btn-viz-download').disabled = true;
  });
}

async function checkVisualizationAvailable() {
  const status = $('viz-status');
  const allBtn = $('btn-viz-generate');
  const singleBtns = document.querySelectorAll('.btn-viz-single');
  try {
    await fetchJson(API.visualize('list'));
    if (vizGeneratingAll || vizInFlight.size) return;
    if (Object.keys(vizCache).length) return;
    status.style.color = '';
    status.textContent = '';
    allBtn.disabled = false;
    singleBtns.forEach(b => b.disabled = false);
  } catch (e) {
    const msg = '图表模块未启用，请重新运行安装脚本后重启服务。';
    status.textContent = msg;
    status.style.color = 'var(--danger)';
    allBtn.disabled = true;
    singleBtns.forEach(b => b.disabled = true);
  }
}

// ------------------------------------------------------------------
// Helpers
// ------------------------------------------------------------------

function escapeHtml(text) {
  return String(text ?? '').replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
}

// ------------------------------------------------------------------
// Init
// ------------------------------------------------------------------

document.addEventListener('DOMContentLoaded', async () => {
  $('btn-check-update').addEventListener('click', checkUpdate);
  $('btn-apply-update').addEventListener('click', applyUpdate);
  // Give all controls programmatic labels without duplicating template copy.
  $$('.form-group').forEach(group => {
    const label = group.querySelector('label');
    const control = group.querySelector('input,select,textarea');
    if (label && control?.id) label.htmlFor = control.id;
  });
  $('predict-result').setAttribute('aria-live', 'polite');
  SampleAtlas.init();
  if (typeof RecipeReference !== 'undefined') RecipeReference.init();
  if (typeof RecipePlanner !== 'undefined') RecipePlanner.init();
  if (typeof TransitionView !== 'undefined') TransitionView.init();
  switchTab(window.location.hash.slice(1) || 'dashboard', true);
  loadDatasets();
  loadResourceInfo();
  initUpload();

  $('menu-toggle').addEventListener('click', () => setSidebarOpen(!$('sidebar').classList.contains('open')));
  $('sidebar-backdrop').addEventListener('click', () => { setSidebarOpen(false); $('menu-toggle').focus(); });
  window.matchMedia('(min-width: 769px)').addEventListener('change', e => { if (e.matches) setSidebarOpen(false); });
  document.addEventListener('keydown', e => {
    if (e.key !== 'Escape') return;
    if ($('sidebar').classList.contains('open')) {
      setSidebarOpen(false);
      $('menu-toggle').focus();
    } else {
      const d = document.querySelector('.section.active .help-popover[open]');
      if (d) { d.open = false; d.querySelector('summary').focus(); }
    }
  });
  window.addEventListener('hashchange', () => switchTab(window.location.hash.slice(1)));
  const themeBtn = $('theme-toggle');
  const updateThemeLabel = () => {
    const dark = document.documentElement.dataset.theme === 'dark';
    themeBtn.textContent = dark ? '☾' : '☼';
    themeBtn.setAttribute('aria-label', dark ? '切换到浅色主题' : '切换到深色主题');
    themeBtn.title = themeBtn.getAttribute('aria-label');
  };
  updateThemeLabel();
  themeBtn.addEventListener('click', () => {
    const theme = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem('lmsc-theme', theme); } catch (_) { /* storage is optional */ }
    updateThemeLabel();
  });
  $('btn-dash-predict').addEventListener('click', quickPredict);
  $('dash-formula').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.isComposing) quickPredict(); });
  document.addEventListener('focusin', e => closeHelp(e.target.closest('.help-popover')));
  document.addEventListener('click', e => {
    closeHelp(e.target.closest('.help-popover'));
    const chip = e.target.closest('[data-formula]');
    if (chip) {
      const input = $(chip.dataset.target || 'dash-formula');
      input.value = chip.dataset.formula;
      input.focus();
    }
    const link = e.target.closest('[data-open-tab]');
    if (link) switchTab(link.dataset.openTab);
  });
  $('btn-clear-predict').addEventListener('click', () => {
    $('predict-input').value = '';
    $('predict-result').style.display = 'none';
    $('predict-input').focus();
  });
  $('batch-input').addEventListener('input', updateBatchCount);
  $('btn-clear-batch').addEventListener('click', () => {
    $('batch-input').value = '';
    renderBatchResults([]);
    updateBatchCount();
    $('batch-input').focus();
  });

  // Bind buttons
  $('btn-load-model')?.addEventListener('click', handleLoadModel);
  $('btn-predict')?.addEventListener('click', handlePredict);
  $('predict-input')?.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.isComposing) handlePredict(); });
  $('btn-batch-predict')?.addEventListener('click', handleBatchPredict);
  $('btn-train')?.addEventListener('click', () => handleTrain(false));
  $('btn-dash-train')?.addEventListener('click', () => handleTrain(true));
  $('dash-train-details').addEventListener('click', () => { switchTab('train'); $('train-result').focus(); });
  $('btn-upload')?.addEventListener('click', handleUpload);
  $('datasets-body').addEventListener('click', e => {
    const detail = e.target.closest('.dataset-detail-button');
    const remove = e.target.closest('.dataset-delete-button');
    if (detail) previewDataset(detail.dataset.id);
    if (remove) deleteDataset(remove.dataset.id);
  });
  $('btn-dataset-back').addEventListener('click', () => { $('dataset-detail-view').hidden = true; $('dataset-list-view').hidden = false; });
  $('dataset-prev').addEventListener('click', () => previewDataset(datasetDetail.id, datasetDetail.page - 1));
  $('dataset-next').addEventListener('click', () => previewDataset(datasetDetail.id, datasetDetail.page + 1));
  $('btn-analyze-dataset').addEventListener('click', () => { populateAnalysisDatasets(); $('analysis-dataset').value = datasetDetail.id; switchTab('visualization'); });
  $('btn-open-analysis').addEventListener('click', () => switchTab('visualization'));
  $('btn-analysis-back').addEventListener('click', () => switchTab('data'));
  $$('.analysis-download').forEach(button => button.addEventListener('click', () => downloadAnalysisChart(button.dataset.chart)));
  $('btn-analysis').addEventListener('click', loadDatasetAnalysis);
  phaseProbe = PhaseHover.attach($('phase-image'), $('phase-marker'), $('phase-tip'), $('phase-hover-hint'));
  $('btn-phase').addEventListener('click', generatePhase);
  $('btn-phase-png').addEventListener('click', () => downloadPhase('png'));
  $('btn-phase-csv').addEventListener('click', () => downloadPhase('csv'));
  ['phase-elements', 'phase-model', 'phase-steps', 'phase-fixed', 'phase-dpi'].forEach(id => {
    $(id).addEventListener('input', () => {
      updatePhaseEstimate();
      if (!phaseResult) return;
      clearPhaseResult();
      $('phase-status').textContent = '参数已更改，请重新生成。';
    });
  });
  updatePhaseEstimate();
  $('analysis-dataset').addEventListener('change', loadDatasetAnalysis);
  $('analysis-threshold').addEventListener('keydown', e => { if (e.key === 'Enter') loadDatasetAnalysis(); });
  ['analysis-dataset', 'analysis-threshold'].forEach(id => $(id).addEventListener('input', invalidateDatasetPlots));
  $('btn-alloy_predict')?.addEventListener('click', () => handleRunTask('alloy_predict'));
  $('btn-stop-task')?.addEventListener('click', stopTask);

  // Auto-load model when a prediction model select changes
  ['predict-model', 'batch-model', 'workflow-model'].forEach(id => {
    $(id)?.addEventListener('change', e => {
      const key = e.target.value;
      if (key) loadModelByKey(key);
    });
  });

  // Local models: sorting + batch operations
  $$('#models-table th.sortable').forEach(th => {
    th.addEventListener('click', () => handleSortModels(th.dataset.sort));
    th.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        handleSortModels(th.dataset.sort);
      }
    });
  });
  $('models-body').addEventListener('click', ({target}) => {
    const button = target.closest('button');
    if (button?.dataset.modelDetails) showModelDetails(button.dataset.modelDetails);
    if (button?.dataset.modelLoad) loadModelByKey(button.dataset.modelLoad);
  });
  const modelDialog = $('model-dialog');
  for (const [id, action] of [['model-rename', renameModel], ['model-delete', handleDeleteModel]]) {
    $(id).addEventListener('click', () => { modelDialog.close(); action(modelDialog.dataset.key); });
  }
  $('models-select-all')?.addEventListener('change', e => handleSelectAllModels(e.target.checked));
  const compareButton = $('btn-models-compare');
  compareButton?.addEventListener('click', showModelComparison);
  $('model-compare-dialog')?.addEventListener('close', () => {
    (compareButton.disabled ? $('models-select-all') : compareButton).focus();
  });
  $('btn-models-clear-selection')?.addEventListener('click', clearModelSelection);
  $('btn-models-batch-delete')?.addEventListener('click', handleBatchDeleteModels);

  // Nav
  $$('.nav-item').forEach(el => {
    if (el.dataset.tab) {
      el.addEventListener('click', () => switchTab(el.dataset.tab));
    }
  });

  // Visualization bindings
  $('btn-viz-generate')?.addEventListener('click', () => handleGenerateAllViz($('btn-viz-generate')));
  $('btn-viz-reset')?.addEventListener('click', handleResetViz);
  document.querySelectorAll('.btn-viz-single').forEach(btn => {
    btn.addEventListener('click', () => generateVizPlot(btn.dataset.plot));
  });
  document.querySelectorAll('.btn-viz-download').forEach(btn => {
    btn.addEventListener('click', () => handleDownloadViz(btn.dataset.plot));
  });
  const openImage = img => {
    if (!img.getAttribute('src')) return;
    $('image-dialog-title').textContent = img.alt;
    $('image-dialog-img').src = img.src;
    $('image-dialog-img').alt = img.alt;
    $('image-dialog').showModal();
  };
  $$('.plot-image').forEach(img => {
    img.addEventListener('click', () => openImage(img));
    img.addEventListener('keydown', e => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openImage(img); }
    });
  });
  $('btn-close-image').addEventListener('click', () => $('image-dialog').close());
  $('image-dialog').addEventListener('click', e => { if (e.target === $('image-dialog')) $('image-dialog').close(); });
  // Status must settle before choosing the model in every select.
  await refreshStatus();
  await refreshAllModelSelects();
});
