/* The service owns composition conversion and gradients. The browser owns the draft and selection. */
const RecipePlanner = (() => {
  const el = name => $(`recipe-${name}`);
  const unit = { wt: '质量百分比（wt%）', at: '原子百分比（at%）' };
  const near100 = n => Math.abs(n - 100) <= 1e-6;
  // Significant digits (rather than fixed decimal places) preserve non-zero trace masses.
  const fmt = (n, digits = 6) => String(Number(n.toPrecision(digits)));
  const signed = n => (n > 0 ? '+' : '') + fmt(n);
  let initialized = false, options = null, optionsState = 'idle', optionsId = 0;
  let basis = 'wt', components = [], source = null, edited = false, autoWeigh = false;
  let jobId = 0, busy = '', sheet = null; // A sheet keeps its exact request, plain response and optional prediction.
  let referencedPlan = null;

  function note(id, text, error = false) {
    el(id).textContent = text;
    el(id).dataset.error = String(error);
  }
  function controls() {
    const modelReady = optionsState === 'ready' && Boolean(el('model').value);
    el('add').disabled = !options || components.length >= Math.min(6, options.elements.length);
    el('basis').disabled = !options || busy === 'convert';
    el('generate').disabled = !options || Boolean(busy);
    el('generate').textContent = busy === 'weigh' ? '生成中…' : '生成称量单';
    el('model').disabled = !options?.models.length || optionsState !== 'ready';
    el('predict').disabled = !modelReady || !sheet || Boolean(busy);
    el('predict').textContent = busy === 'predict' ? '预测中…' : '预测各份 Tc';
    el('export').disabled = !sheet?.selected.size || Boolean(busy) || (Boolean(sheet.prediction) && !modelReady);
  }
  function updateTotal() {
    const total = components.reduce((sum, c) => sum + Number(c.percent), 0);
    const complete = components.every(c => c.element && c.percent !== '');
    const inRange = components.every(c => Number(c.percent) >= 0 && Number(c.percent) <= 100);
    const valid = complete && inRange && near100(total);
    const hint = !complete ? ' · 请补齐组分' : !inRange ? ' · 各项须在 0–100 之间' : !valid ? ' · 应为 100' : '';
    note('total', `合计 ${fmt(total, 12)} ${basis}%${hint}`, !valid);
  }
  function option(value, label, selected = false, disabled = false) {
    return `<option value="${escapeHtml(value)}"${selected ? ' selected' : ''}${disabled ? ' disabled' : ''}>${escapeHtml(label)}</option>`;
  }
  function sweepChoices(vary = el('vary').value, balance = el('balance').value) {
    const symbols = components.map(c => c.element).filter(Boolean);
    vary = symbols.includes(vary) ? vary : symbols[1] || symbols[0] || '';
    balance = symbols.includes(balance) && balance !== vary ? balance : symbols.find(s => s !== vary) || '';
    el('vary').innerHTML = symbols.map(s => option(s, s)).join('');
    el('vary').value = vary;
    el('balance').innerHTML = symbols.filter(s => s !== vary).map(s => option(s, s)).join('');
    el('balance').value = balance;
    el('sweep-fields').hidden = el('sweep-fields').disabled = !el('sweep').checked;
  }
  function renderComponents(vary, balance) {
    const used = components.map(c => c.element).filter(Boolean);
    const symbols = [...new Set([...(options?.elements || []), ...used])];
    el('unit').textContent = `含量（${basis}%）`;
    el('components').innerHTML = components.map(({element, percent}, i) => {
      const opts = symbols.map(s => option(s, options && !options.elements.includes(s) ? `${s}（暂不支持）` : s,
        s === element, s !== element && used.includes(s))).join('');
      return `<div class="recipe-component">
        <label class="recipe-sr-only" for="recipe-element-${i}">第 ${i + 1} 个组分的元素</label>
        <select id="recipe-element-${i}" data-recipe-element="${i}" required>${option('', '选择元素', !element)}${opts}</select>
        <label class="recipe-sr-only" for="recipe-percent-${i}">第 ${i + 1} 个组分的${unit[basis]}</label>
        <input id="recipe-percent-${i}" data-recipe-percent="${i}" type="number" inputmode="decimal" min="0" max="100" step="any" required value="${escapeHtml(percent)}">
        <span class="recipe-row-actions"><button type="button" data-recipe-fill="${i}" class="text-button" aria-label="用第 ${i + 1} 个组分补足到 100%" title="100% 减去其他组分">补余量</button>
          <button type="button" id="recipe-remove-${i}" data-recipe-remove="${i}" class="btn btn-secondary btn-sm recipe-remove" title="移除此组分" aria-label="移除第 ${i + 1} 个组分"${components.length <= 2 ? ' disabled' : ''}>×</button></span>
      </div>`;
    }).join('');
    sweepChoices(vary, balance);
    updateTotal();
  }

  function invalid(field, message) { throw Object.assign(new Error(message), { field }); }
  function payload(withSweep) {
    const mass = Number(el('mass').value);
    if (!Number.isFinite(mass) || mass < 1e-6 || mass > 1e6) invalid('mass', '每份总质量应在 0.000001 至 1000000 g 之间。');
    const parts = components.map(({element, percent}, i) => {
      if (!options.elements.includes(element)) invalid(`element-${i}`, `请选择第 ${i + 1} 个组分的可用元素。`);
      if (components.slice(0, i).some(c => c.element === element)) invalid(`element-${i}`, '各组分不能重复使用同一元素。');
      const n = Number(percent);
      if (percent === '' || !Number.isFinite(n) || n < 0 || n > 100) invalid(`percent-${i}`, `请填写 ${element} 的${unit[basis]}，范围为 0–100。`);
      return { element, percent: n };
    });
    if (!near100(parts.reduce((sum, c) => sum + c.percent, 0))) invalid('percent-0', `组分必须合计 100 ${basis}%，请调整基准。`);
    let sweep = null;
    if (withSweep && el('sweep').checked) {
      const vary = el('vary').value, balance = el('balance').value;
      const step = Number(el('step').value), each_side = Number(el('each-side').value);
      if (!vary || !balance || vary === balance) invalid('balance', '变化元素和补偿元素必须不同。');
      if (!Number.isFinite(step) || step < 1e-6 || step > 100) invalid('step', '步长应在 0.000001 至 100 个百分点之间。');
      if (!Number.isInteger(each_side) || each_side < 1 || each_side > 5) invalid('each-side', '每侧份数必须是 1–5 的整数。');
      sweep = { vary, balance, step, each_side };
    }
    return { basis, sample_mass_g: mass, components: parts, sweep };
  }
  function checkPlan(plan, request) {
    const symbols = request.components.map(c => c.element);
    const validRow = r => Number.isInteger(r.offset) && Number.isFinite(r.delta_pct) &&
      (request.model_key ? Number.isFinite(r.predicted_tc_k) && r.predicted_tc_k >= 0 : r.predicted_tc_k === null) &&
      r.components?.length === symbols.length && r.components.every((c, i) => c.element === symbols[i] &&
        [c.wt_pct, c.at_pct, c.mass_g].every(n => Number.isFinite(n) && n >= 0));
    if (plan?.basis !== request.basis || plan.sample_mass_g !== request.sample_mass_g || plan.model?.key !== request.model_key ||
        plan.elements?.join(',') !== symbols.join(',') || !Array.isArray(plan.rows) || !plan.rows.every(validRow) ||
        !plan.rows.some(r => r.offset === 0) || new Set(plan.rows.map(r => r.offset)).size !== plan.rows.length ||
        !Number.isInteger(plan.skipped) || plan.skipped < 0) throw new Error('服务返回的称量单不完整或与请求不符。');
  }

  function selection() {
    const plan = sheet.prediction || sheet.base;
    const rows = plan.rows.filter(r => sheet.selected.has(r.offset));
    const masses = new Map(plan.elements.map(s => [s, 0]));
    for (const row of rows) for (const c of row.components) masses.set(c.element, masses.get(c.element) + c.mass_g);
    const total = [...masses.values()].reduce((a, b) => a + b, 0);
    el('selection').textContent = `已选 ${rows.length} / ${plan.rows.length} 份 · 共 ${fmt(total)} g`;
    el('totals').textContent = rows.length ? [...masses].map(([s, g]) => `${s} ${fmt(g)} g`).join(' · ') : '请勾选需要配制的份数。';
    el('select-all').checked = rows.length === plan.rows.length;
    el('select-all').indeterminate = rows.length > 0 && rows.length < plan.rows.length;
    controls();
  }
  function renderSheet() {
    const plan = sheet && (sheet.prediction || sheet.base);
    if (referencedPlan !== plan && typeof RecipeReference !== 'undefined') {
      referencedPlan = plan;
      RecipeReference.setPlan(plan);
    }
    el('empty').hidden = Boolean(plan);
    el('result').hidden = !plan;
    el('jump').hidden = !plan;
    if (!plan) {
      el('count').textContent = el('table').innerHTML = '';
      controls();
      return;
    }
    const sweep = plan.sweep ?? sheet.request.sweep;
    el('count').textContent = `${plan.rows.length} 份 · 每份 ${fmt(plan.sample_mass_g)} g`;
    el('summary').textContent = `基准：${unit[plan.basis]}${sweep ? ` · ${sweep.vary} 每步 ${fmt(sweep.step)} 个百分点，${sweep.balance} 反向补偿` : ' · 仅基准'}。${plan.model ? `预测模型：${plan.model.name}。` : '未预测 Tc。'}`;
    el('skipped').hidden = !plan.skipped;
    el('skipped').textContent = plan.skipped ? `已跳过 ${plan.skipped} 份超出比例范围的梯度。` : '';
    const baseTc = plan.rows.find(r => r.offset === 0).predicted_tc_k;
    const groups = plan.rows.map((r, i) => {
      const code = `S${String(i + 1).padStart(2, '0')}`, span = r.components.length;
      const delta = r.offset === 0 ? '基准' : `${escapeHtml(sweep.vary)} ${signed(r.delta_pct)} 点`;
      const tc = r.predicted_tc_k;
      const reading = !plan.model ? '' : `<small>预测 Tc：${tc === null ? '未返回' : `${fmt(tc)} K`}</small>` +
        (tc !== null && baseTc !== null ? `<small>ΔTc：${signed(tc - baseTc)} K</small>` : '');
      const portion = `<td rowspan="${span}" class="recipe-check"><label><input id="recipe-pick-${r.offset}" type="checkbox" data-recipe-offset="${r.offset}" aria-label="选择 ${code} ${delta}"${sheet.selected.has(r.offset) ? ' checked' : ''}></label></td>
        <th scope="rowgroup" rowspan="${span}" class="recipe-portion">${code}<small>${delta}</small>${reading}</th>`;
      return `<tbody${r.offset === 0 ? ' class="recipe-baseline"' : ''}>${r.components.map((c, j) => `<tr>${j === 0 ? portion : ''}<th scope="row">${escapeHtml(c.element)}</th><td>${fmt(c.wt_pct)}</td><td>${fmt(c.at_pct)}</td><td>${fmt(c.mass_g)}</td></tr>`).join('')}</tbody>`;
    });
    el('table').innerHTML = `<caption class="recipe-sr-only">各份相对基准的变化（百分点）、质量百分比、原子百分比和各元素称量克数</caption><thead><tr><th scope="col" class="recipe-check"><label><input type="checkbox" id="recipe-select-all" aria-label="全选或取消选择所有份"></label></th><th scope="col" class="recipe-portion">样号 / 变化</th><th scope="col">元素</th><th scope="col">wt%</th><th scope="col">at%</th><th scope="col">称量（g）</th></tr></thead>${groups.join('')}`;
    selection();
  }
  function changed(message = '配方已更改，请重新生成称量单。') {
    ++jobId; busy = ''; sheet = null; edited = true; autoWeigh = false;
    note('status', message);
    note('prediction-status', '');
    renderSheet();
  }
  function discardPrediction(message) {
    if (busy === 'predict') { ++jobId; busy = ''; }
    if (sheet) sheet.prediction = null;
    note('prediction-status', message);
    renderSheet();
  }

  async function run(kind, nextBasis, focusResult = false) {
    const predict = kind === 'predict', convert = kind === 'convert';
    if (!options || (predict && (!sheet || optionsState !== 'ready' || !el('model').value))) return;
    const id = ++jobId, status = predict ? 'prediction-status' : 'status';
    busy = kind; autoWeigh = false;
    if (predict) sheet.prediction = null;
    else { sheet = null; note('prediction-status', ''); }
    note(status, predict ? '正在用所选模型预测各份 Tc…' : convert ? `正在换算为${unit[nextBasis]}…` : '正在生成称量单…');
    renderSheet();
    try {
      const request = predict ? { ...sheet.request, model_key: el('model').value } : payload(!convert);
      const data = await fetchJson('/api/recipes/plan', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request), timeout: predict ? 120000 : 30000 });
      if (id !== jobId) return; // Inputs or model changed while the service was working.
      checkPlan(data, request);
      if (convert) {
        const base = data.rows.find(r => r.offset === 0);
        components = base.components.map(c => ({ element: c.element, percent: c[`${nextBasis}_pct`] }));
        basis = el('basis').value = nextBasis;
        el('sweep').checked = false; el('step').value = '';
        edited = true;
        renderComponents();
        note(status, `已换算为${unit[basis]}。旧梯度已关闭，请按新基准生成称量单。`);
      } else if (predict) {
        if (data.rows.map(r => r.offset).join() !== sheet.base.rows.map(r => r.offset).join()) throw new Error('模型返回的样号与称量单不一致。');
        sheet.prediction = data;
        note(status, 'ΔTc 为同一模型相对基准的预测温差，不代表统计显著性或实验成功。');
      } else {
        sheet = { request, source, base: data, prediction: null, selected: new Set(data.rows.map(r => r.offset)) };
        note(status, '称量单已生成。');
        if (focusResult && $('section-recipes').classList.contains('active')) el('sheet-heading').focus();
      }
    } catch (error) {
      if (id !== jobId) return;
      const hint = predict ? '已保留无预测的称量单，可换模型重试。' : convert ? `仍为${unit[basis]}，请检查输入后重新切换。` : '检查后可重新生成。';
      note(status, `${error.message} ${hint}`, true);
      if (error.field) el(error.field)?.focus();
    } finally {
      if (id === jobId) { busy = ''; renderSheet(); }
    }
  }

  function replace(parts, nextBasis, origin, reference, sweep) {
    changed('已载入起点参考，称量单无需模型。');
    components = parts; basis = el('basis').value = nextBasis; source = origin;
    el('source').textContent = `起点参考：${reference}`;
    el('mass').value = '10'; el('step').value = '2'; el('each-side').value = '1'; el('sweep').checked = sweep;
    edited = false; autoWeigh = true;
    renderComponents(parts[1].element, parts[0].element);
    controls();
  }
  const mayReplace = () => !edited || confirm('当前配方草稿已经编辑。确定用新起点替换草稿和称量单吗？');
  function preset(paper) {
    if (!mayReplace()) return;
    const parts = paper ? [['Ga', 67], ['In', 20.5], ['Sn', 12.5]] : [['Ga', 75], ['In', 25]];
    const reference = paper ? '研究配比 Ga / In / Sn = 67 / 20.5 / 12.5 wt%（JMaterSci_2025_60/data/inputs/alloy_prediction.csv 第 2 行）。' : 'Ga / In = 75 / 25 wt%，每份 10 g。此配比为称量算例。';
    replace(parts.map(([element, percent]) => ({ element, percent })), 'wt', paper ? 'paper-ga-in-sn' : null, reference, true);
    if (options) return run('weigh');
  }
  function fromSample(sample) {
    const parts = sample?.composition;
    if (!Array.isArray(parts) || parts.length < 2 || parts.length > 6) {
      toast('配方设计支持 2–6 种元素，此记录不能作为基准；原草稿未变。', 'error'); return false;
    }
    if (!Number.isSafeInteger(sample.row) || sample.row < 2 || parts.some(c => !/^[A-Z][a-z]?$/.test(c?.element) || !Number.isFinite(c.fraction) || c.fraction <= 0 || c.fraction > 1) ||
        new Set(parts.map(c => c.element)).size !== parts.length || !near100(parts.reduce((sum, c) => sum + 100 * c.fraction, 0))) {
      toast('记录缺少有效的 CSV 行号或原子分数，未替换草稿。', 'error'); return false;
    }
    if (options && parts.some(c => !options.elements.includes(c.element))) {
      toast('记录含当前服务不支持的称量元素，未替换草稿。', 'error'); return false;
    }
    init();
    if (!mayReplace()) return false;
    replace(parts.map(c => ({ element: c.element, percent: 100 * c.fraction })), 'at', sample.row,
      `材料样本馆 · data/superconductors.csv 第 ${sample.row} 行 · ${sample.formula}。基准取自该行的原子分数。`, false);
    switchTab('recipes');
    el('source').focus();
    return true;
  }

  async function open() {
    init();
    const id = ++optionsId;
    optionsState = 'loading'; el('retry-options').hidden = true;
    note('options-status', '正在读取元素和本地模型…'); controls();
    try {
      const next = await fetchJson('/api/recipes/options');
      if (id !== optionsId) return;
      if (!Array.isArray(next.elements) || next.elements.length < 2 || !Array.isArray(next.models)) throw new Error('称量选项不完整。');
      const elementsChanged = options?.elements.join() !== next.elements.join();
      const old = options?.models.find(m => m.key === el('model').value);
      const model = next.models.find(m => m.key === old?.key) || next.models[0];
      options = next; optionsState = 'ready';
      el('model').innerHTML = next.models.length ? next.models.map(m => option(m.key, m.name)).join('') : option('', '暂无本地模型');
      el('model').value = model?.key || '';
      el('no-model').hidden = Boolean(model);
      if (elementsChanged) {
        renderComponents();
        if (components.some(c => c.element && !next.elements.includes(c.element))) changed('有元素不在当前称量选项中，请重新选择。');
      }
      if (old && (old.key !== model?.key || old.name !== model?.name)) discardPrediction('模型选项已更改；称量不依赖模型。');
      note('options-status', next.model_warning || '', Boolean(next.model_warning));
      el('retry-options').hidden = !next.model_warning;
      controls();
      if (autoWeigh) await run('weigh');
    } catch (error) {
      if (id !== optionsId) return;
      optionsState = 'error'; el('retry-options').hidden = false;
      note('options-status', `无法读取称量选项：${error.message} 草稿已保留。`, true);
      if (sheet?.prediction || busy === 'predict') discardPrediction('模型列表不可用，保留无预测称量单。');
      controls();
    }
  }

  function init() {
    if (initialized) return;
    initialized = true;
    preset(false); // No network in init; even with models installed open() only requests weights.
    el('form').addEventListener('submit', e => { e.preventDefault(); if (!busy) return run('weigh', null, true); });
    el('jump').addEventListener('click', () => el('sheet-heading').focus());
    el('example-ga-in').addEventListener('click', () => preset(false));
    el('example-ga-in-sn').addEventListener('click', () => preset(true));
    el('retry-options').addEventListener('click', open);
    el('basis').addEventListener('change', e => {
      const dest = e.target.value;
      el('basis').value = basis; // Keep units and values paired until conversion succeeds.
      if (dest !== basis) return run('convert', dest);
    });
    for (const name of ['mass', 'step', 'each-side']) el(name).addEventListener('input', () => changed());
    for (const name of ['sweep', 'vary', 'balance']) el(name).addEventListener('change', () => { sweepChoices(); changed(); });
    el('components').addEventListener('input', ({target}) => {
      const i = target.dataset.recipePercent;
      if (i !== undefined) { components[i].percent = target.value; updateTotal(); changed(); }
    });
    el('components').addEventListener('change', ({target}) => {
      const i = target.dataset.recipeElement;
      if (i !== undefined) { components[i].element = target.value; renderComponents(); changed(); el(`element-${i}`).focus(); }
    });
    el('add').addEventListener('click', () => {
      if (el('add').disabled) return;
      components.push({element: '', percent: ''}); renderComponents(); changed(); el(`element-${components.length - 1}`).focus();
    });
    el('components').addEventListener('click', e => {
      const fill = e.target.closest('[data-recipe-fill]');
      if (fill) {
        const i = Number(fill.dataset.recipeFill);
        const rest = components.filter((_, j) => j !== i);
        if (!components[i].element || rest.some(c => !c.element || c.percent === '' || !Number.isFinite(Number(c.percent)) || Number(c.percent) < 0)) {
          return note('status', '请先选好元素并填写其他组分的非负含量。', true);
        }
        const remainder = 100 - rest.reduce((sum, c) => sum + Number(c.percent), 0);
        if (remainder < -1e-6) return note('status', '其他组分合计已超过 100%，无法补余量。', true);
        const value = fmt(Math.max(0, remainder), 14);
        components[i].percent = el(`percent-${i}`).value = value;
        updateTotal(); changed(`已将 ${components[i].element} 补至 ${value} ${basis}%，请生成称量单。`);
        el(`percent-${i}`).focus(); return;
      }
      const btn = e.target.closest('[data-recipe-remove]');
      if (!btn || components.length <= 2) return;
      const i = Number(btn.dataset.recipeRemove);
      components.splice(i, 1); renderComponents(); changed(); el(`element-${Math.min(i, components.length - 1)}`).focus();
    });
    el('model').addEventListener('change', () => discardPrediction('已更换模型，点击「预测各份 Tc」才会运行。'));
    el('predict').addEventListener('click', () => { if (!el('predict').disabled) return run('predict'); });
    el('table').addEventListener('change', ({target}) => {
      if (!sheet) return;
      if (target.id === 'recipe-select-all') {
        sheet.selected = new Set(target.checked ? sheet.base.rows.map(r => r.offset) : []);
        $$('[data-recipe-offset]', el('table')).forEach(cb => { cb.checked = target.checked; });
      } else if (target.dataset.recipeOffset !== undefined) {
        const offset = Number(target.dataset.recipeOffset);
        if (target.checked) sheet.selected.add(offset); else sheet.selected.delete(offset);
      } else return;
      selection();
    });
    el('export').addEventListener('click', () => {
      if (!sheet || el('export').disabled) return;
      const plan = sheet.prediction || sheet.base;
      const offsets = plan.rows.filter(r => sheet.selected.has(r.offset)).map(r => r.offset);
      try {
        const csv = RecipeSheet.toCsv(plan, offsets, sheet.source);
        downloadBlob(new Blob([csv], { type: 'text/csv;charset=utf-8' }), 'LMSC_recipe_sheet.csv');
      } catch (error) { toast(`无法导出称量单：${error.message}`, 'error'); }
    });
  }
  return { init, open, fromSample };
})();
