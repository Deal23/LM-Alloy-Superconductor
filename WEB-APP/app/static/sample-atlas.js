/* Read-only explorer for the frozen composition dataset. No model is required. */
const SampleAtlas = (() => {
  const limit = 4;
  const selected = new Map(); // CSV row, not formula: repeated compositions are meaningful.
  let result = null, filters, page = 1, requestId = 0, loading = false;

  function elementsForQuery(raw) {
    const tokens = raw.trim().split(/[\s,，、;+；]+/).filter(Boolean);
    if (tokens.some(s => !/^[a-z]{1,2}$/i.test(s))) throw new Error('请填写元素符号，例如 Ga, In，而不是化学式。');
    const elements = [...new Set(tokens.map(s => s[0].toUpperCase() + s.slice(1).toLowerCase()))];
    if (elements.length > 6) throw new Error('最多可同时筛选 6 种元素。');
    return elements.join(',');
  }

  function formulaMarkup(formula) {
    return String(formula).split(/(\d+(?:\.\d+)?)/).map((part, i) =>
      i % 2 ? `<sub>${part}</sub>` : escapeHtml(part)).join('');
  }

  function card(sample) {
    const composition = [...sample.composition].sort((a, b) => b.fraction - a.fraction);
    const inks = new Set();
    const parts = composition.map(({ element, fraction }) => {
      let color = [...element].reduce((n, c) => n * 31 + c.charCodeAt(0), 0) % 8;
      while (inks.size < 8 && inks.has(color)) color = (color + 1) % 8;
      inks.add(color);
      const pct = Number((fraction * 100).toPrecision(3));
      return { color, pct, label: escapeHtml(element) };
    });
    const bars = parts.map(p => `<i class="ink-${p.color}" style="flex-grow:${p.pct}"></i>`).join('');
    const legend = parts.map(p => `<li><i class="ink-${p.color}"></i>${p.label} ${p.pct} at%</li>`).join('');
    const row = Number(sample.row);
    return `<article class="atlas-card" aria-labelledby="sample-formula-${row}">
      <h4 class="atlas-formula" id="sample-formula-${row}" aria-label="${escapeHtml(sample.formula)}">${formulaMarkup(sample.formula)}</h4>
      <div class="atlas-reading"><span>记录 Tc</span><strong>${escapeHtml(sample.tc_k)}<small> K</small></strong></div>
      <details class="atlas-composition">
        <summary>原子组成 <span>· CSV 第 ${row} 行</span></summary>
        <div class="atlas-stack" aria-hidden="true">${bars}</div>
        <ul class="atlas-legend" aria-label="原子百分比">${legend}</ul>
      </details>
      <div class="atlas-card-actions"><button type="button" class="atlas-pick" data-pick-row="${row}"></button>${typeof RecipePlanner !== 'undefined' && parts.length >= 2 && parts.length <= 6 ? `<button type="button" class="text-button" data-recipe-row="${row}" aria-label="以此配样：CSV 第 ${row} 行">以此配样 →</button>` : ''}</div>
    </article>`;
  }

  function syncPicks() {
    $$('#sample-cards [data-pick-row]').forEach(button => {
      const row = Number(button.dataset.pickRow), picked = selected.has(row);
      button.setAttribute('aria-pressed', String(picked));
      button.disabled = !picked && selected.size >= limit;
      const label = button.disabled ? '对照已满' : '加入对照';
      button.setAttribute('aria-label', `${label}：CSV 第 ${row} 行`);
      button.textContent = picked ? `✓ ${label}` : label;
      button.closest('article').classList.toggle('is-picked', picked);
    });
  }

  function renderBoard() {
    const samples = [...selected.values()];
    const max = Math.max(0, ...samples.map(s => s.tc_k));
    $('sample-selected-count').textContent = `${samples.length} / ${limit}`;
    $('sample-selected-count').setAttribute('aria-label', `已选 ${samples.length} 条，最多 ${limit} 条`);
    $('sample-board').hidden = $('sample-jump-board').hidden = !samples.length;
    $('sample-jump-board').textContent = `查看对照（${samples.length}）↓`;
    $('sample-selected').innerHTML = samples.map(s => `<div class="atlas-comparison">
      <div class="atlas-comparison-head"><strong>${formulaMarkup(s.formula)}</strong><button type="button" data-remove-row="${s.row}" aria-label="移出对照：CSV 第 ${s.row} 行">×</button></div>
      <div class="atlas-comparison-data"><span>CSV 第 ${s.row} 行</span><b>Tc ${s.tc_k} K</b></div>
      <div class="atlas-scale" aria-hidden="true"><i style="width:${max ? s.tc_k / max * 100 : 0}%"></i></div>
    </div>`).join('');
    for (const id of ['sample-copy', 'sample-export', 'sample-to-batch']) $(id).disabled = !samples.length;
    $('sample-copy-manual').hidden = true;
    syncPicks();
  }

  function applyForm() {
    const input = $('sample-elements');
    try {
      const elements = elementsForQuery(input.value);
      const minTc = Number($('sample-min-tc').value || 0);
      if (!Number.isFinite(minTc) || minTc < 0) return $('sample-min-tc').reportValidity();
      return load({ elements, minTc }, 1);
    } catch (error) {
      input.setCustomValidity(error.message);
      input.reportValidity();
    }
  }

  function preset(elements) {
    $('sample-elements').value = elements.split(',').join(', ');
    $('sample-elements').setCustomValidity('');
    $('sample-min-tc').value = '0';
    return applyForm();
  }

  async function load(criteria, targetPage, focusResults = false) {
    const id = ++requestId;
    filters = criteria;
    page = targetPage;
    result = null;
    loading = true;
    $('sample-status').setAttribute('data-error', 'false');
    $('sample-status').textContent = '正在读取样本';
    $('sample-cards').setAttribute('aria-busy', 'true');
    $$('#sample-cards button').forEach(button => { button.disabled = true; });
    $('sample-prev').disabled = $('sample-next').disabled = true;
    $$('[data-sample-elements]').forEach(b => b.setAttribute('aria-pressed', String(
      criteria.minTc === 0 && b.dataset.sampleElements === criteria.elements)));
    const query = new URLSearchParams({ elements: criteria.elements, min_tc: criteria.minTc, page });
    try {
      const data = await fetchJson(`/api/dataset/builtin/samples?${query}`);
      if (id !== requestId) return; // A newer filter was applied before this response arrived.
      result = data;
      const scope = criteria.elements.split(',').join(' + ');
      $('sample-status').textContent = [data.total ? `${data.total.toLocaleString()} 条记录` : '没有符合条件的记录', scope,
        criteria.minTc > 0 ? `Tc ≥ ${criteria.minTc} K` : ''].filter(Boolean).join(' · ');
      $('sample-cards').innerHTML = data.samples.length ? data.samples.map(card).join('') :
        '<button type="button" class="text-button atlas-recovery" data-sample-reset>查看全部记录 →</button>';
      syncPicks();
      const pages = Math.ceil(data.total / data.page_size);
      $('sample-pagination').hidden = pages <= 1;
      $('sample-page').textContent = `第 ${page} / ${pages || 1} 页`;
      $('sample-prev').disabled = page <= 1;
      $('sample-next').disabled = page >= pages;
      if (focusResults && $('section-explore').classList.contains('active')) $('sample-results-title').focus();
    } catch (error) {
      if (id !== requestId) return;
      $('sample-pagination').hidden = true;
      $('sample-status').setAttribute('data-error', 'true');
      $('sample-status').textContent = error.message;
      $('sample-cards').innerHTML = '<button type="button" class="text-button atlas-recovery" data-sample-retry>重新读取 →</button>';
    } finally {
      if (id === requestId) {
        loading = false;
        $('sample-cards').setAttribute('aria-busy', 'false');
      }
    }
  }

  function addToBatch() {
    if (!selected.size) return;
    if ($('btn-batch-predict').getAttribute('aria-busy') === 'true') return toast('当前批量任务尚未结束，请稍后再添加。');
    const input = $('batch-input'), existing = parseBatchInput(input.value);
    const formulas = [...new Set([...selected.values()].map(s => s.formula))].filter(f => !existing.includes(f));
    if (existing.length + formulas.length > 1000) return toast('添加后将超过 1000 条，请先整理批量列表。', 'error');
    if (formulas.length) {
      input.value = [input.value.trimEnd(), ...formulas].filter(Boolean).join('\n');
      $('batch-result').style.display = 'none';
      updateBatchCount();
    }
    switchTab('batch');
    input.focus();
    toast(formulas.length ? `已追加 ${formulas.length} 个配方，未运行预测。` : '所选配方已在批量列表中。');
  }

  async function copySummary() {
    if (!selected.size) return;
    const text = SampleReport.toText([...selected.values()]);
    try {
      await navigator.clipboard.writeText(text);
      toast('已复制摘要和数据来源。', 'success');
    } catch (_) {
      $('sample-copy-manual').hidden = false;
      $('sample-summary').value = text;
      $('sample-summary').focus();
      $('sample-summary').select();
    }
  }

  function init() {
    $('sample-search').addEventListener('submit', e => { e.preventDefault(); applyForm(); });
    $('sample-elements').addEventListener('input', e => e.target.setCustomValidity(''));
    $$('[data-sample-elements]').forEach(b => b.addEventListener('click', () => preset(b.dataset.sampleElements)));
    $('sample-prev').addEventListener('click', () => load(filters, page - 1, true));
    $('sample-next').addEventListener('click', () => load(filters, page + 1, true));
    $('sample-cards').addEventListener('click', e => {
      if (e.target.closest('[data-sample-reset]')) return preset('');
      if (e.target.closest('[data-sample-retry]')) return load(filters, page);
      const recipe = e.target.closest('[data-recipe-row]');
      if (recipe) {
        const sample = result?.samples.find(s => s.row === Number(recipe.dataset.recipeRow));
        if (sample) RecipePlanner.fromSample(sample);
        return;
      }
      const button = e.target.closest('[data-pick-row]');
      if (!button) return;
      const sample = result?.samples.find(s => s.row === Number(button.dataset.pickRow));
      if (!sample) return;
      if (selected.has(sample.row)) selected.delete(sample.row);
      else if (selected.size < limit) selected.set(sample.row, sample);
      renderBoard();
    });
    $('sample-selected').addEventListener('click', e => {
      const button = e.target.closest('[data-remove-row]');
      if (!button) return;
      const row = Number(button.dataset.removeRow);
      selected.delete(row);
      renderBoard();
      ($('sample-selected').querySelector('button') || $('sample-cards').querySelector(`[data-pick-row="${row}"]:enabled`) || $('sample-results-title')).focus();
    });
    $('sample-jump-board').addEventListener('click', () => $('sample-board').focus());
    $('sample-copy').addEventListener('click', copySummary);
    $('sample-to-batch').addEventListener('click', addToBatch);
    $('sample-export').addEventListener('click', () => {
      if (selected.size) downloadBlob(new Blob([SampleReport.toSvg([...selected.values()])], { type: 'image/svg+xml;charset=utf-8' }), 'LMSC_样本对照.svg');
    });
    renderBoard();
  }

  return { init, open: () => { if (!result && !loading) return applyForm(); } };
})();
