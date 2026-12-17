/* Row actions and explicit local files. No sample data is sent to an API or browser storage. */
const RecipeWorkflow = (() => {
  const el = name => $(`recipe-${name}`);
  const analyses = [typeof CurveCompareView === 'undefined' ? null : CurveCompareView,
    typeof CompositionTrendView === 'undefined' ? null : CompositionTrendView].filter(Boolean);
  let sheet = null, fileRead = 0, fileLabel = '', selectionChanged = false;
  const changedRows = new Set();
  const fmt = n => { const rounded = Number(n.toPrecision(6)); return String(Number.isFinite(rounded) ? rounded : n); };
  const tc = n => n === null ? 'Tc50 未确定' : `Tc50 ${fmt(n)} K`;

  function message(text, error = false) {
    el('file-message').textContent = text;
    el('file-message').dataset.error = String(error);
  }
  function fileStatus() {
    const draft = WeighReview.isDirty();
    const parts = [];
    if (fileLabel) parts.push(fileLabel);
    if (sheet && !fileLabel) parts.push(`本批尚未保存到文件${changedRows.size ? `（${changedRows.size} 份样品有变更）` : ''}`);
    else if (changedRows.size) parts.push(`${changedRows.size} 份样品变更未保存`);
    if (selectionChanged && fileLabel) parts.push('勾选变更未保存');
    if (draft) parts.push('实称草稿未记入本批');
    const text = parts.join(' · ');
    if (el('file-status').textContent !== text) el('file-status').textContent = text;
    el('batch-save').disabled = !sheet;
  }
  function setSheet(next) {
    if (sheet !== next) {
      sheet = next; changedRows.clear(); fileLabel = ''; selectionChanged = false; message('');
    }
    analyses.forEach(view => view.setSheet(sheet));
    fileStatus();
  }
  function renderRow(row, i) {
    const mount = el(`task-${row.offset}`), code = RecipeSheet.sampleCode(i);
    const review = sheet.reviews.get(row.offset), curves = sheet.curves.get(row.offset) || [];
    const last = curves.length - 1;
    let state = review ? '已称量' : last >= 0 ? '未录实称' : '待称量';
    if (review?.measured_tc_k != null) state += ` · 手填 Tc ${fmt(review.measured_tc_k)} K`;
    if (last >= 0) state += ` · ${last + 1} 次曲线 · 最近 ${tc(curves[last].tc50)}`;
    else if (review && review.measured_tc_k == null) state += '，待测';
    const button = (action, text, primary = false, index = null) =>
      `<button type="button" class="${primary ? 'btn btn-secondary btn-sm' : 'text-button'}" data-specimen-action="${action}" data-specimen-offset="${row.offset}"${index === null ? '' : ` data-curve-index="${index}"`}${primary ? ` id="recipe-next-${row.offset}"` : ''} aria-label="${code}：${escapeHtml(text)}">${escapeHtml(text)}</button>`;
    const weigh = primary => button('weigh', review ? '修改实称' : '录入实称', primary);
    const add = primary => button('curve', last >= 0 ? '追加复测' : '导入 R–T 曲线', primary);
    const actions = last >= 0 ? [button('view', '复核最近曲线', true, last), add(false), weigh(false)]
      : review ? [add(true), weigh(false)] : [weigh(true), add(false)];
    const history = last < 1 ? '' : `<details class="recipe-history"><summary>此前 ${last} 次曲线</summary>${curves.slice(0, last).map((c, j) =>
      `<div>${button('view', `复核第 ${j + 1} 次`, false, j)} <span>${escapeHtml(c.source)} · ${tc(c.tc50)} · 参考 ${c.min}–${c.max} K</span></div>`).join('')}</details>`;
    mount.innerHTML = `<div class="recipe-task-line"><strong>${code}${review?.experiment_id ? ` · ${escapeHtml(review.experiment_id)}` : ''}</strong><span>${state}</span><div class="recipe-task-buttons">${actions.join('')}</div></div>${history}`;
  }
  function precisionHints() {
    if (!sheet) return;
    const field = el('division'), n = Number(field.value);
    const invalid = field.validity.badInput || (field.value !== '' && (!Number.isFinite(n) || n <= 0));
    const {rows, fixed_stock} = sheet.base;
    let flagged = 0;
    for (const [i, row] of rows.entries()) {
      const hints = [], out = el(`precision-${row.offset}`);
      if (!invalid && n > 0 && i) {
        const previous = rows[i - 1];
        const dose = fixed_stock ? 'add_g' : 'mass_g'; // The one stock weighing is constant across this gradient.
        for (const [j, part] of row.components.entries()) {
          const a = part[dose], b = previous.components[j][dose], diff = Math.abs(a - b) * 1000;
          // Equal nominal doses may differ by roundoff. A full scale division is not below one division.
          const roundoff = 8 * Number.EPSILON * Math.max(a, b) * 1000;
          if (diff > roundoff && diff + roundoff < n) hints.push(`${part.element} 相差 ${fmt(diff)} mg`);
        }
      }
      if (hints.length) flagged++;
      out.textContent = hints.length ? `与 ${RecipeSheet.sampleCode(i - 1)} 相比：${hints.join('、')}，小于一格（${n} mg）。可增大步长或每份用量。` : '';
      out.hidden = !hints.length;
    }
    el('division-hint').textContent = invalid ? '请填写大于 0 的天平分度值（mg），或留空关闭提示。' : !n ? '' : rows.length === 1 ? '本单只有一份样品，没有相邻梯度。'
      : flagged ? `有 ${flagged} 对相邻样品的部分投料差小于一格，已在对应行标出。` : '相邻样品未发现小于一格的非零投料差。';
  }
  function renderRows() {
    if (!sheet) return;
    sheet.base.rows.forEach(renderRow); precisionHints();
  }
  function changed(offset) {
    if (!sheet) return;
    changedRows.add(offset); message(''); fileStatus();
    const i = sheet.base.rows.findIndex(r => r.offset === offset);
    if (i >= 0) renderRow(sheet.base.rows[i], i);
    analyses.forEach(view => view.setSheet(sheet));
  }
  function readyFor(action) {
    if (!WeighReview.isDirty()) return true;
    const hint = `本份实称输入尚未记入本批，请先记入或撤销修改，再${action}。`;
    message(hint, true); el('review').open = true; el('review-status').textContent = hint; el('review-save').focus();
    return false;
  }
  function rowClick({target}) {
    const btn = target.closest('[data-specimen-action]');
    if (!btn || !sheet) return;
    const owner = sheet, offset = Number(btn.dataset.specimenOffset);
    const i = owner.base.rows.findIndex(r => r.offset === offset);
    if (i < 0) return;
    const action = btn.dataset.specimenAction, code = RecipeSheet.sampleCode(i);
    if (action === 'weigh') { WeighReview.edit(offset); return; }
    if (!readyFor('打开曲线')) return;
    if (typeof TransitionView === 'undefined') { message('曲线分析组件未载入。请先保存本批文件，再刷新页面。', true); return; }
    const existing = action === 'view' ? owner.curves.get(offset)?.[Number(btn.dataset.curveIndex)] : null;
    if (action !== 'curve' && !existing) return;
    let attached = false;
    const id = owner.reviews.get(offset)?.experiment_id;
    switchTab('transition');
    TransitionView.forSample({label: id ? `${code} · ${id}` : code,
      attach(record) {
        if (attached || existing || owner !== sheet) throw new Error('这份称量单或曲线已变更，请返回样品行重新打开。');
        RecipeBatch.appendCurve(owner, offset, record); attached = true;
        WeighReview.syncLock(); changed(offset);
        message(`${code} 已记入第 ${owner.curves.get(offset).length} 次曲线（${tc(record.tc50)}）；请保存本批到文件。`);
      },
      back() {
        switchTab('recipes');
        if (owner === sheet) el(`next-${offset}`)?.focus();
      },
    }, existing);
  }
  function download() {
    if (!sheet || !readyFor('保存整批文件')) return;
    try {
      const blob = new Blob([RecipeBatch.encode(sheet)], {type: 'application/json'});
      const time = new Date().toISOString().replace(/[:.]/g, '-');
      downloadBlob(blob, `LMSC_${sheet.base.elements.join('-')}_${time}.lmsc.json`);
      changedRows.clear(); selectionChanged = false; fileLabel = '已生成批次文件，请确认浏览器下载完成';
      message(''); fileStatus();
    } catch (e) { message(`未能保存本批：${e.message}`, true); }
  }
  function init({checkPlan, mayOpen, restore}) {
    analyses.forEach(view => view.init());
    el('table').addEventListener('click', rowClick);
    el('division').addEventListener('input', precisionHints);
    el('batch-save').addEventListener('click', download);
    el('batch-open').addEventListener('click', () => el('batch-file').click());
    $('home-open-batch')?.addEventListener('click', () => { switchTab('recipes'); el('batch-file').click(); });
    el('batch-file').addEventListener('change', async () => {
      const id = ++fileRead, input = el('batch-file'), file = input.files[0];
      input.value = ''; // The same backup can be chosen again after a cancellation or a failed read.
      if (!file) return;
      try {
        if (file.size > RecipeBatch.MAX_BYTES) throw new Error(`批次文件不能超过 ${RecipeBatch.MAX_BYTES / (1024 * 1024)} MiB。`);
        message('正在本机核对批次文件');
        const bytes = await file.arrayBuffer();
        if (id !== fileRead) return;
        if (!$('section-recipes').classList.contains('active')) { message('已离开称量单，本次未打开文件。'); return; }
        let text;
        try { text = new TextDecoder('utf-8', {fatal: true}).decode(bytes); }
        catch (_) { throw new Error('文件不是 UTF-8 文本，请选择已下载的 .lmsc.json 批次。'); }
        const next = RecipeBatch.decode(text, checkPlan);
        if (!mayOpen()) { message('已取消打开，当前工作不变。'); return; }
        restore(next); fileLabel = `已打开批次：${file.name}`; fileStatus();
        message(''); el('sheet-heading').focus();
      } catch (e) { if (id === fileRead) message(`未能打开批次，当前工作不变：${e.message}`, true); }
    });
    globalThis.addEventListener?.('beforeunload', e => {
      if (WeighReview.isDirty() || changedRows.size || (fileLabel && selectionChanged)) { e.preventDefault(); e.returnValue = true; }
    });
  }
  return {init, setSheet, renderRows, changed, fileStatus, closeAnalyses: () => analyses.forEach(view => view.close()), hasFile: () => Boolean(fileLabel),
    hasChanges: () => Boolean(changedRows.size || selectionChanged), selectionChanged() { selectionChanged = true; fileStatus(); }};
})();
