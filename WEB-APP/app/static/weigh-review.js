/* Measurements stay on the plain weighing sheet, never on a prediction or API request. */
const WeighReview = (() => {
  const el = name => $(`recipe-review-${name}`);
  const fmt = n => {
    const rounded = Number(n.toPrecision(6));
    return String(Number.isFinite(rounded) ? rounded : n);
  };
  const signed = n => (n > 0 ? '+' : '') + fmt(n);
  let sheet = null, row = null, savedForm = '';

  // Compare the actual controls, not only input events (autofill and invalid number edits can bypass them).
  function formState() {
    if (!row) return '';
    const fields = ['experiment', 'tc', 'note', ...(sheet.base.fixed_stock ? ['stock-mass'] : []), ...sheet.base.elements.map(e => `mass-${e}`)];
    return JSON.stringify(fields.map(name => { const input = el(name); return [input.value, input.validity.badInput]; }));
  }
  function syncActions() {
    const dirty = formState() !== savedForm, recorded = row && sheet.reviews.has(row.offset);
    el('reset').hidden = !dirty;
    el('delete').hidden = el('result').hidden = dirty || !recorded;
    // A native fieldset covers all current and future geometry controls, including gradient and row buttons.
    const locked = dirty || Boolean(sheet?.reviews.size);
    $('recipe-editor-fields').disabled = locked;
    $('recipe-edit-guard').hidden = !locked;
    return dirty;
  }
  function note(text, error = false) {
    el('status').textContent = text;
    el('status').dataset.error = String(error);
  }
  function choices() {
    const rows = sheet?.base.rows || [], select = el('specimen');
    select.innerHTML = rows.map((r, i) => {
      const label = r.offset === 0 ? '基准' : `${sheet.base.sweep.vary} ${signed(r.delta_pct)} 点`;
      const saved = sheet.reviews.has(r.offset) ? ' · 已记录' : '';
      return `<option value="${r.offset}">${RecipeSheet.sampleCode(i)} · ${escapeHtml(label)}${saved}</option>`;
    }).join('');
    select.value = row ? String(row.offset) : '';
    select.disabled = !row;
    el('count').textContent = row ? `已记录 ${sheet.reviews.size} / ${rows.length} 份` : '';
  }
  function compare(actual) {
    const stock = sheet?.base.fixed_stock;
    const stockLine = stock && actual ? `固定原料：计划 ${fmt(stock.mass_g)} g，实称 ${fmt(actual.stock_mass_g)} g。下表的元素当量是原料折算量与纯料补加量之和，不是分别称量的克数。` : '';
    el('total').textContent = actual ? `总质量：目标 ${fmt(row.sample_mass_g)} g，实际 ${fmt(actual.total_g)} g（差 ${signed(actual.total_g - row.sample_mass_g)} g）。${stockLine}` : '';
    const massHeading = el('comparison').parentElement?.tHead?.rows[0].cells[1];
    if (massHeading) massHeading.textContent = stock ? '元素当量（g）' : '质量（g）';
    const cell = (target, value) => `<td>${fmt(target)} → ${fmt(value)}<small>Δ ${signed(value - target)}</small></td>`;
    el('comparison').innerHTML = actual ? row.components.map(c => {
      const a = actual.parts.get(c.element);
      return `<tr><th scope="row">${escapeHtml(c.element)}</th>${cell(c.mass_g, a.mass_g)}${cell(c.wt_pct, a.wt_pct)}${cell(c.at_pct, a.at_pct)}</tr>`;
    }).join('') : '';
  }
  function showRecord() {
    const record = row && sheet.reviews.get(row.offset), stock = row && sheet.base.fixed_stock;
    const input = (name, label, grams, hint = '') => {
      const id = `recipe-review-${escapeHtml(name)}`;
      return `<div class="form-group"><label for="${id}">${escapeHtml(label)}（g）<small>目标 ${fmt(grams)} g${hint}</small></label><input id="${id}" type="number" inputmode="decimal" min="0" step="any" required></div>`;
    };
    el('masses').innerHTML = (stock ? input('stock-mass', '固定原料实称', stock.mass_g, '；未投入填 0') : '') +
      (row?.components || []).map(c => stock ? input(`mass-${c.element}`, `${c.element} 纯料实际补加量`, c.add_g, '；未补加填 0')
        : input(`mass-${c.element}`, `${c.element} 实称`, c.mass_g)).join('');
    if (stock) el('stock-mass').value = record?.stock_mass_g ?? '';
    for (const c of row?.components || []) el(`mass-${c.element}`).value = record?.masses_g[c.element] ?? '';
    el('experiment').value = record?.experiment_id ?? '';
    el('tc').value = record?.measured_tc_k ?? '';
    el('note').value = record?.note ?? '';
    savedForm = formState();
    compare(record ? RecipeSheet.actualComposition(sheet.base, record) : null);
    syncActions(); note('');
  }
  function setSheet(next) {
    if (sheet === next) return; // Prediction/model refreshes must not even overwrite an uncommitted edit.
    sheet = next;
    row = next?.base.rows.find(r => r.offset === 0) || null;
    $('recipe-review').open = false;
    choices(); showRecord();
  }
  function readNumber(field, label, optional = false) {
    const input = el(field), raw = input.value.trim();
    if (optional && !raw && !input.validity.badInput) return null;
    const value = Number(raw);
    // Browsers expose an empty value for unfinished numeric input (e.g. "1e"). That's not a missing Tc.
    if (!raw || !input.validity.valid || !Number.isFinite(value) || value < 0 ||
        (value === 0 && /[1-9]/.test(raw.split(/e/i)[0]))) {
      input.focus();
      const hint = optional ? '，未测请留空' : sheet.base.fixed_stock ? '；确实未投料才填 0，称量未知时请勿保存' : '，未称不能用空白代替 0';
      throw new Error(`${label}请填写非负的有限数值${hint}。`);
    }
    return value;
  }
  function save(event, refreshSelection) {
    event.preventDefault();
    if (!row) return;
    try {
      const stock = sheet.base.fixed_stock;
      const record = {experiment_id: el('experiment').value, note: el('note').value, measured_tc_k: readNumber('tc', '实测 Tc', true),
        ...(stock ? {stock_mass_g: readNumber('stock-mass', '固定原料的实际称量')} : {}),
        masses_g: Object.fromEntries(sheet.base.elements.map(e => [e, readNumber(`mass-${e}`, `${e} 的实际${stock ? '纯料补加量' : '称量'}`)]))};
      const actual = RecipeSheet.actualComposition(sheet.base, record); // Validate the whole row before replacement.
      sheet.reviews.set(row.offset, record);
      savedForm = formState();
      choices(); compare(actual); syncActions(); refreshSelection();
      note(sheet.selected.has(row.offset) ? '本份已保存，可导出所选称量 CSV。' : '本份已保存，但未勾选；要导出这份记录，请先勾选此样品。');
    } catch (error) { syncActions(); note(error.message, true); }
  }
  function readyToExport(selected) {
    if (!row || !selected.has(row.offset) || !syncActions()) return true;
    $('recipe-review').open = true;
    note('所选样品中有未保存的修改，请先保存本份或撤销修改，再导出。', true);
    el('save').focus();
    return false;
  }
  function init(refreshSelection) {
    el('specimen').addEventListener('change', () => {
      const next = sheet?.base.rows.find(r => String(r.offset) === el('specimen').value), dirty = syncActions();
      if (!next || dirty) {
        el('specimen').value = row ? String(row.offset) : '';
        if (dirty) note('本份输入尚未保存，请先保存或撤销修改，再切换样品。', true);
        return;
      }
      row = next; showRecord();
    });
    // Check silent autofill, too, before a pointer or keyboard user begins to edit the base.
    const editor = $('recipe-editor-fields');
    editor.addEventListener('pointerdown', syncActions, true);
    editor.addEventListener('focusin', syncActions);
    el('form').addEventListener('input', () => note(syncActions() ? '本份修改尚未保存。' : ''));
    el('form').addEventListener('submit', event => save(event, refreshSelection));
    el('reset').addEventListener('click', () => { showRecord(); note('已撤销本份未保存的修改。'); el('specimen').focus(); });
    el('delete').addEventListener('click', () => {
      if (!row || !sheet.reviews.has(row.offset) || !confirm('确定删除本份已保存的实称记录？其他样品不变。')) return;
      sheet.reviews.delete(row.offset); choices(); showRecord(); refreshSelection();
      note('已删除本份记录。'); el('specimen').focus();
    });
  }
  return { init, setSheet, readyToExport, hasWork: () => Boolean(sheet?.reviews.size) || formState() !== savedForm };
})();
