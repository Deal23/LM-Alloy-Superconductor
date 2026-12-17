/* Measurements stay on the plain weighing sheet, never on a prediction or API request. */
const WeighReview = (() => {
  const el = name => $(`recipe-review-${name}`);
  const fmt = n => {
    const rounded = Number(n.toPrecision(6));
    return String(Number.isFinite(rounded) ? rounded : n);
  };
  const signed = n => (n > 0 ? '+' : '') + fmt(n);
  let sheet = null, row = null, savedForm = '', reportedDraft = '';
  let inline = false, parkedFocus = null, draftChanged = () => {};

  // Compare the actual controls, not only input events (autofill and invalid number edits can bypass them).
  function formState() {
    if (!row) return '';
    const fields = ['experiment', 'tc', 'note', ...(sheet.base.fixed_stock ? ['stock-mass'] : []), ...sheet.base.elements.map(e => `mass-${e}`)];
    return JSON.stringify(fields.map(name => { const input = el(name); return [input.value, input.validity.badInput]; }));
  }
  const isDirty = () => formState() !== savedForm;
  const hasRecords = () => Boolean(sheet?.reviews.size || sheet?.curves?.size);
  const hasWork = () => hasRecords() || isDirty();
  function syncLock() {
    const current = formState(), dirty = current !== savedForm, recorded = row && sheet.reviews.has(row.offset);
    el('reset').hidden = !dirty;
    el('delete').hidden = el('result').hidden = dirty || !recorded;
    // The native fieldset locks the recipe geometry, not the specimen editor or selection.
    const locked = dirty || hasRecords();
    $('recipe-editor-fields').disabled = locked;
    $('recipe-edit-guard').hidden = !locked;
    const draft = dirty ? current : '';
    if (reportedDraft !== draft) { reportedDraft = draft; draftChanged(); }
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
      const marked = sheet.reviews.has(r.offset) ? ' · 已记入本批' : '';
      return `<option value="${r.offset}">${RecipeSheet.sampleCode(i)} · ${escapeHtml(label)}${marked}</option>`;
    }).join('');
    select.value = row ? String(row.offset) : '';
    select.disabled = !row;
    el('count').textContent = row ? `本批已记入 ${sheet.reviews.size} / ${rows.length} 份` : '';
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
    const input = (name, label, grams) => {
      const id = `recipe-review-${escapeHtml(name)}`;
      return `<div class="form-group"><label for="${id}">${escapeHtml(label)}（g）<small>目标 ${fmt(grams)} g</small></label><input id="${id}" type="number" inputmode="decimal" min="0" step="any" required></div>`;
    };
    const source = stock?.formula || (stock?.basis === 'mass_ratio' ? `${RecipeSheet.ratioText(stock.components)}，质量比` : '');
    const feed = stock ? `母体${source ? `（${source}）` : ''}每份只称一次；元素栏只填补加纯料。` : '';
    el('feed-hint').textContent = row ? `${feed}未知质量留空，未投入才填 0。` : '';
    el('masses').innerHTML = (stock ? input('stock-mass', '固定原料实称', stock.mass_g) : '') +
      (row?.components || []).map(c => stock ? input(`mass-${c.element}`, `${c.element} 纯料实际补加量`, c.add_g)
        : input(`mass-${c.element}`, `${c.element} 实称`, c.mass_g)).join('');
    if (stock) el('stock-mass').value = record?.stock_mass_g ?? '';
    for (const c of row?.components || []) el(`mass-${c.element}`).value = record?.masses_g[c.element] ?? '';
    el('experiment').value = record?.experiment_id ?? '';
    el('tc').value = record?.measured_tc_k ?? '';
    el('note').value = record?.note ?? '';
    savedForm = formState();
    compare(record ? RecipeSheet.actualComposition(sheet.base, record) : null);
    syncLock(); note('');
  }

  // Keep the live controls (even an unfinished number) out of the table while its rows are replaced.
  function moveEditor(details, host) {
    if (!host || details.parentElement === host) return;
    if (host.moveBefore) host.moveBefore(details, null); // State-preserving DOM move, including focus and selection.
    else host.appendChild?.(details);
  }
  function park() {
    if (!inline) return;
    const details = $('recipe-review'), home = el('home');
    if (!home || details.parentElement === home) return;
    parkedFocus = details.contains?.(document.activeElement) ? document.activeElement : null;
    moveEditor(details, home);
  }
  function dock() {
    if (!inline) return;
    moveEditor($('recipe-review'), el(`slot-${row.offset}`) || el('home'));
    if (parkedFocus && parkedFocus !== document.activeElement) parkedFocus.focus({preventScroll: true});
    parkedFocus = null;
  }
  function edit(offset, keepSelector = false) {
    const next = sheet?.base.rows.find(r => String(r.offset) === String(offset));
    const select = el('specimen'), details = $('recipe-review');
    if (!next) { select.value = row ? String(row.offset) : ''; return false; }
    if (syncLock() && row !== next) {
      select.value = String(row.offset); details.open = true;
      note('本份有未记入的实称修改，请先记入本批或撤销修改，再切换样品。', true);
      (keepSelector ? select : el('save')).focus();
      return false;
    }
    if (row !== next) { row = next; showRecord(); } // Reopening the same specimen must not reset a draft.
    select.value = String(row.offset); inline = true; dock(); details.open = true;
    const firstMass = sheet.base.fixed_stock ? 'stock-mass' : `mass-${row.components[0].element}`;
    (keepSelector ? select : el(firstMass)).focus();
    return true;
  }
  function setSheet(next) {
    if (sheet === next) return; // Prediction/model refreshes must not even overwrite an uncommitted edit.
    park(); inline = false; parkedFocus = null;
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
      const hint = optional ? '（K），未测请留空' : '（g）；未知质量不能记入本批，确实未投入才填 0';
      throw new Error(`${label}请填写非负的有限数值${hint}。`);
    }
    return value;
  }
  function save(event, onRecordChange) {
    event.preventDefault();
    if (!row) return;
    let record, actual;
    try {
      const stock = sheet.base.fixed_stock;
      record = {
        ...(stock ? {stock_mass_g: readNumber('stock-mass', '固定原料的实际称量')} : {}),
        masses_g: Object.fromEntries(sheet.base.elements.map(e => [e, readNumber(`mass-${e}`, `${e} 的实际${stock ? '纯料补加量' : '称量'}`)])),
        experiment_id: el('experiment').value, measured_tc_k: readNumber('tc', '实测 Tc', true), note: el('note').value};
      actual = RecipeSheet.actualComposition(sheet.base, record); // Validate the whole row before replacement.
    } catch (error) { syncLock(); note(error.message, true); return; }
    const offset = row.offset;
    if (sheet.reviews.has(offset) && !isDirty()) { note('本份实称已记入本批，没有新的修改。'); return; }
    sheet.reviews.set(offset, record); savedForm = formState();
    choices(); compare(actual); syncLock();
    note(sheet.selected.has(offset) ? '本份实称已记入本批。' : '本份实称已记入本批；样品未勾选，不纳入称量 CSV。');
    onRecordChange(offset);
  }
  function readyToExport(selected) {
    if (!row || !syncLock() || !selected.has(row.offset)) return true;
    $('recipe-review').open = true;
    note('所选样品有未记入的实称修改，请先记入本批或撤销修改，再导出。', true);
    el('save').focus();
    return false;
  }
  function init(onRecordChange, onDraftChange = () => {}) {
    draftChanged = onDraftChange;
    // Leave arrow-key focus on the selector when it moves along with the form.
    el('specimen').addEventListener('change', () => edit(el('specimen').value, true));
    const editor = $('recipe-editor-fields');
    editor.addEventListener('pointerdown', syncLock, true);
    editor.addEventListener('focusin', syncLock);
    el('form').addEventListener('focusin', syncLock); // Also reveal reset when an external guard returns to an autofilled form.
    el('form').addEventListener('input', () => note(syncLock() ? '本份修改尚未记入本批。' : ''));
    el('form').addEventListener('submit', event => save(event, onRecordChange));
    el('reset').addEventListener('click', () => { showRecord(); note('已撤销本份修改，本批记录未变。'); el('specimen').focus(); });
    el('delete').addEventListener('click', () => {
      if (!row || !sheet.reviews.has(row.offset)) return;
      if (syncLock()) { note('本份有未记入的修改。要删除原记录，请先撤销修改。', true); el('reset').focus(); return; }
      if (!confirm('确定从本批删除这份实称记录？其他样品不变。')) return;
      const offset = row.offset;
      sheet.reviews.delete(offset); choices(); showRecord();
      note('已从本批删除本份实称记录。'); onRecordChange(offset); el('specimen').focus();
    });
  }
  return { init, setSheet, edit, park, dock, isDirty, hasWork, syncLock, readyToExport };
})();
