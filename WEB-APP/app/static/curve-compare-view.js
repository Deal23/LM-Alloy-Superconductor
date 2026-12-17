/* The comparison is a read-only view of registered sweeps, not of the CSV selection or editor drafts. */
const CurveCompareView = (() => {
  const el = name => document.getElementById(`curve-compare-${name}`), entries = new Map();
  let sheet = null, dialog, launcher, parsed = new WeakMap(), pair = null, plotWidth = 0;

  function available() {
    if (!sheet) return false;
    let count = 0;
    for (const runs of sheet.curves.values()) {
      count += runs.length;
      if (count >= 2) return true;
    }
    return false;
  }

  function fillOptions() {
    const oldA = el('a').value, oldB = el('b').value, latest = new Map();
    entries.clear();
    sheet.base.rows.forEach(({offset}, index) => {
      const runs = sheet.curves.get(offset);
      if (!runs?.length) return;
      const sample = RecipeSheet.sampleCode(index), experimentId = sheet.reviews?.get(offset)?.experiment_id ?? '';
      runs.forEach((record, i) => {
        const run = i + 1, key = `${offset}:${run}`;
        entries.set(key, {record, offset, sample, run, experimentId});
        latest.set(offset, key);
      });
    });
    const keys = [...entries.keys()], newest = [...latest.values()];
    const first = newest.length > 1 ? latest.get(0) ?? newest[0] : keys.at(-2);
    const second = newest.length > 1 ? newest.find(key => key !== first) : keys.at(-1);
    const a = entries.has(oldA) && oldA !== oldB ? oldA : first === oldB ? second : first;
    const b = entries.has(oldB) && oldB !== a ? oldB : second === a ? first : second;
    for (const [name, value] of [['a', a], ['b', b]]) {
      const options = keys.map(key => {
        const {record, sample, run, experimentId} = entries.get(key), option = document.createElement('option');
        option.value = key;
        option.textContent = `${sample} · 第 ${run} 次 · ${record.source}${experimentId ? ` · ${experimentId}` : ''}`;
        return option;
      });
      el(name).replaceChildren(...options); el(name).value = value;
    }
  }

  function read(entry) {
    const {record, sample, run, experimentId} = entry;
    let data = parsed.get(record);
    if (!data) {
      data = CurveComparison.read(record);
      if (Object.isFrozen(record)) parsed.set(record, data);
    }
    // Only the sweep is immutable. The same run can acquire a new experiment ID on review.
    return {...data, sample, run, experimentId};
  }
  function reading(value, unit = '') {
    if (!Number.isFinite(value)) return '未确定';
    const rounded = Number(value.toPrecision(7));
    return `${Number.isFinite(rounded) ? rounded : value}${unit}`;
  }
  const fields = [
    ['Tc10（K）', d => reading(d.metrics.tc10)], ['Tc50（K）', d => reading(d.metrics.tc50)],
    ['Tc90（K）', d => reading(d.metrics.tc90)], ['10–90% 宽度（K）', d => reading(d.metrics.width)],
    ['参考窗（K）', d => `${d.min}–${d.max}`], ['Rn（Ω）', d => reading(d.metrics.normal)],
    ['扫温方向', d => d.direction === 'warming' ? '升温' : '降温'],
  ];
  function renderTable(a, b) {
    el('head-a').textContent = `A · ${a.sample} 第 ${a.run} 次`;
    el('head-b').textContent = `B · ${b.sample} 第 ${b.run} 次`;
    const rows = fields.map(([title, get]) => {
      const row = document.createElement('tr'), th = document.createElement('th');
      th.scope = 'row'; th.textContent = title; row.append(th);
      for (const data of [a, b]) {
        const td = document.createElement('td'); td.textContent = get(data); row.append(td);
      }
      return row;
    });
    el('rows').replaceChildren(...rows);
  }
  function clearResult() {
    pair = null; plotWidth = 0;
    el('export').disabled = true; el('result').hidden = true;
    for (const id of ['plot', 'plot-note', 'rows', 'delta', 'notice', 'status']) el(id).replaceChildren();
    el('head-a').textContent = 'A'; el('head-b').textContent = 'B';
  }
  function draw() {
    if (!dialog.open || !pair) return;
    const mount = el('plot'), mode = el('mode').value;
    plotWidth = mount.clientWidth;
    try {
      CurveOverlay.draw(mount, pair.a, pair.b, mode); el('plot-note').textContent = '';
    } catch (error) {
      // A quotient can overflow even when both curves and their criteria are valid.
      mount.replaceChildren();
      el('plot-note').textContent = error?.message || (mode === 'normalized' ? '无法绘制归一曲线，请切换到原始电阻。' : '无法绘制原始电阻曲线。');
    }
  }
  function renderPair() {
    if (!dialog.open) return;
    pair = null; el('export').disabled = true; el('status').textContent = '';
    const keyA = el('a').value, keyB = el('b').value, left = entries.get(keyA), right = entries.get(keyB);
    for (const option of el('a').options) option.disabled = option.value === keyB;
    for (const option of el('b').options) option.disabled = option.value === keyA;
    if (!left || !right || keyA === keyB) {
      clearResult(); el('status').textContent = '请选择两条不同的记录。'; return;
    }
    try {
      const a = read(left), b = read(right), {deltaTc50, overlap} = CurveComparison.compare(a, b);
      renderTable(a, b);
      el('delta').textContent = `Tc50 温差（B−A）：${deltaTc50 > 0 ? '+' : ''}${reading(deltaTc50, ' K')}`;
      const notes = [];
      if (a.direction !== b.direction) notes.push('扫温方向不同');
      if (a.min !== b.min || a.max !== b.max) notes.push('参考窗不同');
      if (overlap === null) notes.push('没有共同温区');
      else if (overlap.min === overlap.max) notes.push(`温区仅在 ${reading(overlap.min, ' K')} 相接`);
      el('notice').textContent = notes.length ? notes.join('；') + '。' : '';
      pair = {a, b, left, right}; el('export').disabled = false; el('result').hidden = false;
    } catch (error) {
      clearResult(); el('status').textContent = `未能比较所选记录：${error.message}`; return;
    }
    draw();
  }

  function download() {
    if (!dialog.open || !pair || el('export').disabled) return;
    const current = (id, entry) => entries.get(el(id).value) === entry && sheet.curves.get(entry.offset)?.[entry.run - 1] === entry.record &&
      (sheet.reviews?.get(entry.offset)?.experiment_id ?? '') === entry.experimentId;
    if (!current('a', pair.left) || !current('b', pair.right)) {
      // A silent select change (or a replaced record) must not download the previous comparison.
      setSheet(sheet); return;
    }
    try {
      const {a, b} = pair, csv = CurveComparison.toCsv(a, b);
      const time = new Date().toISOString().replace(/[:.]/g, '-');
      downloadBlob(new Blob([csv], {type: 'text/csv;charset=utf-8'}), `LMSC_rt_${a.sample}-${a.run}_vs_${b.sample}-${b.run}_${time}.csv`);
      el('status').textContent = '';
    } catch (error) { el('status').textContent = `未能导出判据 CSV：${error.message}`; }
  }
  function open() {
    if (dialog.open || !available()) return;
    fillOptions(); dialog.showModal(); renderPair();
  }
  function close() { if (dialog?.open) dialog.close(); }
  function setSheet(next) {
    const changed = next !== sheet;
    sheet = next;
    if (changed) { parsed = new WeakMap(); entries.clear(); }
    if (!dialog) return;
    const ready = available();
    launcher.hidden = launcher.disabled = !ready;
    if (changed) {
      close(); clearResult();
      el('a').replaceChildren(); el('b').replaceChildren(); el('mode').value = 'normalized';
    } else if (dialog.open) {
      if (!ready) { close(); clearResult(); }
      else { fillOptions(); renderPair(); }
    }
  }
  function init() {
    if (dialog || !el('dialog')) return;
    launcher = document.getElementById('recipe-curve-compare');
    if (!launcher) return;
    dialog = el('dialog');
    launcher.addEventListener('click', open); el('close').addEventListener('click', close);
    dialog.addEventListener('close', () => {
      if (dialog.open) return; // A queued close event can arrive after the dialog was reopened.
      entries.clear(); clearResult();
      (launcher.hidden || launcher.disabled ? document.getElementById('recipe-sheet-heading') : launcher)?.focus();
    });
    for (const id of ['a', 'b']) el(id).addEventListener('change', renderPair);
    el('swap').addEventListener('click', () => {
      const a = el('a'), b = el('b'), previous = a.value;
      a.value = b.value; b.value = previous; renderPair();
    });
    el('mode').addEventListener('change', draw); el('export').addEventListener('click', download);
    const resized = () => {
      if (!dialog.open || !pair) return;
      const width = el('plot').clientWidth;
      if (width > 0 && width !== plotWidth) draw();
    };
    if (typeof ResizeObserver !== 'undefined') new ResizeObserver(resized).observe(el('plot'));
    else window.addEventListener('resize', resized);
    setSheet(sheet);
  }
  return Object.freeze({init, setSheet, close});
})();
