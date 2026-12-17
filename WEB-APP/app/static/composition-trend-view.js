/* On-demand projection of saved weighings and individual measured sweeps. No model or storage. */
const CompositionTrendView = (() => {
  const el = key => document.getElementById(`recipe-trend-${key}`);
  let dialog, launcher, sheet = null, cache = new WeakMap(), data = null, result = null;
  let configured = false, plotWidth = 0;

  function clear() {
    result = null; plotWidth = 0; el('result').hidden = el('export').disabled = true;
    for (const key of ['summary', 'notice', 'rows', 'plot', 'plot-note', 'status']) el(key).replaceChildren();
  }
  function draw() {
    if (!dialog.open || !result) return;
    const mount = el('plot'); plotWidth = mount.clientWidth;
    el('plot-note').textContent = '';
    try { CompositionTrendPlot.draw(mount, result); }
    catch (error) { mount.replaceChildren(); el('plot-note').textContent = `未能绘制散点图：${error.message}`; }
  }
  const node = (tag, text) => { const n = document.createElement(tag); n.textContent = text; return n; };
  function numberLabels(values) {
    // Round for reading, but never make two distinct measured values in a column look identical.
    const nums = [...new Set(values.filter(Number.isFinite))];
    for (let digits = 7; ; ++digits) {
      const labels = new Map(nums.map(n => {
        const rounded = Number(n.toPrecision(digits));
        return [n, String(Number.isFinite(rounded) ? rounded : n)];
      }));
      if (new Set(labels.values()).size === nums.length || digits === 17) return labels;
    }
  }
  function table(view) {
    const unit = `${view.element}（${view.basis}.%）`;
    el('actual-col').textContent = `实称 ${unit}`; el('target-col').textContent = `目标 ${unit}`;
    const pct = numberLabels(view.rows.flatMap(r => [r.x, r.target])), tc = numberLabels(view.rows.map(r => r.tc50));
    const rows = view.rows.map(r => {
      const tr = document.createElement('tr'), sample = node('th', `${r.sample} · 第 ${r.run} 次`); sample.scope = 'row';
      if (r.experimentId) sample.append(node('span', r.experimentId));
      const value = node('td', tc.get(r.tc50) ?? '未确定');
      if (r.tc50 === null && r.note) {
        const reason = document.createElement('details'); reason.append(node('summary', '未确定'), node('p', r.note)); value.replaceChildren(reason);
      }
      tr.append(sample, node('td', pct.get(r.x)), node('td', pct.get(r.target)), value,
        node('td', `${r.direction === 'warming' ? '升温' : '降温'} · ${r.min}–${r.max}`), node('td', r.source));
      return tr;
    });
    el('rows').replaceChildren(...rows);
    el('details-title').textContent = `逐次测量（${rows.length} 条）`;
  }
  function project() {
    if (!dialog.open || !data) return;
    try {
      const view = CompositionTrend.project(data, el('element').value, el('basis').value, el('direction').value);
      const pts = view.points, missing = view.rows.length - pts.length, notes = [];
      el('summary').textContent = pts.length ? `${new Set(pts.map(r => r.offset)).size} 份样品入图 · ${pts.length} 次测量` : '当前没有可绘的 Tc50';
      if (pts.length === 1) notes.push('只有一个实测点，不能判断配比趋势');
      else if (pts.length && new Set(pts.map(r => r.x)).size === 1) notes.push(`入图样品的 ${view.element} 实称含量相同，不能判断其配比趋势`);
      if (new Set(pts.map(r => r.direction)).size > 1) notes.push('含升温与降温');
      if (pts.some(r => r.min !== pts[0].min || r.max !== pts[0].max)) notes.push('参考窗不同');
      if (missing) notes.push(`${missing} 次 Tc50 未确定，未入图`);
      if (view.missingWeigh) notes.push(`${view.missingWeigh} 份样品有曲线、无实称`);
      if (view.missingCurve) notes.push(`${view.missingCurve} 份样品有实称、无曲线`);
      el('notice').textContent = notes.length ? notes.join('；') + '。' : '';
      table(view); result = view; el('status').textContent = ''; el('result').hidden = false; el('export').disabled = !view.rows.length;
      draw();
    } catch (error) { clear(); el('status').textContent = `未能生成趋势：${error.message}`; }
  }
  function refresh() {
    if (!dialog.open) return;
    try {
      data = CompositionTrend.collect(sheet, cache);
      if (!configured) {
        const options = data.elements.map(s => { const o = node('option', s); o.value = s; return o; });
        el('element').replaceChildren(...options); el('element').value = data.defaultElement;
        el('basis').value = data.defaultBasis; el('direction').value = 'all'; configured = true;
      }
      const directions = new Set(data.runs.map(r => r.direction));
      el('dir-field').hidden = directions.size < 2;
      if (directions.size < 2) el('direction').value = 'all';
      project();
    } catch (error) { data = null; clear(); el('status').textContent = `未能读取本批记录：${error.message}`; }
  }
  const ready = () => typeof CompositionTrend !== 'undefined' && CompositionTrend.eligible(sheet);
  function close() { if (dialog?.open) dialog.close(); }
  function setSheet(next) {
    const changed = sheet !== next; sheet = next;
    if (changed) { cache = new WeakMap(); configured = false; data = null; }
    if (!dialog) return;
    const available = ready();
    launcher.hidden = launcher.disabled = !available;
    if (changed || !available) {
      close(); clear(); data = null; configured = false;
      el('element').replaceChildren(); el('details').open = false; el('dir-field').hidden = true;
    } else if (dialog.open) refresh();
  }
  function download() {
    if (!dialog.open || !result || el('export').disabled) return;
    if (!ready()) { setSheet(sheet); return; }
    // Export the visible controls and latest saved reviews, even after a silent form change.
    refresh();
    if (!result || !result.rows.length) return;
    try {
      const csv = CompositionTrend.toCsv(result), time = new Date().toISOString().replace(/[:.]/g, '-');
      downloadBlob(new Blob([csv], {type: 'text/csv;charset=utf-8'}), `LMSC_Tc50_${result.element}_${result.basis}_${result.direction}_${time}.csv`);
    } catch (error) { el('status').textContent = `未能导出趋势 CSV：${error.message}`; }
  }
  function init() {
    if (dialog || !el('dialog') || !el('open')) return;
    dialog = el('dialog'); launcher = el('open');
    launcher.addEventListener('click', () => { if (!dialog.open && ready()) { dialog.showModal(); refresh(); } });
    el('close').addEventListener('click', close);
    dialog.addEventListener('close', () => {
      if (dialog.open) return; // A queued close must not clear a subsequent open.
      data = null; clear(); el('details').open = false;
      const section = document.getElementById('section-recipes');
      if (!section || section.classList.contains('active')) (launcher.hidden ? document.getElementById('recipe-sheet-heading') : launcher)?.focus();
    });
    for (const key of ['element', 'basis', 'direction']) el(key).addEventListener('change', project);
    el('export').addEventListener('click', download);
    const resized = () => { if (dialog.open && result && el('plot').clientWidth > 0 && el('plot').clientWidth !== plotWidth) draw(); };
    if (typeof ResizeObserver === 'undefined') window.addEventListener('resize', resized);
    else new ResizeObserver(resized).observe(el('plot'));
    setSheet(sheet);
  }
  return Object.freeze({init, setSheet, close});
})();
