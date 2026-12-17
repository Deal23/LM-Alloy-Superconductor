/* A single local sweep. TransitionMath owns parsing and the numerical criteria. */
const TransitionView = (() => {
  const el = name => document.getElementById(`rt-${name}`);
  const INPUT_LABEL = '输入文本', MISSING_MATH = '分析组件未载入，请刷新页面后重试。';
  const hasMath = () => typeof TransitionMath !== 'undefined' && typeof TransitionMath?.parseSweep === 'function' && typeof TransitionMath.isDemo === 'function';
  const sweepDirection = {warming: '升温', cooling: '降温'};
  const MAX_BYTES = 1024 * 1024, MAX_POINTS = 10000;
  const levels = [{pct: 10, key: 'tc10', symbol: '●'}, {pct: 50, key: 'tc50', symbol: '◆'}, {pct: 90, key: 'tc90', symbol: '▲'}];
  const finite = Number.isFinite;
  let initialized = false, sheet = null, plotWidth = 0;
  let fileId = 0, reading = false, origin = null, demoBounds = false;
  let sample = null, standaloneDraft = null;

  function message(id, text, error = false) {
    if (el(id).textContent !== text) el(id).textContent = text;
    el(id).dataset.error = String(error);
  }
  const status = (text, error) => message('status', text, error);
  function attachControl() {
    const button = el('attach'), bound = sample && !sample.inspecting;
    button.hidden = !bound; button.disabled = !bound || !sheet;
    const verb = sheet && !finite(sheet.metrics.tc50) ? '将未确定的 Tc50 记入' : '将 Tc50 记入';
    button.textContent = bound ? `${verb} ${sample.label} 并返回` : '记入样品并返回';
  }
  function clearResult() {
    sheet = null; attachControl();
    el('export').disabled = true;
    message('attach-note', '');
    el('result').hidden = true;
    for (const id of ['source', 'normal', 'width', 'window', 'plot', 'thresholds', 'notes']) el(id).replaceChildren();
    el('advisory').hidden = true;
  }
  function clearErrors() {
    for (const id of ['input', 'ref-min', 'ref-max', 'file']) el(id).removeAttribute('aria-invalid');
  }
  function invalid(field, message) { throw Object.assign(new Error(message), {field}); }
  function format(value, digits = 7) {
    // Keep small non-zero readings and avoid rounding large finite readings to Infinity.
    const [m, exp] = value.toPrecision(digits).split('e');
    const mantissa = m.includes('.') ? m.replace(/0+$/, '').replace(/\.$/, '') : m;
    return exp === undefined ? mantissa : `${mantissa}e${Number(exp)}`;
  }
  const readingText = (value, unit = '') => finite(value) ? format(value) + unit : '未确定';
  function thresholdText(normal, pct) {
    if (!finite(normal)) return '未确定';
    const value = normal * (pct / 100);
    if (value >= 2 ** -1022) return format(value);
    // Scale in decimal: even a fraction of the smallest positive reading is not zero ohms.
    const [m, e] = normal.toExponential(16).split('e');
    const [fraction, shift] = (Number(m) * (pct / 100)).toExponential(6).split('e');
    return `${Number(fraction)}e${Number(e) + Number(shift)}`;
  }

  function svgChild(parent, name, attrs, text) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', name);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    parent.append(node);
    return node;
  }
  function position(value, lo, hi) {
    if (lo === hi) return .5;
    return finite(hi - lo) ? (value - lo) / (hi - lo) : (value / 2 - lo / 2) / (hi / 2 - lo / 2);
  }
  function ticks(lo, hi, count) {
    const values = [...new Set(Array.from({length: count}, (_, i) => {
      if (!i || i === count - 1) return i ? hi : lo;
      const t = i / (count - 1);
      return finite(hi - lo) ? lo + (hi - lo) * t : lo * (1 - t) + hi * t;
    }))];
    let digits = 4, labels;
    do { labels = values.map(v => format(v, digits)); digits++; } while (new Set(labels).size < values.length && digits <= 17);
    return values.map((value, i) => ({value, label: labels[i]}));
  }
  function drawPlot(data, width) {
    const {points, metrics, min, max} = data;
    plotWidth = width;
    const height = width < 400 ? 226 : 266;
    const t0 = points[0].t, t1 = points[points.length - 1].t;
    let r0 = 0, r1 = 0;
    for (const {r} of points) { r0 = Math.min(r0, r); r1 = Math.max(r1, r); }
    const ys = ticks(r0, r1, 5);
    const left = Math.max(34, Math.max(...ys.map(t => t.label.length)) * 7.5 + 9), right = width - 10;
    let xs = ticks(t0, t1, width < 400 ? 3 : 5);
    if (Math.max(...xs.map(t => t.label.length)) * 8 + 12 > (right - left) / (xs.length - 1)) xs = ticks(t0, t1, 2);
    // Very close temperatures can need many significant digits to distinguish their endpoints.
    const stagger = xs.length === 2 && (xs[0].label.length + xs[1].label.length) * 8 > right - left;
    const top = 32, bottom = height - (stagger ? 64 : 48);
    const x = t => left + position(t, t0, t1) * (right - left);
    const y = r => bottom - position(r, r0, r1) * (bottom - top);

    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.setAttribute('role', 'img'); svg.setAttribute('aria-labelledby', 'rt-chart-title'); svg.setAttribute('aria-describedby', 'rt-chart-desc');
    const add = (tag, attrs, text) => svgChild(svg, tag, attrs, text);
    const line = (x1, y1, x2, y2, cls) => add('line', {x1, y1, x2, y2, class: cls});
    const label = (cx, cy, text, anchor, cls) => add('text', {x: cx, y: cy, 'text-anchor': anchor, class: cls}, text);
    add('title', {id: 'rt-chart-title'}, `电阻–温度曲线：${data.source}`);
    add('desc', {id: 'rt-chart-desc'}, `${points.length} 个输入点，横轴温度从 ${t0} 到 ${t1} K，纵轴为电阻（Ω）。参考窗 ${min} 至 ${max} K，含 ${metrics.refCount} 点。已确定的判据交点列于下表。`);
    const xMin = x(Math.max(t0, Math.min(t1, min))), xMax = x(Math.max(t0, Math.min(t1, max)));
    add('rect', {x: xMin, y: top, width: xMax - xMin, height: bottom - top, class: 'rt-band'});
    for (const stop of [xMin, xMax]) line(stop, top, stop, bottom, 'rt-band-edge');
    for (const tick of ys) {
      line(left, y(tick.value), right, y(tick.value), 'rt-gridline');
      label(left - 6, y(tick.value) + 4, tick.label, 'end', 'rt-axis-label');
    }
    for (const [i, tick] of xs.entries()) {
      const tx = x(tick.value);
      line(tx, bottom, tx, bottom + 4, 'rt-axis');
      label(tx, bottom + 18 + (stagger && i ? 16 : 0), tick.label, !i ? 'start' : i === xs.length - 1 ? 'end' : 'middle', 'rt-axis-label');
    }
    add('path', {d: `M${left} ${top}V${bottom}H${right}`, class: 'rt-axis'});
    label(left, 18, '电阻 R（Ω）', 'start', 'rt-axis-title');
    label((left + right) / 2, height - 5, '温度 T（K）', 'middle', 'rt-axis-title');
    if (finite(metrics.normal)) line(left, y(metrics.normal), right, y(metrics.normal), 'rt-normal-line');
    const resolved = levels.filter(l => finite(metrics[l.key]) && finite(metrics.normal));
    const thresholdY = pct => y(0) + (y(metrics.normal) - y(0)) * (pct / 100);
    for (const {pct, key} of resolved) {
      const ty = thresholdY(pct);
      line(left, ty, x(metrics[key]), ty, 'rt-threshold-line');
    }
    add('polyline', {points: points.map(p => `${x(p.t).toFixed(2)},${y(p.r).toFixed(2)}`).join(' '), class: 'rt-curve'});
    // Keep all points in the line, but don't create 10,000 individual SVG nodes.
    if (points.length <= 60) for (const p of points) add('circle', {cx: x(p.t), cy: y(p.r), r: 2.7, class: 'rt-data-point'});
    for (const {pct, key} of resolved) {
      const cx = x(metrics[key]), cy = thresholdY(pct);
      const marker = pct === 10 ? add('circle', {cx, cy, r: 4.5, class: 'rt-marker'}) : add('path', {
        d: pct === 50 ? `M${cx} ${cy - 5.5}l5.5 5.5-5.5 5.5-5.5-5.5Z` : `M${cx} ${cy - 5.5}l5.5 10h-11Z`, class: 'rt-marker',
      });
      svgChild(marker, 'title', {}, `Tc${pct}：${readingText(metrics[key], ' K')}（${pct}% Rn）`);
    }
    el('plot').replaceChildren(svg);
  }

  function render(data) {
    const {points, metrics, min, max} = data;
    const synthetic = TransitionMath.isDemo(points, data.source);
    const example = synthetic && data.source !== TransitionMath.demo.label ? ' · 与合成演示曲线一致' : '';
    el('source').textContent = `${data.source}${example} · ${sweepDirection[data.direction]} · ${points.length} 个数据点`;
    el('window').textContent = `参考温区 ${min}–${max} K · ${metrics.refCount} 个参考点`;
    el('normal').textContent = readingText(metrics.normal, ' Ω');
    el('width').textContent = readingText(metrics.width, ' K');
    for (const {pct, key, symbol} of levels) {
      const row = document.createElement('tr'), head = document.createElement('th'), mark = document.createElement('span');
      head.scope = 'row'; mark.className = 'rt-symbol'; mark.setAttribute('aria-hidden', 'true'); mark.textContent = symbol;
      head.append(mark, `Tc${pct}`); row.append(head);
      const resistance = document.createElement('td'), temperature = document.createElement('td');
      resistance.textContent = thresholdText(metrics.normal, pct);
      temperature.textContent = readingText(metrics[key]);
      if (!finite(metrics[key])) temperature.className = 'rt-missing';
      row.append(resistance, temperature);
      el('thresholds').append(row);
    }
    for (const message of metrics.notes) {
      const li = document.createElement('li'); li.textContent = message; el('notes').append(li);
    }
    el('advisory').hidden = !metrics.notes.length;
    el('recipes').hidden = Boolean(sample) || synthetic;
    el('result').hidden = false;
    drawPlot(data, el('plot').clientWidth || 480);
    sheet = data; el('export').disabled = false; attachControl();
    if (sample && !sample.inspecting) {
      const summary = finite(metrics.tc50) ? `Tc50 = ${readingText(metrics.tc50, ' K')}` : 'Tc50 未确定（不是 0 K）';
      message('attach-note', `${summary} · 尚未记入本批`);
    }
  }

  // Mirror the picker, not the source of the text (a restored draft can have a source but no selected file).
  function syncFileName() {
    const file = el('file').files[0];
    el('file-name').textContent = file?.name ?? '';
    return file;
  }
  function clearFile() { el('file').value = ''; syncFileName(); }

  // A textarea normalizes line endings. Keep the file text and its source together until edited.
  function setInput(text, source) {
    el('input').value = text;
    origin = {text, source, value: el('input').value};
  }
  function input() {
    const value = el('input').value;
    if (origin?.value === value) return origin;
    // Autofill or a restored form can change the text without firing an input event.
    if (origin) { origin = null; clearFile(); clearDemoBounds(); }
    return {text: value, source: INPUT_LABEL};
  }
  function currentSheet() {
    if (!sheet || reading || sheet.owner !== sample) return false;
    const {text, source} = input();
    return sheet.text === text && sheet.source === source && sheet.min === el('ref-min').valueAsNumber && sheet.max === el('ref-max').valueAsNumber;
  }
  function bound(id, label) {
    const raw = el(id).value.trim(), value = Number(raw);
    if (!raw || !finite(value) || value < 0) invalid(id, `请填写有效的参考温区${label}（K，不能为负）。`);
    return value;
  }
  function analyze(focus = true) {
    if (reading) return;
    clearResult(); clearErrors();
    try {
      const {text, source} = input();
      if (text.length > MAX_BYTES || new Blob([text]).size > MAX_BYTES) invalid('input', '数据超过 1 MiB，请缩小到一条扫温曲线后重试。');
      if (!text.trim()) invalid('input', sample ? '请先粘贴此样品的两列实测数据，或选择本地文件。' : '请先粘贴两列数据、选择本地文件，或使用合成演示。');
      if (!hasMath()) throw new Error(MISSING_MATH);
      let sweep;
      try { sweep = TransitionMath.parseSweep(text); } catch (error) { invalid('input', error.message); }
      const {points, direction} = sweep;
      if (points.length > MAX_POINTS) invalid('input', '最多支持 10,000 个数据点，请缩小范围后重试。');
      if (sample && !sample.inspecting && TransitionMath.isDemo(points, source)) {
        invalid('input', '这条曲线与随附的合成演示数据相同，不能追加为样品实测记录。请换用实测数据。');
      }
      const min = bound('ref-min', '下限'), max = bound('ref-max', '上限');
      if (min >= max) invalid('ref-max', '参考温区的上限必须大于下限。');
      const metrics = TransitionMath.analyze(points, min, max);
      render({text, points, direction, min, max, metrics, source, owner: sample});
      const count = levels.filter(l => finite(metrics[l.key])).length;
      status(`分析完成，已确定 ${count} / 3 个判据温度。${metrics.notes.length ? '请查看判读提示。' : ''}`);
      if (focus) el('result-heading').focus();
    } catch (error) {
      clearResult(); status(sample?.inspecting ? `已登记的记录无法重新分析：${error.message}` : error.message, true);
      if (error.field) { el(error.field).setAttribute('aria-invalid', 'true'); if (focus) el(error.field).focus(); }
    }
  }
  function cancelRead() { ++fileId; reading = false; el('analyze').disabled = Boolean(sample?.inspecting); }
  function clearDemoBounds() {
    // Example bounds aren't an implicit choice of reference for the user's next sweep.
    if (demoBounds) el('ref-min').value = el('ref-max').value = '';
    demoBounds = false;
  }
  function edited(id) {
    if (sample?.inspecting) return;
    const hadResult = Boolean(sheet);
    if (id === 'input') { cancelRead(); clearFile(); origin = null; clearDemoBounds(); }
    else demoBounds = false;
    clearResult(); clearErrors();
    if (!reading) status(hasSampleDraft() ? '实测草稿尚未记入本批。' : hadResult ? '输入已更改，请重新分析。' : '');
  }
  async function loadFile() {
    if (sample?.inspecting) return;
    cancelRead(); clearResult(); clearErrors();
    const id = fileId, file = syncFileName();
    if (!file) { status('未选择文件，文本框中的数据未变。'); return; }
    try {
      if (file.size > MAX_BYTES) throw new Error('文件超过 1 MiB。');
      reading = true; el('analyze').disabled = true; status('正在本机读取文件');
      let bytes;
      try { bytes = await file.arrayBuffer(); } catch (_) { throw new Error('未能读取所选文件。'); }
      if (id !== fileId) return; // A new file, edit or context superseded this read.
      let text;
      try { text = new TextDecoder('utf-8', {fatal: true, ignoreBOM: true}).decode(bytes); }
      catch (_) { throw new Error('文件不是有效的 UTF-8 文本。'); }
      clearDemoBounds(); setInput(text, `本地文件：${file.name}`);
      status('文件已读入。请核对参考温区，再点击「分析」。');
    } catch (error) {
      if (id !== fileId) return;
      clearFile(); el('file').setAttribute('aria-invalid', 'true');
      status(`${error.message} 原文本未替换；请重选文件或粘贴数据。`, true);
    } finally {
      if (id === fileId) { reading = false; el('analyze').disabled = false; }
    }
  }
  function demo() {
    if (sample) return;
    if (!hasMath()) { status(MISSING_MATH, true); return; }
    const {text, label} = TransitionMath.demo, old = el('input').value.trim();
    if (old && old !== text && !window.confirm('合成演示会替换当前输入和参考温区，是否继续？')) return;
    cancelRead(); clearFile(); setInput(text, label); demoBounds = true;
    el('ref-min').value = '6'; el('ref-max').value = '8'; analyze();
  }
  function modeControls() {
    const inspecting = Boolean(sample?.inspecting), bound = Boolean(sample);
    el('sample').hidden = !bound;
    el('sample-label').textContent = sample?.label ?? '';
    el('sample-help').textContent = !bound ? '' : inspecting
      ? '已登记的实测曲线（只读）· 按原参考温区复核'
      : '实测曲线 · 分析后记入本批，再到称量单保存文件。';
    el('back').textContent = bound ? `${inspecting ? '返回' : '不追加，返回'} ${sample.label}` : '返回样品';
    el('demo').disabled = el('demo').hidden = bound;
    el('demo-download').hidden = el('recipes').hidden = bound;
    el('file-field').hidden = el('file').disabled = el('input-actions').hidden = inspecting;
    el('analyze').disabled = reading || inspecting;
    for (const id of ['input', 'ref-min', 'ref-max']) el(id).readOnly = inspecting;
    el('editor-heading').textContent = inspecting ? '已登记的扫温数据' : '输入扫温数据';
  }
  function resetEditor({text = '', source = INPUT_LABEL, min = '', max = '', demoBounds: example = false} = {}) {
    cancelRead(); clearResult(); clearErrors(); status('');
    clearFile(); setInput(text, source);
    el('ref-min').value = min; el('ref-max').value = max; demoBounds = example;
    modeControls();
  }
  function hasSampleDraft() {
    if (!sample || sample.inspecting) return false;
    return reading || ['input', 'ref-min', 'ref-max'].some(id => el(id).value !== '' || el(id).validity?.badInput);
  }
  function mayDiscard() {
    return !hasSampleDraft() || window.confirm(`样品「${sample.label}」的本次输入尚未追加，确定丢弃并离开吗？`);
  }
  function forSample({label, attach, back}, existing = null) {
    init();
    const inspecting = existing !== null;
    if (typeof label !== 'string' || !label.trim() || typeof back !== 'function' || (!inspecting && typeof attach !== 'function')) {
      throw new TypeError('缺少样品名称或登记、返回操作。');
    }
    if (!initialized || !mayDiscard()) return false;
    if (!sample) {
      const {text, source} = input();
      standaloneDraft = {text, source, min: el('ref-min').value, max: el('ref-max').value, demoBounds, sheet: currentSheet() ? sheet : null};
    }
    sample = {label, attach, back, inspecting};
    if (inspecting) {
      resetEditor({text: typeof existing.text === 'string' ? existing.text : '', source: existing.source ?? INPUT_LABEL,
        min: finite(existing.min) ? String(existing.min) : '', max: finite(existing.max) ? String(existing.max) : ''});
      analyze(false); // Inspect the raw data; never trust a stored midpoint or create another record.
    } else resetEditor();
    el('sample-heading').focus();
    return true;
  }
  function restoreStandalone() {
    const draft = standaloneDraft;
    sample = standaloneDraft = null;
    resetEditor(draft);
    if (draft.sheet) { render(draft.sheet); status('已恢复独立分析结果。'); }
    else if (draft.text || draft.min || draft.max) status('已恢复独立分析草稿。请核对输入后点击「分析」。');
  }
  function leaveSample() {
    if (!sample) return true;
    if (!mayDiscard()) return false;
    restoreStandalone();
    return true;
  }
  function returnToSample() {
    const back = sample?.back;
    if (back && leaveSample()) back();
  }
  function attachMeasurement() {
    if (!sample || sample.inspecting || !sheet || el('attach').disabled) return;
    const failed = text => { message('attach-note', text, true); el('attach-note').focus(); };
    if (!currentSheet()) {
      clearResult(); status('数据或参考温区已更改，请重新分析后追加。', true); el('status').focus(); return;
    }
    const {text, source, min, max, metrics} = sheet, {attach, back} = sample;
    try { attach({text, source, min, max, tc50: finite(metrics.tc50) ? metrics.tc50 : null}); }
    catch (error) { failed(`未能追加：${error?.message || '请检查当前样品后重试。'}`); return; }
    restoreStandalone(); // Already saved; the navigation hook must not ask to discard it.
    back();
  }
  function exportSummary() {
    if (!sheet || el('export').disabled) return;
    if (!currentSheet()) {
      clearResult(); status('输入已更改，请重新分析后导出。'); return;
    }
    const {points, min, max, metrics} = sheet;
    const rows = [
      ['数据来源', '点数', '参考下限_K', '参考上限_K', '参考点数', 'Rn_ohm', 'Tc10_K', 'Tc50_K', 'Tc90_K', 'DeltaT90_10_K', '判据定义', '判读提示', '原始扫温方向'],
      [sheet.source, points.length, min, max, metrics.refCount, metrics.normal, metrics.tc10, metrics.tc50, metrics.tc90, metrics.width,
        'Rn 为参考温区（含端点）内电阻的算术平均值；只在参考温区下限及以下对 10%、50%、90% Rn 作线性插值，不外推；ΔT = Tc90 − Tc10。百分比判据不能证明超导转变或零电阻。', metrics.notes.join('；'), sweepDirection[sheet.direction]],
    ];
    const cell = value => value == null ? '' : typeof value === 'number' ? (finite(value) ? String(value) : '') : csvCell(value);
    try {
      const csv = '\uFEFF' + rows.map(row => row.map(cell).join(',')).join('\r\n') + '\r\n';
      downloadBlob(new Blob([csv], {type: 'text/csv;charset=utf-8'}), 'LMSC_rt_summary.csv');
      status('已生成摘要 CSV；未确定的数值保留为空。');
    } catch (_) { status('未能导出摘要，请检查浏览器下载设置后重试。', true); }
  }
  function init() {
    if (initialized || !el('form')) return;
    initialized = true;
    el('form').addEventListener('submit', e => { e.preventDefault(); if (!sample?.inspecting) analyze(); });
    for (const id of ['input', 'ref-min', 'ref-max']) el(id).addEventListener('input', () => edited(id));
    el('demo').addEventListener('click', demo); el('file').addEventListener('change', loadFile);
    el('file').addEventListener('cancel', syncFileName);
    el('export').addEventListener('click', exportSummary);
    el('attach').addEventListener('click', attachMeasurement); el('back').addEventListener('click', returnToSample);
    globalThis.addEventListener?.('beforeunload', e => {
      if (hasSampleDraft()) { e.preventDefault(); e.returnValue = true; }
    });
    if (typeof ResizeObserver !== 'undefined') new ResizeObserver(() => {
      const width = el('plot').clientWidth;
      if (sheet && width > 0 && width !== plotWidth) drawPlot(sheet, width);
    }).observe(el('plot'));
    modeControls(); clearResult(); syncFileName();
  }
  return Object.freeze({init, forSample, leaveSample});
})();
