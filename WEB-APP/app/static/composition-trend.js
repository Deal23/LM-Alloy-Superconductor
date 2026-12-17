/* Read-only join of saved weighings and measured sweeps, by offset within this sheet only. */
const CompositionTrend = (() => {
  const object = v => v !== null && typeof v === 'object' && !Array.isArray(v);
  const isMap = v => Object.prototype.toString.call(v) === '[object Map]';
  const percent = n => Number.isFinite(n) && n >= 0 && n <= 100;

  // The launcher must be cheap, including on batches with long curves or unresolved midpoints.
  function eligible(sheet) {
    if (!Array.isArray(sheet?.base?.rows) || !isMap(sheet.reviews) || !isMap(sheet.curves)) return false;
    const paired = new Set();
    for (const row of sheet.base.rows) {
      const offset = row?.offset;
      if (sheet.reviews.has(offset) && sheet.curves.get(offset)?.length > 0) paired.add(offset);
      if (paired.size >= 2) return true;
    }
    return false;
  }

  function checkAxes(elements, element, basis, direction) {
    if (!elements.includes(element)) throw new Error('请选择当前称量单中的横轴元素。');
    if (basis !== 'wt' && basis !== 'at') throw new Error('横轴基准须为 wt.% 或 at.%。');
    if (!['all', 'warming', 'cooling'].includes(direction)) throw new Error('请选择全部、升温或降温方向。');
  }

  function percentages(elements, parts, label) {
    if (parts.size !== elements.length) throw new Error(`${label}的元素明细缺失或重复。`);
    let wtSum = 0, atSum = 0;
    const result = Object.fromEntries(elements.map(e => {
      const part = parts.get(e);
      if (!percent(part?.wt_pct) || !percent(part.at_pct)) throw new Error(`${e} 的${label}百分比不完整或超出范围。`);
      wtSum += part.wt_pct; atSum += part.at_pct;
      return [e, {wt: part.wt_pct, at: part.at_pct}];
    }));
    if (Math.abs(wtSum - 100) > 1e-6 || Math.abs(atSum - 100) > 1e-6) throw new Error(`${label}的百分比合计须为 100。`);
    return result;
  }

  function specimen(base, row, review) {
    const {elements} = base;
    if (!object(review.masses_g) || Object.keys(review.masses_g).some(e => !elements.includes(e)) ||
        (!base.fixed_stock && Object.hasOwn(review, 'stock_mass_g'))) throw new Error('实称记录与本单的称量项目不符。');
    const weighed = RecipeSheet.actualComposition(base, review);
    if (!Array.isArray(row.components) || row.components.length !== elements.length) throw new Error('计划配比的元素明细不完整。');
    const target = new Map(row.components.map(c => [c?.element, c]));
    return {experimentId: weighed.experiment_id, actual: percentages(elements, weighed.parts, '实称配比'), nominal: percentages(elements, target, '计划配比')};
  }

  function measurement(record, cache) {
    if (!object(record)) throw new Error('曲线记录不完整。');
    const immutable = Object.isFrozen(record);
    if (immutable && cache.has(record)) return cache.get(record);
    if (typeof CurveComparison === 'undefined' || typeof CurveComparison?.read !== 'function') throw new Error('曲线判读组件未载入，请刷新页面后重试。');
    const {source, direction, min, max, metrics} = CurveComparison.read(record);
    const {normal, tc50, notes} = metrics;
    if (!['warming', 'cooling'].includes(direction) || !Number.isFinite(normal) || normal <= 0 ||
        (tc50 !== null && (!Number.isFinite(tc50) || tc50 < 0))) throw new Error('曲线的扫温方向、Rn 或 Tc50 判读结果无效。');
    // The numerical result, not the wording of an advisory, decides whether the observation is plottable.
    const note = tc50 === null ? notes.filter(s => s.includes('50%')).join('；') || '本次曲线未确定 Tc50。' : '';
    // Do not retain parsed point arrays or bind the curve to a specimen/experiment in this cache.
    const result = Object.freeze({source, direction, min, max, normal, tc50, note});
    if (immutable) cache.set(record, result);
    return result;
  }

  function collect(sheet, cache = new WeakMap()) {
    const {base, reviews, curves} = sheet ?? {};
    if (!Array.isArray(base?.rows) || !Array.isArray(base.elements) || !isMap(reviews) || !isMap(curves)) throw new Error('请先生成或打开完整的称量单。');
    if (typeof RecipeSheet === 'undefined' || typeof RecipeSheet?.sampleCode !== 'function' || typeof RecipeSheet.actualComposition !== 'function') {
      throw new Error('实称配比换算组件未载入，请刷新页面后重试。');
    }
    const elements = [...base.elements], offsets = new Set(), runs = [];
    if (!elements.length || new Set(elements).size !== elements.length || elements.some(e => typeof e !== 'string' || !/^[A-Z][a-z]?$/.test(e))) {
      throw new Error('称量单的元素缺失、重复或无效。');
    }
    const defaultElement = base.sweep?.vary ?? elements[0], defaultBasis = base.basis;
    checkAxes(elements, defaultElement, defaultBasis, 'all');
    let missingWeigh = 0, missingCurve = 0;
    for (const [i, row] of base.rows.entries()) {
      const sample = RecipeSheet.sampleCode(i), offset = row?.offset;
      if (!Number.isSafeInteger(offset) || offsets.has(offset)) throw new Error(`${sample} 的样品偏移缺失、无效或重复。`);
      offsets.add(offset);
      const history = curves.has(offset) ? curves.get(offset) : [];
      if (!Array.isArray(history)) throw new Error(`${sample} 的曲线列表无效。`);
      if (!reviews.has(offset)) { if (history.length) ++missingWeigh; continue; }
      const review = reviews.get(offset);
      if (!object(review)) throw new Error(`${sample} 的实称记录无效。`);
      if (!history.length) { ++missingCurve; continue; }
      let current;
      try { current = specimen(base, row, review); } catch (e) { throw new Error(`${sample}：${e.message}`); }
      for (const [index, record] of history.entries()) {
        const run = index + 1;
        try { runs.push({sample, offset, run, ...current, ...measurement(record, cache)}); }
        catch (e) { throw new Error(`${sample} 第 ${run} 次测量：${e.message}`); }
      }
    }
    for (const [name, map] of [['实称', reviews], ['曲线', curves]]) {
      for (const offset of map.keys()) if (!offsets.has(offset)) throw new Error(`${name}记录的样品偏移 ${String(offset)} 不在当前称量单内。`);
    }
    return {elements, defaultElement, defaultBasis, missingWeigh, missingCurve, runs};
  }

  function project(data, element, basis, direction = 'all') {
    const {elements, runs, missingWeigh, missingCurve} = data;
    checkAxes(elements, element, basis, direction);
    const rows = runs.filter(r => direction === 'all' || r.direction === direction)
      .map(r => ({...r, x: r.actual[element][basis], target: r.nominal[element][basis]}));
    return {element, basis, direction, elements, missingWeigh, missingCurve, rows, points: rows.filter(r => Number.isFinite(r.tc50))};
  }

  function toCsv({element, basis, direction, elements, rows}) {
    if (typeof csvCell !== 'function') throw new Error('CSV 导出组件未载入，请刷新页面后重试。');
    checkAxes(elements, element, basis, direction);
    const heading = ['计划内样号', '样品偏移（步）', '样品内测量序号', '当前样品实验编号', '横轴元素', '横轴基准', '横轴实称百分比', '横轴计划百分比（仅参考）',
      '原始扫温方向', '参考下限_K', '参考上限_K', 'Rn_ohm', '数据来源', 'Tc50_K', 'Tc50未确定原因',
      ...elements.map(e => `${e}_实际_wt_pct`), ...elements.map(e => `${e}_实际_at_pct`)];
    const values = rows.map(r => [r.sample, r.offset, r.run, r.experimentId, element, `${basis}.%`, r.x, r.target,
      r.direction === 'warming' ? '升温' : '降温', r.min, r.max, r.normal, r.source, r.tc50, r.note,
      ...elements.map(e => r.actual[e].wt), ...elements.map(e => r.actual[e].at)]);
    // A true zero or negative offset is numeric; a filename or specimen ID beginning with '-' is text.
    const cell = v => v === null ? '' : typeof v === 'number' ? String(v) : csvCell(v);
    return '\uFEFF' + [heading, ...values].map(row => row.map(cell).join(',')).join('\r\n') + '\r\n';
  }

  return Object.freeze({eligible, collect, project, toCsv});
})();
