/* Two local batch measurements. Nothing here depends on a chart, a model or saved comparison state. */
const CurveComparison = (() => {
  function read(record) {
    if (typeof TransitionMath === 'undefined' || typeof TransitionMath?.parseSweep !== 'function' ||
        typeof TransitionMath.isDemo !== 'function' || typeof TransitionMath.analyze !== 'function') {
      throw new Error('曲线分析组件未载入，请刷新页面后重试。');
    }
    const {text, source, min, max} = record ?? {};
    if (typeof source !== 'string' || !source.trim()) throw new Error('曲线记录缺少数据来源。');
    const {points, direction} = TransitionMath.parseSweep(text);
    if (TransitionMath.isDemo(points, source)) throw new Error('合成演示不能作为样品实测曲线对照。');
    // Ignore the archived midpoint: each run has its own raw readings and reference window.
    return {source, min, max, direction, points, metrics: TransitionMath.analyze(points, min, max)};
  }

  function compare(a, b) {
    const min = Math.max(a.points[0].t, b.points[0].t), max = Math.min(a.points.at(-1).t, b.points.at(-1).t);
    const ta = a.metrics.tc50, tb = b.metrics.tc50;
    return {deltaTc50: Number.isFinite(ta) && Number.isFinite(tb) ? tb - ta : null, overlap: min <= max ? {min, max} : null};
  }

  function toCsv(a, b) {
    if (typeof csvCell !== 'function') throw new Error('CSV 导出组件未载入，请刷新页面后重试。');
    const heading = ['曲线', '计划内样号', '样品内测量序号', '当前样品实验编号', '数据来源', '原始扫温方向', '点数', '实测温区下限_K', '实测温区上限_K',
      '参考下限_K', '参考上限_K', '参考点数', 'Rn_ohm', 'Tc10_K', 'Tc50_K', 'Tc90_K', 'DeltaT90_10_K', 'Tc50差值_B−A_K', '判读提示'];
    const row = (label, {sample, run, experimentId, source, direction, points, min, max, metrics}, delta) =>
      [label, sample, run, experimentId, source, direction === 'warming' ? '升温' : '降温', points.length, points[0].t, points.at(-1).t,
        min, max, metrics.refCount, metrics.normal, metrics.tc10, metrics.tc50, metrics.tc90, metrics.width, delta, metrics.notes.join('；')];
    // String(number) round-trips finite readings, including subnormals and MAX_VALUE. A true negative
    // difference is numeric; a filename starting with '-' (or another formula prefix) is always text.
    const cell = value => value == null ? '' : typeof value === 'number' ? (Number.isFinite(value) ? String(value) : '') : csvCell(value);
    const rows = [heading, row('A', a, null), row('B', b, compare(a, b).deltaTc50)];
    return '\uFEFF' + rows.map(r => r.map(cell).join(',')).join('\r\n') + '\r\n';
  }

  return Object.freeze({read, compare, toCsv});
})();
