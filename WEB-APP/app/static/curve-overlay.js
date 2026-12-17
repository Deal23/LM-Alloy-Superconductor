/* Two already-analyzed sweeps, in measured temperature coordinates. No fitting or resampling. */
const CurveOverlay = (() => {
  'use strict';
  const finite = Number.isFinite;
  const colors = {A: 'var(--primary)', B: 'var(--curve-b, #a4561c)'};
  let chartId = 0;

  function series(record, key, normalized) {
    const {points, metrics} = record, normal = metrics?.normal;
    if (normalized && (!finite(normal) || normal <= 0)) throw new Error(`${key} 的 Rn 无效，请切换到原始电阻（Ω）。`);
    if (!Array.isArray(points) || !points.length) throw new Error(`${key} 没有实测点。`);
    const values = [];
    let low = Infinity, high = -Infinity;
    for (const [i, p] of points.entries()) {
      if (!finite(p?.t) || !finite(p?.r)) throw new Error(`${key} 的温度和电阻必须是有限数值。`);
      if (i && p.t <= points[i - 1].t) throw new Error(`${key} 的实测点须按温度递增排列。`);
      const value = normalized ? p.r / normal : p.r;
      if (!finite(value) || (p.r !== 0 && value === 0)) throw new Error(`${key} 的 R/Rn 超出数值范围，请切换到原始电阻（Ω）。`);
      values.push(value);
      low = Math.min(low, value); high = Math.max(high, value);
    }
    return {record, key, values, low, high, start: points[0].t, end: points.at(-1).t};
  }

  function fraction(value, lo, hi) {
    if (hi === lo) return .5;
    const span = hi - lo;
    return finite(span) ? (value - lo) / span : (value / 2 - lo / 2) / (hi / 2 - lo / 2);
  }
  function format(value, digits) {
    const rounded = value.toPrecision(digits);
    if (!finite(Number(rounded))) return String(value); // Don't round a finite endpoint beyond MAX_VALUE.
    const [m, exp] = rounded.split('e');
    const mantissa = m.includes('.') ? m.replace(/0+$/, '').replace(/\.$/, '') : m;
    return exp === undefined ? mantissa : `${mantissa}e${Number(exp)}`;
  }
  function ticks(lo, hi, count) {
    const span = hi - lo, values = [...new Set(Array.from({length: count}, (_, i) => {
      if (!i) return lo;
      if (i === count - 1) return hi;
      const f = i / (count - 1);
      return finite(span) ? lo + span * f : lo * (1 - f) + hi * f;
    }))];
    let labels;
    // On a narrow interval, rounded endpoints can be distinct yet several ticks off.
    const tolerance = span / ((count - 1) * 10);
    for (let digits = 4; digits <= 17; ++digits) {
      labels = values.map(v => format(v, digits));
      if (new Set(labels).size === values.length && values.every((v, i) => Math.abs(Number(labels[i]) - v) <= tolerance)) break;
    }
    return values.map((value, i) => ({value, label: labels[i]}));
  }

  const labelWidth = label => label.length * 7.6; // 12 px tabular tick labels, like the single-sweep plot.
  function horizontalTicks(lo, hi, x, width) {
    const available = Math.max(1, width - 8);
    for (const count of width < 400 ? [3, 2] : [5, 3, 2]) {
      const stops = ticks(lo, hi, count).map(({value, label}) => {
        const cx = x(value), size = Math.min(available, labelWidth(label));
        const left = Math.max(4, Math.min(width - 4 - size, cx - size / 2));
        return {cx, left, size, label};
      });
      const overlap = stops.some((s, i) => i > 0 && s.left < stops[i - 1].left + stops[i - 1].size + 8);
      if (!overlap || count === 2) return {stops, stagger: overlap};
    }
  }
  function node(tag, attrs, text) {
    const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text !== undefined) n.textContent = text;
    return n;
  }

  function draw(mount, a, b, mode) {
    if (mode !== 'normalized' && mode !== 'raw') throw new Error('请选择归一化或原始电阻模式。');
    const normalized = mode === 'normalized', curves = [series(a, 'A', normalized), series(b, 'B', normalized)];
    const t0 = Math.min(curves[0].start, curves[1].start), t1 = Math.max(curves[0].end, curves[1].end);
    const r0 = Math.min(curves[0].low, curves[1].low), r1 = Math.max(curves[0].high, curves[1].high);
    const width = mount.clientWidth || 480, ys = ticks(r0, r1, 5);
    const left = Math.min(width * .6, Math.max(30, ...ys.map(t => labelWidth(t.label) + 10)));
    const right = width - Math.min(10, width * .05), top = 56, bottom = top + (width < 400 ? 152 : 198);
    const x = t => left + fraction(t, t0, t1) * (right - left);
    const y = r => bottom - fraction(r, r0, r1) * (bottom - top);
    const {stops, stagger} = horizontalTicks(t0, t1, x, width), height = bottom + (stagger ? 63 : 46);
    const id = `curve-overlay-${++chartId}`, yTitle = normalized ? 'R/Rn（无量纲）' : '电阻 R（Ω）';
    const svg = node('svg', {width: '100%', viewBox: `0 0 ${width} ${height}`, style: 'display:block;height:auto',
      role: 'img', 'aria-labelledby': `${id}-title`, 'aria-describedby': `${id}-desc`});
    const add = (tag, attrs, text) => { const n = node(tag, attrs, text); svg.append(n); return n; };
    function label(cx, cy, text, anchor, cls, available) {
      const attrs = {x: cx, y: cy, 'text-anchor': anchor, class: cls};
      if (available > 0 && labelWidth(text) > available) Object.assign(attrs, {textLength: available, lengthAdjust: 'spacingAndGlyphs'});
      return add('text', attrs, text);
    }
    const ink = key => ({fill: 'none', stroke: colors[key], 'stroke-width': 2.5, 'stroke-linejoin': 'round',
      ...(key === 'B' ? {'stroke-dasharray': '7 4'} : {})});
    const marks = curves.map(({record, start, end}) => {
      const {normal, tc50} = record.metrics ?? {};
      if (!finite(tc50) || tc50 < start || tc50 > end || !finite(normal) || normal <= 0) return null;
      // Half of a subnormal Rn may not exist in ohms. Bisect in plot coordinates instead.
      const f = normalized ? fraction(.5, r0, r1) : (fraction(0, r0, r1) + fraction(normal, r0, r1)) / 2;
      // TransitionMath accepts a measured endpoint within roundoff of 50% Rn.
      const slack = 4 * Number.EPSILON;
      if (!(f >= -slack && f <= 1 + slack)) return null;
      return {cx: x(tc50), cy: bottom - Math.max(0, Math.min(1, f)) * (bottom - top), tc50};
    });
    add('title', {id: `${id}-title`}, `本批 R–T 对照：A ${a.sample}（第 ${a.run} 条）与 B ${b.sample}（第 ${b.run} 条）`);
    const details = curves.map(({record: r, key, start, end}, i) => {
      const direction = r.direction === 'cooling' ? '降温' : '升温';
      return `${key} ${i ? '虚线' : '实线'}：${r.sample} 第 ${r.run} 条${r.experimentId ? `，编号 ${r.experimentId}` : ''}，${r.source}。` +
        `${direction}，${r.points.length} 个实测点，${start} 至 ${end} K；Tc50 ${marks[i] ? `${marks[i].tc50} K` : '未确定'}。`;
    });
    add('desc', {id: `${id}-desc`}, `共用温度轴 ${t0} 至 ${t1} K，各线只连接自己的实测点，不外推。` +
      `纵轴为${normalized ? '各自按 Rn 归一化的' : '原始'}${yTitle}。${details.join(' ')}`);

    label(5, 17, yTitle, 'start', 'rt-axis-title');
    label(width - 5, 17, '标记：Tc50', 'end', 'rt-axis-label');
    for (const [i, {record, key}] of curves.entries()) {
      const lx = 6 + i * width / 2, name = `${key} ${record.sample} / ${record.run}`;
      add('line', {x1: lx, x2: lx + 23, y1: 36, y2: 36, ...ink(key)});
      label(lx + 28, 40, name.length * 10 + 38 <= width / 2 ? name : key, 'start', 'rt-axis-label');
    }
    for (const tick of ys) {
      const cy = y(tick.value);
      add('line', {x1: left, y1: cy, x2: right, y2: cy, class: 'rt-gridline'});
      label(left - 6, cy + 4, tick.label, 'end', 'rt-axis-label', left - 10);
    }
    for (const [i, tick] of stops.entries()) {
      add('line', {x1: tick.cx, y1: bottom, x2: tick.cx, y2: bottom + 4, class: 'rt-axis'});
      label(tick.left, bottom + 18 + (stagger && i ? 17 : 0), tick.label, 'start', 'rt-axis-label', tick.size);
    }
    add('path', {d: `M${left} ${top}V${bottom}H${right}`, class: 'rt-axis'});
    label((left + right) / 2, height - 5, '温度 T（K）', 'middle', 'rt-axis-title');
    for (const {record, key, values} of curves) {
      const points = record.points.map(({t}, i) => `${x(t).toFixed(2)},${y(values[i]).toFixed(2)}`).join(' ');
      add('polyline', {points, ...ink(key)});
    }
    for (const [i, mark] of marks.entries()) {
      if (!mark) continue;
      const {cx, cy, tc50} = mark, key = curves[i].key;
      // Concentric sizes keep both markers visible when the midpoints coincide.
      const marker = i === 0 ? add('circle', {cx, cy, r: 6, fill: 'none', stroke: colors.A, 'stroke-width': 2}) :
        add('path', {d: `M${cx} ${cy - 4.5}l4.5 4.5-4.5 4.5-4.5-4.5Z`, fill: colors.B, stroke: 'var(--surface)'});
      marker.append(node('title', {}, `${key} · Tc50：${tc50} K`));
    }
    mount.replaceChildren(svg); // Do not disturb the previous chart on a failed redraw.
  }
  return Object.freeze({draw});
})();
