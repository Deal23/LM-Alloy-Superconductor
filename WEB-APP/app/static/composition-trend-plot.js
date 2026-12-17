/* One set of linear axes for already-projected weighings and measured Tc50 values. */
const CompositionTrendPlot = (() => {
  'use strict';
  const warming = 'var(--primary, #287d6e)', cooling = 'var(--curve-b, var(--warning, #ad691d))';
  const tickWidth = text => text.length * 7.6; // 12 px tabular axis labels
  let chartId = 0;

  function ticks(lo, hi, count) {
    const span = hi - lo; // Both axes are nonnegative, so a finite extent cannot overflow.
    const values = [...new Set(Array.from({length: count}, (_, i) => i === count - 1 ? hi : lo + span * (i / (count - 1))))];
    const tolerance = span / ((count - 1) * 10);
    let labels = values;
    for (let digits = 4; digits < 17; ++digits) {
      const rounded = values.map(v => Number(v.toPrecision(digits)));
      if (new Set(rounded).size === values.length && rounded.every((r, i) => Math.abs(r - values[i]) <= tolerance)) {
        labels = rounded; break;
      }
    }
    // Fall back to round-tripping the original values on an adjacent-double interval.
    return values.map((value, i) => ({value, label: String(labels[i])}));
  }

  function horizontalTicks(lo, hi, x, width) {
    for (const count of width < 400 ? [3, 2] : [5, 3, 2]) {
      const stops = ticks(lo, hi, count).map(({value, label}) => {
        const cx = x(value), size = Math.min(tickWidth(label), Math.max(1, width - 8));
        const left = Math.max(4, Math.min(cx - size / 2, width - 4 - size));
        return {cx, left, size, label};
      });
      const overlap = stops.some((s, i) => i && s.left < stops[i - 1].left + stops[i - 1].size + 8);
      if (!overlap || count === 2) return {stops, stagger: overlap};
    }
  }

  function node(tag, attrs, text) {
    const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attrs)) n.setAttribute(key, value);
    if (text !== undefined) n.textContent = text;
    return n;
  }

  function draw(mount, {element, basis, points}) {
    if (!Array.isArray(points)) throw new Error('缺少本批配比与 Tc50 的测量记录。');
    if (!points.length) { mount.replaceChildren(); return; }
    if (typeof element !== 'string' || !element || (basis !== 'wt' && basis !== 'at')) throw new Error('请选择实称投料的元素和百分比基准。');
    const byX = new Map(), directions = new Set();
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const p of points) {
      if (!Number.isFinite(p?.x) || p.x < 0 || p.x > 100 || !Number.isFinite(p.tc50) || p.tc50 < 0) {
        throw new Error('实称百分比须在 0 至 100 之间，实测 Tc50 须为非负有限数值。');
      }
      if (p.direction !== 'warming' && p.direction !== 'cooling') throw new Error('缺少测量的扫温方向。');
      directions.add(p.direction);
      x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x);
      y0 = Math.min(y0, p.tc50); y1 = Math.max(y1, p.tc50);
      // Key on the two measured numbers, never on rounded labels or display coordinates.
      if (!byX.has(p.x)) byX.set(p.x, new Map());
      const byY = byX.get(p.x);
      if (!byY.has(p.tc50)) byY.set(p.tc50, []);
      byY.get(p.tc50).push(p);
    }

    const width = mount.clientWidth || 480, ys = ticks(y0, y1, 5);
    const left = Math.min(width * .6, Math.max(34, ...ys.map(t => tickWidth(t.label) + 14)));
    const right = width - Math.min(10, width * .05), legendY = width < 220 ? 36 : 17;
    const top = legendY + 32, bottom = top + (width < 400 ? 152 : 198);
    const fraction = (v, lo, hi) => lo === hi ? .5 : (v - lo) / (hi - lo);
    const x = v => left + fraction(v, x0, x1) * (right - left);
    const y = v => bottom - fraction(v, y0, y1) * (bottom - top);
    const {stops, stagger} = horizontalTicks(x0, x1, x, width), height = bottom + (stagger ? 63 : 46);
    const unit = `${basis}.%`, xTitle = `实称投料 ${element}（${unit}）`, id = `composition-trend-${++chartId}`;
    const svg = node('svg', {width: '100%', viewBox: `0 0 ${width} ${height}`, style: 'display:block;height:auto',
      role: 'img', 'aria-labelledby': `${id}-title`, 'aria-describedby': `${id}-desc`});
    const add = (tag, attrs, text) => { const n = node(tag, attrs, text); svg.append(n); return n; };
    const line = (x1, y1, x2, y2, cls) => add('line', {x1, y1, x2, y2, class: cls});
    function tickLabel(x, y, text, anchor, space) {
      const attrs = {x, y, 'text-anchor': anchor, class: 'rt-axis-label'};
      if (space > 0 && tickWidth(text) > space) Object.assign(attrs, {textLength: space, lengthAdjust: 'spacingAndGlyphs'});
      add('text', attrs, text);
    }

    const keys = [];
    if (directions.has('warming')) keys.push(['○', warming, '升温', '空心圆']);
    if (directions.has('cooling')) keys.push(['◆', cooling, '降温', '实心菱形']);
    add('title', {id: `${id}-title`}, `本批实称投料与实测 Tc50：${element}（${unit}）`);
    add('desc', {id: `${id}-desc`}, `${points.length} 次测量；${element} 实称投料 ${x0} 至 ${x1} ${unit}，实测 Tc50 ${y0} 至 ${y1} K。` +
      keys.map(([, , label, shape]) => `${shape}为${label}`).join('，') + '。× 标明同一坐标的测量次数，逐次明细见表格。散点不连线、不拟合。');
    add('text', {x: 4, y: 17, class: 'rt-axis-title'}, '实测 Tc50（K）');
    const legend = add('text', {x: width - 5, y: legendY, 'text-anchor': 'end', class: 'rt-axis-label'});
    keys.forEach(([symbol, color, label], i) => legend.append(node('tspan', {fill: color}, `${i ? '　' : ''}${symbol}`), node('tspan', {}, ` ${label}`)));
    for (const {value, label} of ys) {
      const cy = y(value);
      line(left, cy, right, cy, 'rt-gridline');
      tickLabel(left - 10, cy + 4, label, 'end', left - 14);
    }
    line(left, top, left, bottom, 'rt-axis'); line(left, bottom, right, bottom, 'rt-axis');
    for (const [i, tick] of stops.entries()) {
      line(tick.cx, bottom, tick.cx, bottom + 4, 'rt-axis');
      tickLabel(tick.left, bottom + 18 + (stagger && i ? 17 : 0), tick.label, 'start', tick.size);
    }
    add('text', {x: width / 2, y: height - 5, 'text-anchor': 'middle', class: 'rt-axis-title'}, xTitle);

    for (const byY of byX.values()) for (const runs of byY.values()) {
      const first = runs[0], cx = x(first.x), cy = y(first.tc50);
      const group = add('g', {transform: `translate(${cx} ${cy})`});
      const details = runs.map(p => `${p.sample} · 第 ${p.run} 次 · ${p.direction === 'warming' ? '升温' : '降温'} · ` +
        `来源：${p.source} · 实验编号：${p.experimentId || '未填写'} · 实称投料 ${element}：${p.x} ${unit} · Tc50：${p.tc50} K`);
      group.append(node('title', {}, details.join('\n')));
      // Concentric glyphs show both directions at a mixed site without moving either measurement.
      if (runs.some(p => p.direction === 'warming')) group.append(node('circle', {cx: 0, cy: 0, r: 6, fill: 'transparent', stroke: warming, 'stroke-width': 2}));
      if (runs.some(p => p.direction === 'cooling')) group.append(node('polygon', {points: '0,-4 4,0 0,4 -4,0', fill: cooling}));
      if (runs.length > 1) {
        const text = `×${runs.length}`, pad = 4 + tickWidth(text) / 2;
        const labelX = Math.max(pad, Math.min(cx, width - pad));
        group.append(node('text', {x: labelX - cx, y: -10, 'text-anchor': 'middle', class: 'rt-axis-label',
          'paint-order': 'stroke', stroke: 'var(--surface, white)', 'stroke-width': 3, 'stroke-linejoin': 'round'}, text));
      }
    }
    mount.replaceChildren(svg);
  }
  return Object.freeze({draw});
})();
