const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const vm = require('node:vm');
const script = readFileSync(join(__dirname, '../app/static/composition-trend-plot.js'), 'utf8');

class Element {
  constructor(tag) { this.tag = tag; this.attrs = {}; this.children = []; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  set textContent(s) { this.replaceChildren(String(s)); }
  get textContent() { return this.children.map(n => typeof n === 'string' ? n : n.textContent).join(''); }
  set innerHTML(_) { assert.fail('projected labels must be literal text'); }
}
function bench(width = 480) {
  const mount = new Element('div'); mount.clientWidth = width;
  const {draw} = vm.runInNewContext(script + '\nCompositionTrendPlot', {document: {createElementNS(ns, tag) {
    assert.equal(ns, 'http://www.w3.org/2000/svg'); return new Element(tag);
  }}});
  return {mount, draw(data) { draw(mount, data); return mount.children[0]; }};
}
const point = (x, tc50, extra = {}) => ({x, tc50, sample: 'S02', run: 1, direction: 'warming', source: '输入文本', experimentId: 'A07', ...extra});
const projection = (points, element = 'In', basis = 'wt') => Object.freeze({element, basis, points: Object.freeze(points.map(p => Object.freeze(p)))});
const nodes = n => [n, ...n.children.filter(c => typeof c !== 'string').flatMap(nodes)];
const byTag = (root, tag) => nodes(root).filter(n => n.tag === tag);
const sites = svg => byTag(svg, 'g').filter(g => g.children.some(n => n.tag === 'title'));
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} != ${b}`);
const center = g => g.attrs.transform.match(/^translate\((\S+) (\S+)\)$/).slice(1).map(Number);
const numericTicks = (svg, axis) => byTag(svg, 'text').filter(n => n.attrs.class === 'rt-axis-label' &&
  n.attrs['text-anchor'] === (axis === 'x' ? 'start' : 'end') && /^\d/.test(n.textContent));
function bounds(svg) {
  const axes = byTag(svg, 'line').filter(n => n.attrs.class === 'rt-axis').map(n => n.attrs);
  const base = axes.find(a => a.y1 === a.y2 && a.x1 !== a.x2), side = axes.find(a => a.y2 === base.y2 && a.y1 !== a.y2);
  return {left: +base.x1, right: +base.x2, top: +side.y1, bottom: +base.y1};
}
function checkGraphic(svg) {
  for (const n of nodes(svg)) for (const value of Object.values(n.attrs)) assert.doesNotMatch(value, /NaN|Infinity/);
  assert.equal(byTag(svg, 'polyline').length + byTag(svg, 'path').length, 0); // Scatter only: no trend lines, bands or fitted curves.
  for (const {attrs: a} of byTag(svg, 'line')) {
    assert.ok(a.class === 'rt-axis' || a.class === 'rt-gridline'); assert.ok(a.x1 === a.x2 || a.y1 === a.y2);
  }
  const {left, top, bottom, right} = bounds(svg);
  for (const g of sites(svg)) {
    const [cx, cy] = center(g); assert.ok(cx >= left && cx <= right && cy >= top && cy <= bottom);
  }
}

test('every sample and repeat is positioned by its own unrounded, nonuniform weighing and Tc50, not sample order or other Tc fields', () => {
  const data = projection([point(11, 9.3), point(71, .2, {sample: 'S04', direction: 'cooling'}), point(11, 2.4, {run: 2}),
    point(.4, 0, {sample: 'S01', measured_tc_k: 9876}), point(100, 7.7, {sample: 'S03', predicted_tc_k: 4321})]);
  const before = JSON.stringify(data), svg = bench(531).draw(data), {left, right, top, bottom} = bounds(svg); checkGraphic(svg);
  assert.equal(sites(svg).length, data.points.length); assert.ok(right > left && bottom > top);
  for (const p of data.points) {
    const g = sites(svg).find(g => g.textContent.startsWith(`${p.sample} · 第 ${p.run} 次`)), [cx, cy] = center(g);
    near(cx, left + (p.x - .4) / (100 - .4) * (right - left)); near(cy, bottom - p.tc50 / 9.3 * (bottom - top));
    assert.ok(g.textContent.includes(`实称投料 In：${p.x} wt.%`) && g.textContent.includes(`Tc50：${p.tc50} K`));
    if (p.direction === 'warming') { assert.equal(byTag(g, 'polygon').length, 0); assert.match(byTag(g, 'circle')[0].attrs.stroke, /var\(--primary, /); }
    else { assert.equal(byTag(g, 'circle').length, 0); assert.match(byTag(g, 'polygon')[0].attrs.fill, /var\(--curve-b, /); }
  }
  const texts = byTag(svg, 'text').map(n => n.textContent);
  assert.ok(texts.includes('实称投料 In（wt.%）') && texts.includes('实测 Tc50（K）') && texts.some(t => /○\s*升温.*◆\s*降温/.test(t)));
  assert.doesNotMatch(svg.textContent, /9876|4321/); assert.equal(JSON.stringify(data), before);
});

test('only exact pairs share a count and title; both directions remain visible at a mixed site, distinct pairs may occupy the same pixel', () => {
  const repeated = [point(0, 0), point(0, 0, {run: 2, direction: 'cooling', source: '降温.csv'}),
    point(0, 0, {sample: 'S03', source: '复核.tsv', experimentId: 'B12'})];
  const tiny = Number.MIN_VALUE, data = projection([...repeated, point(tiny, 0, {sample: 'S05'}), point(0, tiny, {sample: 'S06'}), point(100, Number.MAX_VALUE, {sample: 'S07'})]);
  const svg = bench(256).draw(data), groups = sites(svg), mixed = groups.find(g => g.textContent.includes('×3')); checkGraphic(svg);
  assert.equal(groups.length, 4); assert.deepEqual(byTag(svg, 'text').filter(n => n.textContent.startsWith('×')).map(n => n.textContent), ['×3']);
  const [cx, cy] = center(mixed), circle = byTag(mixed, 'circle')[0], diamond = byTag(mixed, 'polygon')[0];
  assert.equal(+circle.attrs.cx, 0); assert.equal(+circle.attrs.cy, 0);
  assert.equal(diamond.attrs.points, '0,-4 4,0 0,4 -4,0'); assert.ok(+circle.attrs.r - +circle.attrs['stroke-width'] / 2 > 4);
  const lines = byTag(mixed, 'title')[0].textContent.split('\n'); assert.equal(lines.length, 3);
  for (const [i, p] of repeated.entries()) for (const s of [p.sample, `第 ${p.run} 次`, p.direction === 'warming' ? '升温' : '降温',
    p.source, p.experimentId, '0 wt.%', 'Tc50：0 K']) assert.ok(lines[i].includes(s));
  for (const p of data.points.slice(3, 5)) {
    const g = groups.find(g => g.textContent.startsWith(p.sample)); assert.deepEqual(center(g), [cx, cy]); // No jitter, even when SVG pixels coincide.
    assert.ok(g.textContent.includes(`${p.x} wt.%`) && g.textContent.includes(`Tc50：${p.tc50} K`));
    assert.notEqual(g, mixed); assert.doesNotMatch(g.textContent, /×/);
  }
});

test('constant axes use a single centered true tick, including full coincidence, measured zero and finite extrema', () => {
  const tiny = Number.MIN_VALUE, huge = Number.MAX_VALUE, w = bench(256);
  for (const coords of [[[0, 0], [0, 0]], [[tiny, huge]], [[98.123456789, tiny], [98.123456789, huge]], [[tiny, huge], [100, huge]]]) {
    const svg = w.draw(projection(coords.map(([x, t], i) => point(x, t, {run: i + 1})))); checkGraphic(svg);
    const {left, right, top, bottom} = bounds(svg);
    for (const [i, axis] of ['x', 'y'].entries()) {
      const ticks = numericTicks(svg, axis).map(n => Number(n.textContent));
      if (coords.every(p => p[i] === coords[0][i])) {
        assert.deepEqual(ticks, [coords[0][i]]);
        for (const g of sites(svg)) near(center(g)[i], i === 0 ? (left + right) / 2 : (top + bottom) / 2);
      } else assert.ok(ticks.length >= 2);
    }
    if (coords.every(([x, t]) => !x && !t)) { assert.equal(sites(svg).length, 1); assert.match(sites(svg)[0].textContent, /×2/); }
  }
});

test('phone-width ticks remain finite, distinct, unclipped and accurately spaced across adjacent normal, subnormal and maximal values', () => {
  const w = bench(246), eps = Number.EPSILON, tiny = Number.MIN_VALUE, huge = Number.MAX_VALUE, ulp = 2 ** 971;
  for (const [xs, ys] of [[[1 + eps, 1 + 2 * eps, 1 + 3 * eps], [huge - 2 * ulp, huge - ulp, huge]],
    [[0, tiny, 2 * tiny], [tiny, 2 * tiny, 3 * tiny]]]) {
    const svg = w.draw(projection(xs.map((v, i) => point(v, ys[i], {run: i + 1})))); checkGraphic(svg);
    for (const [axis, values] of [['x', xs], ['y', ys]]) {
      const ticks = numericTicks(svg, axis), numbers = ticks.map(n => Number(n.textContent));
      assert.ok(numbers.every(Number.isFinite)); assert.equal(new Set(numbers).size, ticks.length);
      assert.equal(numbers[0], values[0]); assert.equal(numbers.at(-1), values.at(-1));
      for (const [i, n] of ticks.entries()) {
        const width = +(n.attrs.textLength ?? n.textContent.length * 7.6), left = +n.attrs.x - (axis === 'y' ? width : 0);
        assert.ok(left >= 0 && left + width <= w.mount.clientWidth);
        if (axis === 'x' && i && ticks[i - 1].attrs.y === n.attrs.y) assert.ok(left > +ticks[i - 1].attrs.x + ticks[i - 1].textContent.length * 7.6);
      }
    }
    const [a, b, c] = sites(svg).map(center);
    assert.ok(a[0] < c[0] && a[1] > c[1]);
    for (const i of [0, 1]) near(b[i], (a[i] + c[i]) / 2);
  }
});

test('accessible chart, literal filenames and IDs; a redraw uses the new width/basis; zero measurements clear the previous chart', () => {
  const w = bench(273), p = point(16, 3.12, {sample: '<样品>', source: '<image href="bad">.csv', experimentId: '</title><script>编号</script>'});
  const a = w.draw(projection([p])), title = byTag(a, 'title')[0], desc = byTag(a, 'desc')[0];
  assert.equal(a.attrs.role, 'img'); assert.equal(a.attrs['aria-labelledby'], title.attrs.id); assert.equal(a.attrs['aria-describedby'], desc.attrs.id);
  assert.match(a.attrs.viewBox, /^0 0 273 /); assert.match(desc.textContent, /1 次测量.*空心圆为升温/); assert.doesNotMatch(desc.textContent, /降温/);
  const tooltip = byTag(sites(a)[0], 'title')[0]; for (const s of [p.sample, p.source, p.experimentId]) assert.ok(tooltip.textContent.includes(s));
  assert.equal(byTag(a, 'image').length + byTag(a, 'script').length, 0); assert.ok(nodes(a).every(n => !Object.hasOwn(n.attrs, 'tabindex')));
  w.mount.clientWidth = 702; const b = w.draw(projection([point(23, 0)], 'Sn', 'at'));
  assert.deepEqual(w.mount.children, [b]); assert.notEqual(b.attrs['aria-labelledby'], a.attrs['aria-labelledby']);
  assert.match(b.attrs.viewBox, /^0 0 702 /); assert.match(b.textContent, /实称投料 Sn（at\.%）/); assert.ok(!b.textContent.includes(p.source));
  w.draw(projection([])); assert.deepEqual(w.mount.children, []);
});

test('malformed projected values are not coerced into points or inferred from other Tc fields', () => {
  const w = bench(), good = w.draw(projection([point(80, 4.1)]));
  for (const p of [point(null, 4), point('8', 4), point(101, 1), point(0, null, {measured_tc_k: 5}), point(0, undefined, {predicted_tc_k: 3}),
    point(0, NaN), point(Infinity, 0), point(0, -1), point(2, 0, {direction: ''})]) {
    assert.throws(() => w.draw(projection([p])), /实称百分比|扫温方向/);
  }
  assert.throws(() => w.draw(projection([point(8, 4.1)], 'In', 'unknown')), /基准/); assert.deepEqual(w.mount.children, [good]);
});
