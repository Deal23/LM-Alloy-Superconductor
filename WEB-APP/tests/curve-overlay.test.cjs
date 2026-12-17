const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const vm = require('node:vm');
const script = readFileSync(join(__dirname, '../app/static/curve-overlay.js'), 'utf8');

class Element {
  constructor(tag) { this.tag = tag; this.attrs = {}; this.children = []; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  set textContent(text) { this.replaceChildren(String(text)); }
  get textContent() { return this.children.map(c => typeof c === 'string' ? c : c.textContent).join(''); }
  set innerHTML(_) { assert.fail('measurement labels must be text'); }
}
function bench(width = 480) {
  const mount = new Element('div'); mount.clientWidth = width;
  const view = vm.runInNewContext(script + '\nCurveOverlay', {document: {createElementNS(ns, tag) {
    assert.equal(ns, 'http://www.w3.org/2000/svg'); return new Element(tag);
  }}});
  return {mount, draw(a, b, mode = 'normalized') { view.draw(mount, a, b, mode); return mount.children[0]; }};
}
function curve(coords, normal, tc50, metadata = {}) {
  return Object.freeze({sample: 'S02', run: 1, direction: 'warming', source: '输入文本', experimentId: 'run-01',
    min: coords.at(-2)[0], max: coords.at(-1)[0], ...metadata,
    metrics: Object.freeze({normal, tc50}), points: Object.freeze(coords.map(([t, r]) => Object.freeze({t, r}))),
  });
}
const a = curve([[0, 5], [2, 10], [3, 10]], 10, 0);
const b = curve([[4, -4], [5, 8], [6, 16], [7, 16]], 16, 5, {sample: 'S04', run: 2, direction: 'cooling'});
const nodes = n => [n, ...n.children.filter(c => typeof c !== 'string').flatMap(nodes)];
const byTag = (svg, tag) => nodes(svg).filter(n => n.tag === tag);
const points = line => line.attrs.points.split(/\s+/).map(pair => pair.split(',').map(Number));
const marks = svg => svg.children.filter(n => n.children.some(c => c.tag === 'title'));
const near = (a, b) => assert.ok(Math.abs(a - b) < .021, `${a} != ${b}`); // Polyline coordinates are in hundredths of a pixel.
function inside(svg) {
  const [, , width, height] = svg.attrs.viewBox.split(' ').map(Number);
  for (const n of nodes(svg)) for (const v of Object.values(n.attrs)) assert.doesNotMatch(v, /NaN|Infinity/);
  for (const line of byTag(svg, 'polyline')) for (const [x, y] of points(line)) assert.ok(x >= 0 && x <= width && y >= 0 && y <= height);
}

test('disjoint sweeps retain every measured vertex, on one actual temperature scale and a shared, mode-specific Y scale', () => {
  const w = bench(532);
  for (const mode of ['normalized', 'raw']) {
    const svg = w.draw(a, b, mode), lines = byTag(svg, 'polyline'); inside(svg);
    assert.equal(lines.length, 2); assert.equal(lines[0].attrs.stroke, 'var(--primary)');
    assert.ok(!lines[0].attrs['stroke-dasharray']); assert.equal(lines[1].attrs.stroke, 'var(--curve-b, #a4561c)');
    assert.match(lines[1].attrs['stroke-dasharray'], /[1-9]/);
    const [p, q] = lines.map(points); assert.equal(p.length, a.points.length); assert.equal(q.length, b.points.length);
    const x0 = p[0][0], x1 = q.at(-1)[0], bottom = q[0][1], top = q.at(-1)[1]; assert.ok(x1 > x0 && bottom > top);
    const norm = mode === 'normalized', lo = norm ? -.25 : -4, hi = norm ? 1 : 16;
    for (const [record, plotted] of [[a, p], [b, q]]) for (const [i, {t, r}] of record.points.entries()) {
      near(plotted[i][0], x0 + t / 7 * (x1 - x0));
      near(plotted[i][1], bottom - ((norm ? r / record.metrics.normal : r) - lo) / (hi - lo) * (bottom - top));
    }
    assert.ok(p.at(-1)[0] < q[0][0]); // Never draw into the unmeasured gap, or translate a sweep onto the other one.
    assert.match(svg.textContent, /温度 T（K）/); assert.match(svg.textContent, norm ? /R\/Rn（无量纲）/ : /电阻 R（Ω）/);
    assert.equal(marks(svg).length, 2);
    const [first, second] = marks(svg); near(+first.attrs.cx, p[0][0]); near(+first.attrs.cy, p[0][1]);
    assert.match(first.textContent, /A.*Tc50：0 K/); assert.match(second.textContent, /B.*Tc50：5 K/);
    const [bx, by] = second.attrs.d.match(/M([\d.]+) ([\d.]+)/).slice(1).map(Number);
    near(bx, q[1][0]); near(by + 4.5, q[1][1]);
  }
});

test('undefined midpoints are not coerced to zero; even a finite Tc50 cannot extend its own temperature range', () => {
  const w = bench();
  for (const mode of ['raw', 'normalized']) for (const tc50 of [null, undefined, '0', false, NaN, Infinity, 3]) {
    const svg = w.draw(a, {...b, metrics: {...b.metrics, tc50}}, mode);
    assert.deepEqual(marks(svg).map(n => n.textContent), ['A · Tc50：0 K']);
    assert.match(byTag(svg, 'desc')[0].textContent, /B 虚线.*Tc50 未确定/);
  }
});

test('a resolved endpoint within analyzer roundoff remains marked; representable subnormal ratios are accepted', () => {
  const w = bench(), atHalf = curve([[0, .5 + Number.EPSILON / 2], [1, 1], [2, 1]], 1, 0);
  for (const mode of ['raw', 'normalized']) {
    const svg = w.draw(atHalf, atHalf, mode), m = marks(svg); assert.equal(m.length, 2);
    near(+m[0].attrs.cy, points(byTag(svg, 'polyline')[0])[0][1]);
  }
  const tiny = curve([[0, Number.MIN_VALUE], [1, 1], [2, 1]], 1, .5);
  const labels = byTag(w.draw(tiny, tiny), 'text').filter(n => n.attrs['text-anchor'] === 'end');
  assert.ok(labels.some(n => Number(n.textContent) === Number.MIN_VALUE));
});

test('scalable, named SVG and literal provenance; a redraw uses the new mount width and replaces the old figure', () => {
  const w = bench(273), file = '<image href="bad">.csv', tag = '<样品>', run = '<script>编号</script>';
  const aa = {...a, source: file, sample: tag, experimentId: run};
  const narrow = w.draw(aa, b); assert.equal(narrow.attrs.role, 'img'); assert.equal(narrow.attrs.width, '100%');
  assert.match(narrow.attrs.viewBox, /^0 0 273 /);
  const title = byTag(narrow, 'title')[0], desc = byTag(narrow, 'desc')[0];
  assert.equal(narrow.attrs['aria-labelledby'], title.attrs.id); assert.equal(narrow.attrs['aria-describedby'], desc.attrs.id);
  assert.ok(title.textContent.includes(tag)); assert.ok(desc.textContent.includes(file) && desc.textContent.includes(run));
  assert.match(desc.textContent, /A 实线.*升温.*0 至 3 K.*B 虚线.*降温.*4 至 7 K/);
  assert.equal(byTag(narrow, 'image').length + byTag(narrow, 'script').length, 0);
  w.mount.clientWidth = 740; const wide = w.draw(aa, b);
  assert.match(wide.attrs.viewBox, /^0 0 740 /); assert.notEqual(wide.attrs['aria-labelledby'], narrow.attrs['aria-labelledby']);
  assert.deepEqual(w.mount.children, [wide]);
});

test('bad Rn, overflow, and either sign of underflow reject normalization without touching the raw graph or inputs', () => {
  const w = bench();
  const bad = [0, -1, null, '2', NaN, Infinity].map(normal => curve([[0, 0], [1, 1], [2, 1]], normal, null));
  const tiny = Number.MIN_VALUE, huge = Number.MAX_VALUE;
  for (const r of [tiny, -tiny, huge, -huge]) {
    const normal = Math.abs(r) === tiny ? huge : tiny;
    bad.push(curve([[0, r], [1, normal], [2, normal]], normal, null));
  }
  for (const record of bad) {
    const raw = w.draw(a, record, 'raw'); inside(raw);
    assert.throws(() => w.draw(a, record), /B.*切换到原始电阻/);
    assert.equal(w.mount.children.length, 1); assert.strictEqual(w.mount.children[0], raw);
  }
  const old = w.mount.children[0];
  assert.throws(() => w.draw(a, b, 'unknown'), /模式/);
  assert.throws(() => w.draw(a, curve([[0, 2], [1, NaN], [2, 3]], 1, null), 'raw'), /有限数值/);
  assert.strictEqual(w.mount.children[0], old);
});

test('an overflowing signed extent stays linear and finite; a half-subnormal raw threshold is not zero ohms', () => {
  const w = bench(276), max = Number.MAX_VALUE;
  const huge = curve([[0, -max], [1, max], [2, max]], max, .75);
  const zero = curve([[2, 0], [3, max / 2], [4, max], [5, max]], max, 3);
  for (const mode of ['raw', 'normalized']) {
    const svg = w.draw(huge, zero, mode); inside(svg);
    const [p, q] = byTag(svg, 'polyline').map(points), mid = (p[0][1] + p[1][1]) / 2;
    near(q[0][1], mid); near(q[1][1], (mid + p[1][1]) / 2); near(+marks(svg)[0].attrs.cy, q[1][1]);
    for (const tick of byTag(svg, 'text').filter(n => /^-?\d/.test(n.textContent))) assert.ok(Number.isFinite(Number(tick.textContent)));
  }
  const tiny = Number.MIN_VALUE, sweep = curve([[0, 0], [1, tiny], [2, tiny]], tiny, .5);
  for (const mode of ['raw', 'normalized']) {
    const svg = w.draw(sweep, sweep, mode); inside(svg);
    const [p0, p1] = points(byTag(svg, 'polyline')[0]); assert.notEqual(p0[1], p1[1]);
    near(+marks(svg)[0].attrs.cy, (p0[1] + p1[1]) / 2);
    assert.equal(marks(svg).length, 2); // Neither coincident midpoint is dropped.
  }
});

test('a phone-width figure distinguishes adjacent temperatures and resistances without clipping endpoint labels', () => {
  const step = Number.EPSILON, data = [1, 2, 3].map(n => [1 + n * step, 1 + n * step]);
  const c = curve(data, 1 + 2 * step, null), width = 256, svg = bench(width).draw(c, c, 'raw'); inside(svg);
  const labels = byTag(svg, 'text').filter(n => n.attrs.class === 'rt-axis-label' && /^\d/.test(n.textContent));
  for (const anchor of ['start', 'end']) {
    const ticks = labels.filter(n => n.attrs['text-anchor'] === anchor), values = ticks.map(t => Number(t.textContent));
    assert.equal(new Set(values).size, ticks.length);
    assert.equal(values[0], data[0][0]); assert.equal(values.at(-1), data.at(-1)[0]);
    if (anchor === 'start') {
      assert.notEqual(ticks[0].attrs.y, ticks.at(-1).attrs.y); // Long endpoint labels get separate baselines.
      for (const t of ticks) assert.ok(+t.attrs.x + t.textContent.length * 7.6 <= width);
    }
  }
  const [first, middle, last] = points(byTag(svg, 'polyline')[0]);
  for (const i of [0, 1]) { assert.notEqual(first[i], last[i]); near(middle[i], (first[i] + last[i]) / 2); }
});

test('two full 10,000-point runs use exactly two polylines, with constant SVG node count', () => {
  const c = curve(Array.from({length: 10000}, (_, i) => [i, i < 7000 ? i / 7000 : 1]), 1, 3500);
  const svg = bench().draw(c, c), lines = byTag(svg, 'polyline');
  assert.equal(lines.length, 2); assert.ok(nodes(svg).length < 100);
  for (const line of lines) assert.equal(points(line).length, 10000);
});
