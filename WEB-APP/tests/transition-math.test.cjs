const { test } = require('node:test');
const assert = require('node:assert/strict');
const { parse, parseSweep, analyze } = require('../app/static/transition-math.js');

const demo = 'T_K,R_ohm\n2,0\n3,0\n4,0.2\n5,0.6\n6,1\n7,1\n8,1';
const readings = (...rs) => rs.map((r, t) => ({t, r}));
const chinese = /[\u4e00-\u9fff]/;
function near(value, expected) {
  assert.ok(Number.isFinite(value) && Math.abs(value - expected) < 1e-12, `${value} != ${expected}`);
}

test('demo: inclusive normal-state mean, three interpolated temperatures and 90–10 width', () => {
  assert.deepEqual(analyze(parse(demo), 6, 8), {
    normal: 1, refCount: 3, tc10: 3.5, tc50: 4.75, tc90: 5.75, width: 2.25, notes: [],
  });
});

test('BOM, blank lines, quoted TSV header/numbers and a single cooling sweep', () => {
  const text = '\uFEFF\r\n  \r\n"T (K)"\t"R (Ω)"\r\n"4"\t"+2e-1"\r\n3\t.0\r\n"2."\t"-5E-3"\r\n';
  const expected = [{t: 2, r: -0.005}, {t: 3, r: 0}, {t: 4, r: 0.2}];
  const warming = ' \t\r 2, -0.005\r"3",0\r4,2e-1'; // headerless CSV
  assert.deepEqual(parseSweep(text), {points: expected, direction: 'cooling'});
  assert.deepEqual(parseSweep(warming), {points: expected, direction: 'warming'});
  assert.deepEqual(parse(text), expected);
  assert.deepEqual(parse(warming), expected);
  const cooling = parse(demo).reverse(), original = cooling.slice();
  assert.deepEqual(analyze(cooling, 6, 8), analyze(parse(demo), 6, 8));
  assert.deepEqual(cooling, original); // never reverse a caller's array in place
});

test('wrong headers, bad measurements and extra or mixed columns are not discarded', () => {
  for (const header of ['T_C,R_ohm', 'T (K),R (mΩ)', 'R_ohm,T_K', 'T_K,R_ohm,notes']) {
    assert.throws(() => parse(`${header}\n1,1\n2,2\n3,3`), chinese, header);
  }
  for (const bad of ['2,', ',2', '2,2,', '2,2,3', '2,Infinity', 'NaN,2', '2,1e400', '2,1e-400', '0x2,2',
    '2,1 Ω', '2,"1,000"', '"2,2', '2,2"', 'T_K,R_ohm', '2\t2', '# comment']) {
    assert.throws(() => parse(`0,0\n1,1\n${bad}\n3,3`), chinese, bad);
  }
  for (const bad of ['2\t', '\t2', '2\t2\t', '\t2\t2', '\t', '2,2\t2']) {
    assert.throws(() => parse(`0\t0\n1\t1\n${bad}\n3\t3`), chinese, bad);
  }
});

test('enforces single monotonic, nonnegative-T scan and minimum point count', () => {
  for (const input of [null, '', 'T_K,R_ohm\n1,0\n2,1', '-1,0\n0,0\n1,1',
    '1,0\n2,1\n2,2', '1,0\n3,1\n2,2', '3,3\n2,2\n3,1']) {
    assert.throws(() => parse(input), chinese);
  }
});

test('size limit counts UTF-8 bytes before trimming; point limit excludes the header', () => {
  const limit = 1024 * 1024, base = '\uFEFF1,0\n2,1\n3,1\n';
  const remaining = limit - Buffer.byteLength(base);
  const full = base + '\u3000'.repeat(Math.floor(remaining / 3)) + ' '.repeat(remaining % 3);
  assert.equal(Buffer.byteLength(full), limit);
  assert.equal(parse(full).length, 3);
  assert.throws(() => parse(full + ' '), /1 MiB/);
  const table = 'T_K,R_ohm\n' + Array.from({length: 10000}, (_, i) => `${i},0\n`).join('');
  assert.equal(parse(table).length, 10000);
  assert.throws(() => parse(table + '10000,0'), /10000/);
});

test('rejects invalid direct input, nonnumeric, reversed, uncovered or sparsely sampled reference ranges', () => {
  const p = parse(demo);
  for (const [min, max] of [['6', 8], [6, Infinity], [NaN, 8], [8, 6], [6, 6], [1, 6], [6, 9], [6.1, 6.9], [6.5, 7.5]]) {
    assert.throws(() => analyze(p, min, max), chinese);
  }
  for (const invalid of [null, p.slice(0, 2), [...p, {t: 8, r: 1}], [...p, {t: 7.5, r: 1}],
    [null, ...p], [{t: -1, r: 0}, ...p], [{t: '1', r: 0}, ...p], [{t: 1, r: NaN}, ...p]]) {
    assert.throws(() => analyze(invalid, 6, 8), chinese);
  }
  for (const rs of [[0, 0], [-1, 1], [-2, 1]]) assert.throws(() => analyze(readings(0, ...rs), 1, 2), /平均电阻/);
});

test('reference uses every actual resistance (even signed) with equal weight, not temperature spacing', () => {
  const data = '0,-1\n2,0\n4,2\n5,2\n6,-1\n8,5';
  const result = analyze(parse(data), 5, 8);
  assert.equal(result.normal, 2);
  assert.equal(result.refCount, 3);
  near(result.tc10, 2.2); near(result.tc50, 3); near(result.tc90, 3.8);
  near(result.width, 1.6);
  assert.deepEqual(result.notes, []);
});

test('cuts the crossing search at the interpolated lower reference boundary, including that boundary', () => {
  // At 4 K the segment from (2,0) to (6,1) reaches 50%; its 90% crossing lies outside.
  const p = parse('0,0\n2,0\n6,1\n8,1\n9,7');
  const a = analyze(p, 4, 8.5);
  assert.equal(a.normal, 1); assert.equal(a.refCount, 2); // neither interpolated endpoint is a reading
  near(a.tc10, 2.4); assert.equal(a.tc50, 4); assert.equal(a.tc90, null); assert.equal(a.width, null);
  assert.match(a.notes.join(' '), /90%.*未找到/);
  const b = analyze(p, 3.5, 8.5);
  near(b.tc10, 2.4); assert.equal(b.tc50, null);
  const tiny = [{t: 0, r: 0}, {t: 2, r: Number.MIN_VALUE}, {t: 3, r: Number.MIN_VALUE}];
  const c = analyze(tiny, 1, 3); // still crosses 10% and 50% on the final half-segment
  near(c.tc10, 0.2); assert.equal(c.tc50, 1); assert.equal(c.tc90, null);
});

test('exact hits at a sample or either search endpoint count once, including 0 K', () => {
  const a = analyze(readings(0.1, 0.5, 0.9, 1.1, 0.1), 2, 3);
  assert.deepEqual(a, {normal: 1, refCount: 2, tc10: 0, tc50: 1, tc90: 2, width: 2, notes: []});
});

test('multiple or touching intersections withhold only affected thresholds, and suppress width', () => {
  // One rise, fall, then rise across 50%; 10% and 90% still have unique crossings.
  const a = analyze(readings(0, 0.2, 0.6, 0.4, 0.7, 1, 1), 5, 6);
  near(a.tc10, 0.5); assert.equal(a.tc50, null); near(a.tc90, 4 + 2 / 3); assert.equal(a.width, null);
  assert.match(a.notes.join(' '), /50%.*多个/);
  // A down-crossing followed by just one up-crossing is not a unique intersection either.
  assert.equal(analyze(readings(0.8, 0.3, 1, 1), 2, 3).tc50, null);
  const touch = analyze(readings(0, 0.5, 0, 2), 2, 3);
  assert.equal(touch.tc50, null); assert.match(touch.notes.join(' '), /50%.*接触/);
});

test('a plateau on a decimal threshold is ambiguous; a plateau away from it is harmless', () => {
  const a = analyze(readings(0, 0.3, 0.3, 1.5, 2.8, 3, 3), 5, 6);
  assert.equal(a.normal, 3); assert.equal(a.tc10, null); assert.equal(a.tc50, 3);
  near(a.tc90, 3 + 1.2 / 1.3); assert.equal(a.width, null);
  assert.match(a.notes.join(' '), /10%.*平台/);
});

test('missing and negative-going crossings never become extrapolated temperatures', () => {
  const missing = analyze(readings(0.25, 0.5, 1, 1), 2, 3);
  assert.equal(missing.tc10, null); assert.equal(missing.tc50, 1); near(missing.tc90, 1.8);
  assert.equal(missing.width, null); assert.match(missing.notes.join(' '), /10%.*未找到/);
  const down = analyze(readings(1, 0.7, 0.3, 0, 2), 3, 4);
  assert.deepEqual([down.tc10, down.tc50, down.tc90, down.width], [null, null, null, null]);
  assert.equal(down.notes.length, 3);
  for (const note of down.notes) assert.match(note, /反向/);
  const first = analyze(readings(0.1, 1.9, 1), 0, 1); // search region is a single point with no slope
  assert.deepEqual([first.tc10, first.tc50, first.tc90, first.width], [null, null, null, null]);
});

test('large finite resistances do not overflow the reference mean or crossing interpolation', () => {
  const r = Number.MAX_VALUE, a = analyze(readings(-r, r, r), 1, 2);
  assert.equal(a.normal, r); near(a.tc10, 0.55); near(a.tc50, 0.75); near(a.tc90, 0.95); near(a.width, 0.4);
  const large = analyze(readings(0, r, r / 2), 1, 2);
  near(large.normal / r, 0.75);
  const residual = analyze(readings(0, r, -r, 3e-308), 1, 3);
  near(residual.normal / 1e-308, 1);
});

test('thresholds not separable in the supplied temperature precision cannot yield a width', () => {
  const step = Number.EPSILON;
  const a = analyze([{t: 1, r: 0}, {t: 1 + step, r: 1}, {t: 1 + 2 * step, r: 1}], 1 + step, 1 + 2 * step);
  assert.equal(a.tc10, null); assert.equal(a.tc50, null); assert.equal(a.tc90, 1 + step);
  assert.equal(a.width, null); assert.match(a.notes.join(' '), /递增/);
});
