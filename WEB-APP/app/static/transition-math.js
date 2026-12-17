/* Single measured R(T) sweep; no fitting, smoothing or extrapolation. */
const TransitionMath = (() => {
  const MAX_BYTES = 1024 * 1024, MAX_POINTS = 10000;
  const DECIMAL = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;
  const DEMO_POINTS = [[2, 0], [3, 0], [4, .2], [5, .6], [6, 1], [7, 1], [8, 1]];
  const demo = Object.freeze({label: '合成演示（非实测）', text: ['T_K,R_ohm', ...DEMO_POINTS.map(pair => pair.join(','))].join('\n')});

  // Use only the reserved label or an exact match to the bundled example's validated, ascending points.
  // A filename, the apparent transition shape, or its agreement with a prediction is not provenance.
  function isDemo(points, source) {
    return source?.trim() === demo.label || points.length === DEMO_POINTS.length &&
      points.every(({t, r}, i) => t === DEMO_POINTS[i][0] && r === DEMO_POINTS[i][1]);
  }

  function oversized(text) {
    if (text.length > MAX_BYTES) return true;
    if (text.length * 3 <= MAX_BYTES) return false;
    let bytes = 0;
    for (const char of text) {
      const cp = char.codePointAt(0);
      bytes += cp < 0x80 ? 1 : cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
      if (bytes > MAX_BYTES) return true;
    }
    return false;
  }

  function orderedSweep(points) {
    if (!Array.isArray(points) || points.length < 3) throw new Error('一次扫描至少需要 3 个实测点。');
    if (points.length > MAX_POINTS) throw new Error('一次扫描不能超过 10000 个实测点。');
    let direction = 0;
    for (let i = 0; i < points.length; ++i) {
      const p = points[i];
      if (!Number.isFinite(p?.t) || !Number.isFinite(p?.r)) throw new Error(`第 ${i + 1} 个点的温度和电阻必须是有限数值。`);
      if (p.t < 0) throw new Error(`第 ${i + 1} 个点的温度不能低于 0 K。`);
      if (!i) continue;
      const step = Math.sign(p.t - points[i - 1].t);
      if (!step) throw new Error(`第 ${i + 1} 个点的温度重复，请检查原始扫描。`);
      if (direction && step !== direction) throw new Error(`第 ${i + 1} 个点的温度发生折返，请分开输入升温和降温扫描。`);
      direction = step;
    }
    return direction < 0 ? {points: points.slice().reverse(), direction: 'cooling'} : {points, direction: 'warming'};
  }

  function unquote(field) {
    const s = field.trim();
    return s.length >= 2 && s.startsWith('"') && s.endsWith('"') ? s.slice(1, -1).trim() : s;
  }

  function decimal(s) {
    if (!DECIMAL.test(s)) return NaN;
    const n = Number(s);
    // A nonzero reading outside the representable range must not turn into a measured zero.
    return n === 0 && /[1-9]/.test(s.split(/[eE]/, 1)[0]) ? NaN : n;
  }

  function parseSweep(text) {
    if (typeof text !== 'string') throw new Error('请输入两列温度和电阻文本。');
    if (oversized(text)) throw new Error('输入文本不能超过 1 MiB（按 UTF-8 字节计）。');
    const points = [], lines = text.replace(/^\uFEFF/, '').split(/\r\n?|\n/);
    const first = lines.findIndex(line => line.trim());
    const delimiter = first >= 0 && lines[first].includes(',') ? ',' : '\t';
    for (let i = 0; i < lines.length; ++i) {
      const line = lines[i];
      // Do not trim away TSV delimiters: even an empty cell is still a column.
      if (!line.trim() && (delimiter === ',' || !line.includes('\t'))) continue;
      const cells = line.split(delimiter, 3);
      if (cells.length !== 2 || line.includes(delimiter === ',' ? '\t' : ',')) {
        throw new Error(`第 ${i + 1} 行应恰好有两列；整份数据请统一使用逗号或制表符分隔。`);
      }
      const [left, right] = cells.map(unquote);
      if (i === first && ((left === 'T_K' && right === 'R_ohm') || (left === 'T (K)' && right === 'R (Ω)'))) continue;
      const t = decimal(left), r = decimal(right);
      if (!Number.isFinite(t) || !Number.isFinite(r)) {
        const hint = i === first ? '可用表头为 T_K,R_ohm 或 T (K),R (Ω)。' : '';
        throw new Error(`第 ${i + 1} 行应为可表示的有限数值：温度（K）、电阻（Ω）。${hint}`);
      }
      if (points.length === MAX_POINTS) throw new Error('一次扫描不能超过 10000 个实测点。');
      points.push({t, r});
    }
    return orderedSweep(points);
  }

  function parse(text) { return parseSweep(text).points; }

  // Compensated sum of actual readings, not a temperature-weighted or interpolated mean.
  function mean(ref) {
    if (ref.every(p => p.r === ref[0].r)) return ref[0].r;
    // A small power of two leaves headroom for the sum without erasing small residuals.
    const headroom = 2 * ref.length;
    const scale = ref.some(p => Math.abs(p.r) >= Number.MAX_VALUE / headroom) ? 2 ** Math.ceil(Math.log2(headroom)) : 1;
    let sum = 0, correction = 0;
    for (const {r} of ref) {
      const x = r / scale, next = sum + x;
      correction += Math.abs(sum) >= Math.abs(x) ? (sum - next) + x : (x - next) + sum;
      sum = next;
    }
    return (sum + correction) / (ref.length / scale);
  }

  function segmentHit(a, b, normal, level, refMin) {
    // Interpolate in common resistance units so b.r - a.r cannot overflow.
    const scale = Math.max(normal, Math.abs(a.r), Math.abs(b.r)), start = a.r / scale;
    const weight = (level * (normal / scale) - start) / (b.r / scale - start);
    if (b.t > refMin) {
      // Clip the last segment in interpolation coordinates; never round a synthetic R at refMin.
      const limit = (refMin - a.t) / (b.t - a.t);
      if (weight - limit > Number.EPSILON * weight) return null;
      if (weight >= limit) return refMin;
    }
    return Math.min(refMin, a.t + weight * (b.t - a.t));
  }

  function crossing(curve, normal, percent, refMin, notes) {
    const level = percent / 100;
    const omit = reason => { notes.push(`${percent}%：${reason}`); return null; };
    const side = curve.map(({r}) => {
      const d = r / normal - level;
      // Decimal readings such as 0.3 / 3 differ from their threshold by roundoff alone.
      return Math.abs(d) <= Number.EPSILON * level ? 0 : Math.sign(d);
    });
    let hits = 0, up = null;
    for (let i = 0; i < curve.length && curve[i].t <= refMin; ++i) {
      const here = side[i], next = side[i + 1];
      if (here === 0) {
        if (next === 0) return omit('阈值处存在平台，不能确定唯一温度。');
        ++hits; // An exact sample belongs to both adjoining segments; count it only once.
        if (curve.length > 1 && (i === 0 || side[i - 1] < 0) && (next === undefined || next > 0)) up = curve[i].t;
      } else if (next === -here) {
        const t = segmentHit(curve[i], curve[i + 1], normal, level, refMin);
        if (t === null) continue;
        ++hits;
        if (here < 0) up = t;
      }
    }
    if (!hits) return omit('在正常态区间下限及以下未找到交点，不作外推。');
    if (hits > 1) return omit('存在多个交点，不能确定唯一温度。');
    if (up === null) return omit('没有正向穿越：可能为反向交点或仅接触阈值。');
    return up;
  }

  function analyze(points, refMin, refMax) {
    const {points: sweep} = orderedSweep(points);
    if (!Number.isFinite(refMin) || !Number.isFinite(refMax) || refMin >= refMax) {
      throw new Error('正常态区间须为有限温度（K），且下限必须小于上限。');
    }
    if (refMin < sweep[0].t || refMax > sweep[sweep.length - 1].t) throw new Error('正常态区间必须位于实测温度范围内。');
    const ref = sweep.filter(p => p.t >= refMin && p.t <= refMax);
    if (ref.length < 2) throw new Error('正常态区间内至少需要 2 个实测点（含区间端点）。');
    const normal = mean(ref);
    if (!Number.isFinite(normal) || normal <= 0) throw new Error('正常态区间的平均电阻必须是大于 0 的有限数值。');

    const notes = [], levels = [10, 50, 90];
    const curve = sweep.slice(0, sweep.indexOf(ref[0]) + 1); // includes the point bracketing refMin
    const temps = levels.map(percent => crossing(curve, normal, percent, refMin, notes));
    // Compare all available pairs before withholding either member of an unresolved pair.
    const unordered = new Set();
    for (let i = 0; i < temps.length; ++i) {
      for (let j = i + 1; j < temps.length; ++j) {
        if (temps[i] !== null && temps[j] !== null && temps[i] >= temps[j]) {
          unordered.add(i); unordered.add(j);
          notes.push(`${levels[i]}% 与 ${levels[j]}% 的交点温度未严格递增，不报告这两个温度。`);
        }
      }
    }
    for (const i of unordered) temps[i] = null;
    const [tc10, tc50, tc90] = temps;
    const width = temps.every(t => t !== null) ? tc90 - tc10 : null;
    return {normal, refCount: ref.length, tc10, tc50, tc90, width, notes};
  }

  return Object.freeze({ parse, parseSweep, analyze, isDemo, demo });
})();

if (typeof module !== 'undefined' && module.exports) module.exports = TransitionMath;
