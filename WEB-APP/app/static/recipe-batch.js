/* Versioned UTF-8 JSON. Only the model-free weighing geometry and saved specimen records go on disk. */
const RecipeBatch = (() => {
  const FORMAT = 'lmsc-recipe-batch', VERSION = 1, MAX_BYTES = 16 * 1024 * 1024;
  const MAX_PER_SAMPLE = 16, MAX_CURVES = 64;
  // Even all 11 rows with 6 elements and maximum-length, JSON-escaped review fields fit in 64 KiB.
  // Leave that space free: editing a note or toggling a checkbox must not strand a full batch.
  const CURVE_BUDGET = MAX_BYTES - 64 * 1024;
  const curveSizes = new WeakMap(); // Only immutable, already analyzed records; never retains a discarded batch.
  const elements = new Set(('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn ' +
    'Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd ' +
    'Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf ' +
    'Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og').split(' '));

  function check(ok, message) { if (!ok) throw new Error(message); }
  const object = x => x !== null && typeof x === 'object' && !Array.isArray(x);
  const has = (x, key) => Object.hasOwn(x, key);
  const range = (n, lo, hi) => Number.isFinite(n) && lo <= n && n <= hi;
  const integer = (n, lo, hi) => Number.isInteger(n) && lo <= n && n <= hi;
  const grams = n => range(n, 1e-6, 1e6);
  const list = (a, lo, hi) => Array.isArray(a) && integer(a.length, lo, hi);
  const textField = (s, limit) => typeof s === 'string' && s.length <= limit && !/[\uD800-\uDFFF]/u.test(s);

  function fields(x, required, label, optional = []) {
    check(object(x) && required.every(k => has(x, k)) &&
      Object.keys(x).every(k => required.includes(k) || optional.includes(k)), `${label}缺少必填字段或含有未知字段。`);
  }
  function choice(x, keys, label) {
    const present = keys.filter(k => has(x, k));
    check(present.length === 1, `${label}必须且只能指定一种。`);
    return present[0];
  }
  function utf8Bytes(s) {
    let n = s.length;
    for (let i = s.search(/[^\x00-\x7F]/); i >= 0 && i < s.length; ++i) {
      const c = s.charCodeAt(i);
      if (c < 128) continue;
      n += c < 0x800 ? 1 : 2;
      if (c >= 0xd800 && c <= 0xdbff && s.charCodeAt(i + 1) >= 0xdc00 && s.charCodeAt(i + 1) <= 0xdfff) ++i;
    }
    return n;
  }
  function checkSize(text) {
    check(typeof text === 'string', '批次文件须为 UTF-8 JSON 文本。');
    check(text.length <= MAX_BYTES && (text.length * 3 <= MAX_BYTES || utf8Bytes(text) <= MAX_BYTES), '批次文件不能超过 16 MiB（UTF-8）。');
  }

  function parseFile(text) {
    // The byte cap alone would still admit millions of tiny nested arrays. Bound the JSON framing before
    // it can allocate them, skipping quoted strings (including all raw curve data). JSON.parse owns syntax.
    const number = /[-+.\dEe]{1,65}/y;
    let quoted = false, depth = 0, commas = 0;
    for (let i = 0; i < text.length; ++i) {
      const c = text[i];
      if (quoted) { if (c === '\\') ++i; else if (c === '"') quoted = false; continue; }
      if (c === '"') quoted = true;
      else if (c === '{' || c === '[') check(++depth <= 12, '批次 JSON 嵌套层数过多。');
      else if (c === '}' || c === ']') --depth;
      else if (c === ',') check(++commas <= 8192, '批次 JSON 数据项过多。');
      else if (c === '-' || c >= '0' && c <= '9') {
        number.lastIndex = i;
        const [raw] = number.exec(text), n = Number(raw);
        check(raw.length <= 64 && Number.isFinite(n) && (n !== 0 || !/[1-9]/.test(raw.split(/[eE]/, 1)[0])),
          '批次中的质量、温度或其他数值超出可表示范围，不能把非零记录读成零。');
        i = number.lastIndex - 1;
      }
    }
    try { return JSON.parse(text.replace(/^\uFEFF/, '')); } catch (_) { throw new Error('批次文件不是有效的 UTF-8 JSON 文本。'); }
  }

  function parts(a, field, label) {
    check(list(a, 2, 6), `${label}须包含 2 至 6 种元素。`);
    const seen = new Set();
    for (const p of a) {
      fields(p, ['element', field], label);
      check(elements.has(p.element) && !seen.has(p.element), `${label}含未知或重复的元素。`);
      check(field === 'percent' ? range(p.percent, 0, 100) : Number.isFinite(p.ratio) && p.ratio > 0, `${label}的百分比或质量份数无效。`);
      seen.add(p.element);
    }
    if (field === 'percent') check(Math.abs(a.reduce((s, p) => s + p.percent, 0) - 100) <= 1e-6, `${label}的百分比合计须为 100。`);
    return a;
  }

  // A file, unlike a response just received from the service, is not evidence the formula was parsed.
  // Check the service's bounded grammar, including subscript digits and parentheses, before accepting it.
  const formulaKey = s => s.trim().replace(/（/g, '(').replace(/）/g, ')').replace(/[₀-₉]/g, c => String(c.charCodeAt(0) - 0x2080));
  function formulaParts(raw) {
    const error = '化学式须为不超过 256 个字符的有效计量式，包含 2 至 6 种元素，括号至多 8 层。';
    check(textField(raw, 256), error);
    const s = formulaKey(raw), term = /([A-Z][a-z]?|\))(\d+(?:\.\d+)?)?/y, groups = [new Map()];
    check(!/\.\d+\(*H2O/.test(s), error); // As in the service, reject ambiguous hydrate dots.
    for (let i = 0; i < s.length;) {
      if (s[i] === '(') { check(groups.length <= 8, error); groups.push(new Map()); ++i; continue; }
      term.lastIndex = i;
      const m = term.exec(s);
      check(m, error);
      const [, token, subscript] = m, scale = Number(subscript ?? 1);
      check(scale > 0 && (elements.has(token) || token === ')' && groups.length > 1), error);
      const group = token === ')' ? groups.pop() : [[token, 1]], outer = groups[groups.length - 1];
      check(token !== ')' || group.size > 0, error);
      for (const [e, n] of group) outer.set(e, (outer.get(e) || 0) + n * scale);
      i = term.lastIndex;
    }
    check(groups.length === 1 && integer(groups[0].size, 2, 6), error);
    return Array.from(groups[0], ([element, ratio]) => ({element, ratio}));
  }

  function requestInfo(q, source) {
    check(source === null || source === 'paper-ga-in-sn' || Number.isSafeInteger(source) && source >= 2, '配方起点须为空、有效的 CSV 行号或已知文献配比。');
    check(object(q), '批次缺少配方请求。');
    const target = choice(q, ['components', 'target_mass_ratio', 'target_formula'], '目标组成');
    const mode = choice(q, ['sample_mass_g', 'fixed_component', 'fixed_stock'], '质量条件');
    fields(q, ['basis', target, mode, 'sweep'], '配方请求'); // In particular, never forward a model key or measurements.
    const quick = target !== 'components';
    check(['wt', 'at'].includes(q.basis) && (!quick || q.basis === (target === 'target_formula' ? 'at' : 'wt')), '目标组成的输入基准不符。');
    const targetParts = target === 'target_formula' ? formulaParts(q.target_formula) : parts(q[target], quick ? 'ratio' : 'percent', '目标组成');
    const symbols = targetParts.map(p => p.element);
    let stockParts = null;
    if (mode === 'sample_mass_g') check(grams(q.sample_mass_g), '每份总质量须在 0.000001 至 1000000 g 之间。');
    if (mode === 'fixed_component') {
      fields(q.fixed_component, ['element', 'mass_g'], '固定元素');
      check(grams(q.fixed_component.mass_g) && targetParts.some(p => p.element === q.fixed_component.element && p.percent > 0), '固定元素须在基准配方中占正比，且克数须在允许范围内。');
    }
    if (mode === 'fixed_stock') {
      const s = q.fixed_stock, formula = s?.basis === 'formula';
      fields(s, ['basis', 'mass_g', 'policy', formula ? 'formula' : 'components'], '母体定义');
      check((formula || s.basis === 'mass_ratio') && grams(s.mass_g) && ['minimum', 'outside'].includes(s.policy), '母体的组成基准、克数或补料策略无效。');
      stockParts = formula ? formulaParts(s.formula) : parts(s.components, 'ratio', '母体质量比');
      check(stockParts.every(p => symbols.includes(p.element)), '目标配方缺少母体中的元素。');
    }
    if (quick) check(mode === 'fixed_stock' && q.fixed_stock.policy === 'minimum' && q.sweep === null && source === null, '快捷目标仅用于无梯度、最少补料的固定母体配方，不能带其他起点。');
    if (q.sweep !== null) {
      const s = q.sweep;
      fields(s, ['vary', 'balance', 'step', 'each_side'], '梯度');
      check(symbols.includes(s.vary) && symbols.includes(s.balance) && s.vary !== s.balance &&
        range(s.step, 1e-6, 100) && integer(s.each_side, 1, 5), '梯度元素、步长或每侧份数无效。');
    }
    return {target, targetParts, symbols, stockParts};
  }

  // Only compare against a small, already allowlisted request (JSON member order is insignificant).
  function echoed(value, expected) {
    if (value === expected) return true;
    if (Array.isArray(expected)) return Array.isArray(value) && value.length === expected.length && expected.every((v, i) => echoed(value[i], v));
    return object(expected) && object(value) && Object.keys(value).length === Object.keys(expected).length &&
      Object.keys(expected).every(k => has(value, k) && echoed(value[k], expected[k]));
  }
  const sameFormula = (s, expected) => textField(s, 256) && formulaKey(s) === formulaKey(expected);

  function geometry(plan, q, info, reading) {
    const {target, targetParts, symbols, stockParts} = info, stock = q.fixed_stock;
    fields(plan, ['basis', 'sample_mass_g', 'fixed_component', 'sweep', 'skipped', 'skipped_mass', 'elements', 'molar_masses_g_mol', 'rows',
      ...(stock ? ['fixed_stock'] : []), ...(target !== 'components' ? [target] : []), ...(reading ? [] : ['model'])], '称量单');
    check((reading || plan.model === null) && plan.basis === q.basis && plan.sample_mass_g === (q.sample_mass_g ?? null) &&
      echoed(plan.fixed_component, q.fixed_component ?? null) && echoed(plan.sweep, q.sweep) && echoed(plan.elements, symbols), '称量单的基准、质量条件、元素或梯度与请求不符。');
    const masses = plan.molar_masses_g_mol;
    fields(masses, symbols, '冻结的原子量表');
    check(symbols.every(e => range(masses[e], 1, 300)), '称量单的元素原子量超出有效范围。');
    if (target !== 'components') check(target === 'target_formula' ? sameFormula(plan[target], q[target]) : echoed(plan[target], q[target]), '称量单的快捷目标与请求不符。');
    if (stock) {
      const s = plan.fixed_stock, formula = stock.basis === 'formula';
      fields(s, [...Object.keys(stock), 'wt_fractions'], '冻结的母体');
      check(s.basis === stock.basis && s.mass_g === stock.mass_g && s.policy === stock.policy &&
        (formula ? sameFormula(s.formula, stock.formula) : echoed(s.components, stock.components)), '冻结的母体与请求不符。');
      fields(s.wt_fractions, stockParts.map(p => p.element), '母体质量分数');
      const ratios = formula ? stockParts.map(({element, ratio}) => ({element, ratio: ratio * masses[element]})) : stockParts;
      check(RecipeSheet.ratiosMatch(ratios, s.wt_fractions), '母体质量分数与组成定义不符。');
    }
    const sides = q.sweep?.each_side ?? 0, count = 2 * sides + 1;
    check(list(plan.rows, 1, count) && plan.skipped === count - plan.rows.length &&
      integer(plan.skipped_mass, 0, q.sample_mass_g ? 0 : plan.skipped), '样品数或跳过的梯度数与请求不符。');
    let previous = -sides - 1, baseline = null;
    const rows = Array.from(plan.rows, row => {
      fields(row, ['offset', 'delta_pct', 'sample_mass_g', 'components', ...(reading ? [] : ['predicted_tc_k'])], '样品称量行');
      check(integer(row.offset, -sides, sides) && row.offset > previous && row.delta_pct === row.offset * (q.sweep?.step ?? 0), '样品偏移重复、乱序或超出梯度范围。');
      previous = row.offset;
      check((reading || row.predicted_tc_k === null) && grams(row.sample_mass_g) && (!q.sample_mass_g || row.sample_mass_g === q.sample_mass_g) &&
        list(row.components, symbols.length, symbols.length), '样品的质量、组分数或无预测状态无效。');
      for (const [i, c] of row.components.entries()) {
        fields(c, ['element', 'wt_pct', 'at_pct', 'mass_g', ...(stock ? ['stock_g', 'add_g'] : [])], '元素称量明细');
        check(c.element === symbols[i] && range(c.wt_pct, 0, 100) && range(c.at_pct, 0, 100) && range(c.mass_g, 0, 1e6) &&
          (!stock || range(c.stock_g, 0, 1e6) && range(c.add_g, 0, 1e6)), '样品的元素、百分比或克数无效。');
      }
      if (row.offset === 0) baseline = row;
      const {predicted_tc_k, ...shape} = row;
      return reading ? {...shape, predicted_tc_k: null} : shape;
    });
    check(baseline, '称量单缺少偏移为 0 的基准样品。');
    if (target !== 'components') {
      const pct = Object.fromEntries(baseline.components.map(c => [c.element, c[`${q.basis}_pct`]]));
      check(RecipeSheet.ratiosMatch(targetParts, pct, 100), '基准配方与目标化学式或质量比不符。');
    }
    const {model, ...shape} = plan;
    return reading ? {...shape, rows, model: null} : {...shape, rows};
  }

  function review(plan, r) {
    fields(r, ['masses_g', ...(plan.fixed_stock ? ['stock_mass_g'] : [])], '实称记录', ['experiment_id', 'measured_tc_k', 'note']);
    fields(r.masses_g, plan.elements, '实称克数');
    for (const [k, cap] of [['experiment_id', 80], ['note', 160]]) {
      if (has(r, k)) check(textField(r[k], cap), `实验编号或备注不是有效文本，或超过 ${cap} 个字符。`);
    }
    check(!has(r, 'measured_tc_k') || r.measured_tc_k !== undefined, '实测 Tc 未测时请留空，不要填入无效值。');
    RecipeSheet.actualComposition(plan, r); // Same physical weighings, mass fractions and optional Tc as the review form.
  }
  function verifyCurve(r) {
    fields(r, ['text', 'source', 'min', 'max', 'tc50'], '曲线记录');
    check(textField(r.source, 300) && r.source.trim(), '曲线来源须为 1 至 300 个字符的文本。');
    check(r.tc50 === null || Number.isFinite(r.tc50) && r.tc50 >= 0, '曲线 Tc50 必须是非负有限数值，未确定时须为 null。');
    const {text, source, min, max} = r;
    check(typeof TransitionMath !== 'undefined' && typeof TransitionMath?.isDemo === 'function', '曲线分析组件未载入，无法核对样品实测曲线。');
    const points = TransitionMath.parse(text);
    check(!TransitionMath.isDemo(points, source), '合成演示不能作为样品实测曲线保存。');
    const {tc50} = TransitionMath.analyze(points, min, max);
    check(tc50 === r.tc50, '曲线记录的 Tc50 与原始数据及参考温区重新计算的结果不符。');
    const copy = Object.freeze({text, source, min, max, tc50});
    curveSizes.set(copy, utf8Bytes(JSON.stringify(copy)));
    return copy;
  }
  function samples(records, plan) {
    const remaining = new Set(plan.rows.map(r => r.offset));
    check(list(records, remaining.size, remaining.size), '批次必须为每一行样品保存一份记录（含未勾选样品）。');
    let count = 0, bytes = 0;
    return Array.from(records, r => {
      fields(r, ['offset', 'selected', 'review', 'curves'], '样品记录');
      check(remaining.delete(r.offset) && typeof r.selected === 'boolean', '样品记录的偏移不存在、重复或勾选标记无效。');
      if (r.review !== null) review(plan, r.review);
      check(list(r.curves, 0, MAX_PER_SAMPLE), `每份样品最多保存 ${MAX_PER_SAMPLE} 条曲线。`);
      count += r.curves.length;
      check(count <= MAX_CURVES, `每批最多保存 ${MAX_CURVES} 条曲线。`);
      const curves = Array.from(r.curves, c => {
        const copy = curveSizes.has(c) ? c : verifyCurve(c);
        bytes += curveSizes.get(copy);
        check(bytes <= CURVE_BUDGET, '整批曲线超过文件容量：16 MiB 中须为称量及实称记录保留 64 KiB。');
        return copy;
      });
      return {...r, curves};
    });
  }

  const isCollection = (x, type) => Object.prototype.toString.call(x) === `[object ${type}]`;
  function encode(sheet) {
    check(object(sheet), '请先生成或打开称量单。');
    const {request, source, selected, reviews, curves} = sheet;
    const base = geometry(sheet.base, request, requestInfo(request, source), false);
    const offsets = new Set(base.rows.map(r => r.offset));
    for (const [collection, type] of [[selected, 'Set'], [reviews, 'Map'], [curves, 'Map']]) {
      check(isCollection(collection, type) && collection.size <= offsets.size &&
        Array.from(collection.keys()).every(k => offsets.has(k)), '勾选、实称或曲线记录引用了不存在的样品。');
    }
    const records = base.rows.map(({offset}) => {
      check(!reviews.has(offset) || object(reviews.get(offset)), '实称记录不能为空；没有记录时应省略该样品的复核项。');
      return {offset, selected: selected.has(offset), review: reviews.has(offset) ? reviews.get(offset) : null,
        curves: curves.has(offset) ? curves.get(offset) : []};
    });
    const text = JSON.stringify({format: FORMAT, version: VERSION, encoding: 'UTF-8', request, base, source, samples: samples(records, base)});
    checkSize(text);
    return text;
  }
  function decode(text, checkPlan) {
    checkSize(text);
    const file = parseFile(text);
    check(object(file) && file.format === FORMAT, '文件不是本应用的配方批次。');
    check(file.version === VERSION && file.encoding === 'UTF-8', '不支持此批次文件的版本或编码。');
    fields(file, ['format', 'version', 'encoding', 'request', 'base', 'source', 'samples'], '批次文件');
    const {request, source} = file, base = geometry(file.base, request, requestInfo(request, source), true);
    check(typeof checkPlan === 'function', '缺少称量单校验组件，无法安全打开批次。');
    const records = samples(file.samples, base), result = checkPlan(base, request, null);
    check(result === undefined || result === true, '称量单与配方请求不符。');
    const selected = new Set(), reviews = new Map(), curves = new Map();
    for (const r of records) {
      if (r.selected) selected.add(r.offset);
      if (r.review !== null) reviews.set(r.offset, r.review);
      if (r.curves.length) curves.set(r.offset, r.curves);
    }
    return {request, base, source, selected, reviews, curves, prediction: null};
  }
  function appendCurve(sheet, offset, record) {
    check(list(sheet?.base?.rows, 1, 11) && sheet.base.rows.some(r => r?.offset === offset) &&
      isCollection(sheet.curves, 'Map') && sheet.curves.size <= sheet.base.rows.length, '找不到要记入曲线的样品，或曲线列表无效。');
    const old = sheet.curves.has(offset) ? sheet.curves.get(offset) : [];
    check(list(old, 0, MAX_PER_SAMPLE - 1), `每份样品最多保存 ${MAX_PER_SAMPLE} 条曲线。`);
    const next = [...old, verifyCurve(record)], candidate = new Map(sheet.curves);
    candidate.set(offset, next);
    encode({...sheet, curves: candidate}); // Check the complete export, not just the new curve's raw byte count.
    sheet.curves.set(offset, next); // Sole commit point. Even the previous history array is unchanged on failure.
  }
  return Object.freeze({encode, decode, appendCurve, MAX_BYTES});
})();
