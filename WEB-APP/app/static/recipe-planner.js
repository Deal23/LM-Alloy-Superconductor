/* The service owns composition conversion and gradients. The browser owns the draft and selection. */
const RecipePlanner = (() => {
  const el = name => $(`recipe-${name}`);
  const unit = { wt: '质量百分比（wt%）', at: '原子百分比（at%）' };
  const near100 = n => Math.abs(n - 100) <= 1e-6;
  const massInRange = n => Number.isFinite(n) && n >= 1e-6 && n <= 1e6;
  const fixedMode = () => el('mass-mode').value === 'component';
  const stockMode = () => el('mass-mode').value === 'stock';
  const quickStock = () => stockMode() && !el('manual-target').checked;
  // Significant digits (rather than fixed decimal places) preserve non-zero trace masses.
  const fmt = (n, digits = 6) => String(Number(n.toPrecision(digits)));
  const signed = n => (n > 0 ? '+' : '') + fmt(n);
  let initialized = false, options = null, optionsState = 'idle', optionsId = 0;
  let basis = 'wt', components = [], source = null, edited = false, autoWeigh = false;
  let jobId = 0, busy = '', sheet = null; // A sheet keeps its exact request, plain response and optional prediction.
  let referencedPlan = null, manualTargetEdited = false;

  function note(id, text, error = false) {
    el(id).textContent = text;
    el(id).dataset.error = String(error);
  }
  function controls() {
    const modelReady = optionsState === 'ready' && Boolean(el('model').value);
    el('add').disabled = !options || components.length >= Math.min(6, options.elements.length);
    el('stock-example').disabled = !stockMode() || Boolean(options && !['Ga', 'In', 'Sn'].every(e => options.elements.includes(e)));
    el('basis').disabled = quickStock() || !options || busy === 'convert';
    el('generate').disabled = !options || Boolean(busy);
    el('generate').textContent = busy === 'weigh' ? '生成中' : '生成称量单';
    el('model').disabled = !options?.models.length || optionsState !== 'ready';
    el('predict').disabled = !modelReady || !sheet || Boolean(busy);
    el('predict').textContent = busy === 'predict' ? '预测中' : '预测各份 Tc';
    el('export').disabled = !sheet?.selected.size || Boolean(busy) || (Boolean(sheet.prediction) && !modelReady);
  }
  function updateTotal() {
    const total = components.reduce((sum, c) => sum + Number(c.percent), 0);
    const complete = components.every(c => c.element && c.percent !== '');
    const inRange = components.every(c => Number(c.percent) >= 0 && Number(c.percent) <= 100);
    const valid = complete && inRange && near100(total);
    const hint = !complete ? ' · 请补齐组分' : !inRange ? ' · 各项须在 0–100 之间' : !valid
      ? ` · ${total < 100 ? '还差' : '超出'} ${fmt(Math.abs(100 - total), 8)} 个百分点` : '';
    note('total', `合计 ${fmt(total, 12)} ${basis}%${hint}`, !valid);
  }
  function option(value, label, selected = false, disabled = false) {
    return `<option value="${escapeHtml(value)}"${selected ? ' selected' : ''}${disabled ? ' disabled' : ''}>${escapeHtml(label)}</option>`;
  }
  const ratioSyntax = text => /[:：=＝,，;；、]/.test(text);
  function showDefinitionKinds() {
    for (const name of ['stock', 'target']) {
      const text = el(`${name}-definition`).value.trim();
      const kind = !text ? '' : ratioSyntax(text) ? '质量比' : '化学式 · 原子比';
      if (el(`${name}-kind`).textContent !== kind) el(`${name}-kind`).textContent = kind;
    }
  }
  function showMassFields() {
    const fixed = fixedMode(), stock = stockMode(), quick = quickStock();
    el('origins').hidden = el('source-detail').hidden = el('basis-field').hidden = quick;
    el('target-fields').hidden = el('target-fields').disabled = quick;
    el('basis-label').textContent = stock ? '目标配比基准' : '输入基准';
    el('total-mass-field').hidden = el('mass').disabled = fixed || stock;
    el('fixed-element-field').hidden = el('fixed-element').disabled = !fixed;
    el('fixed-mass-field').hidden = el('fixed-mass').disabled = !fixed;
    el('fixed-hint').hidden = !fixed;
    el('stock-fields').hidden = el('stock-fields').disabled = !stock;
    el('stock-target').hidden = el('stock-policy-field').hidden = el('stock-policy').disabled = !stock || quick;
    el('manual-target-field').hidden = el('manual-target').disabled = !stock;
    el('stock-example').hidden = el('stock-definition').disabled = !stock;
    el('target-definition-field').hidden = el('target-definition').disabled = !quick;
    showDefinitionKinds();
    el('stock-policy-hint').hidden = !stock || quick;
    el('stock-policy-hint').textContent = el('stock-policy').value === 'outside'
      ? '只补母体外元素时，母体内元素比例必须符合目标；不符的梯度份将跳过。'
      : '最少补料：用完母体并达到目标配比，另加纯元素总质量最少。';
  }
  function fixedChoices(symbols) {
    const select = el('fixed-element'), previous = select.value;
    select.innerHTML = option('', '选择固定元素') + symbols.map(s => option(s, s)).join('');
    // Bind the constraint to a symbol, never a row number or the next available option.
    select.value = symbols.includes(previous) ? previous : '';
    if (previous && !select.value && fixedMode()) note('status', `固定元素 ${previous} 已不在配方中，请重新选择。`);
  }
  function sweepChoices(vary = el('vary').value, balance = el('balance').value) {
    const symbols = components.map(c => c.element).filter(Boolean);
    vary = symbols.includes(vary) ? vary : symbols[1] || symbols[0] || '';
    balance = symbols.includes(balance) && balance !== vary ? balance : symbols.find(s => s !== vary) || '';
    el('vary').innerHTML = symbols.map(s => option(s, s)).join('');
    el('vary').value = vary;
    el('balance').innerHTML = symbols.filter(s => s !== vary).map(s => option(s, s)).join('');
    el('balance').value = balance;
    el('sweep-fields').hidden = el('sweep-fields').disabled = !el('sweep').checked;
  }
  function renderComponents(vary, balance) {
    const used = components.map(c => c.element).filter(Boolean);
    const symbols = [...new Set([...(options?.elements || []), ...used])];
    el('unit').textContent = `含量（${basis}%）`;
    el('components').innerHTML = components.map(({element, percent}, i) => {
      const opts = symbols.map(s => option(s, options && !options.elements.includes(s) ? `${s}（暂不支持）` : s,
        s === element, s !== element && used.includes(s))).join('');
      return `<div class="recipe-component">
        <label class="recipe-sr-only" for="recipe-element-${i}">第 ${i + 1} 个组分的元素</label>
        <select id="recipe-element-${i}" data-recipe-element="${i}" required>${option('', '选择元素', !element)}${opts}</select>
        <label class="recipe-sr-only" for="recipe-percent-${i}">第 ${i + 1} 个组分的${unit[basis]}</label>
        <input id="recipe-percent-${i}" data-recipe-percent="${i}" type="number" inputmode="decimal" min="0" max="100" step="any" required value="${escapeHtml(percent)}">
        <span class="recipe-row-actions"><button type="button" data-recipe-fill="${i}" class="text-button" aria-label="用第 ${i + 1} 个组分补足到 100%" title="100% 减去其他组分">补余量</button>
          <button type="button" id="recipe-remove-${i}" data-recipe-remove="${i}" class="btn btn-secondary btn-sm recipe-remove" title="移除此组分" aria-label="移除第 ${i + 1} 个组分"${components.length <= 2 ? ' disabled' : ''}>×</button></span>
      </div>`;
    }).join('');
    fixedChoices(used);
    sweepChoices(vary, balance);
    updateTotal();
  }

  function invalid(field, message) { throw Object.assign(new Error(message), { field }); }
  function readGrams(field, label) {
    const grams = Number(el(field).value);
    if (!massInRange(grams)) invalid(field, `${label}应在 0.000001 至 1000000 g 之间。`);
    return grams;
  }
  // Canonical decimal digits × 10^power for a positive literal. JSON must not silently change the entered proportions.
  function decimalTerm(value) {
    const [mantissa, exp = '0'] = String(value).toLowerCase().split('e'), [whole, fraction = ''] = mantissa.split('.');
    const raw = (whole + fraction).replace(/^0+/, ''), digits = raw.replace(/0+$/, '');
    return { digits, power: Number(exp) - fraction.length + raw.length - digits.length };
  }
  function readDefinition(field, label) {
    const raw = el(field).value.trim(), fail = message => invalid(field, `${label}：${message}`);
    if (!raw) fail('请填写化学式或质量比。');
    if (raw.length > 256) fail('组成不能超过 256 个字符。');
    if (!ratioSyntax(raw)) return { basis: 'formula', formula: raw }; // The service alone interprets atomic counts.

    const syntax = () => fail('质量比请写 Ga:In=3:1 或 Ga:3, In:1。');
    const text = raw.replace(/：/g, ':').replace(/＝/g, '=');
    let pairs;
    if (text.includes('=')) {
      const sides = text.split('=');
      if (sides.length !== 2) syntax();
      const [symbols, values] = sides.map(s => s.split(/[:/／]/));
      if (symbols.length !== values.length) fail('元素和质量份数须一一对应，如 Ga:In=3:1。');
      pairs = symbols.map((symbol, i) => [symbol, values[i]]);
    } else pairs = text.split(/[,，、;；]/).map(entry => entry.split(':'));
    if (pairs.length < 2 || pairs.length > 6) fail('质量比须包含 2 至 6 种不同元素。');
    const seen = new Set();
    const parts = pairs.map(pair => {
      if (pair.length !== 2) syntax();
      const [element, number] = pair.map(s => s.trim());
      if (!/^[A-Z][a-z]?$/.test(element)) syntax();
      if (!options.elements.includes(element)) fail(`元素 ${element} 不在可用元素中。`);
      if (seen.has(element)) fail(`元素 ${element} 重复。`);
      const ratio = Number(number);
      if (!/^(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(number) || !Number.isFinite(ratio) || ratio <= 0) {
        fail(`${element} 的质量份数必须是大于 0 的有限数值，不带单位。`);
      }
      const typed = decimalTerm(number), sent = decimalTerm(ratio);
      if (typed.digits !== sent.digits || typed.power !== sent.power) {
        fail(`${element} 的质量份数超出输入精度，请同比缩放各项或减少有效位数。`);
      }
      seen.add(element);
      return { element, ratio };
    });
    return { basis: 'mass_ratio', components: parts };
  }
  function stockConstraint(parts) {
    const stock = readDefinition('stock-definition', '母体组成');
    if (parts && stock.components) {
      const missing = stock.components.find(s => !parts.some(p => p.element === s.element));
      if (missing) invalid('stock-definition', `目标配比中缺少母体元素 ${missing.element}。`);
    }
    const policy = quickStock() ? 'minimum' : el('stock-policy').value;
    if (!['minimum', 'outside'].includes(policy)) invalid('stock-policy', '请选择补料规则。');
    return { fixed_stock: { ...stock, policy, mass_g: readGrams('stock-mass', '每份母体质量') } };
  }
  function massConstraint(parts) {
    if (stockMode()) return stockConstraint(parts);
    if (!fixedMode()) return { sample_mass_g: readGrams('mass', '每份总质量') };
    const element = el('fixed-element').value, i = parts.findIndex(c => c.element === element);
    if (i < 0) invalid('fixed-element', '请选择当前配方中的固定元素。');
    if (parts[i].percent === 0) invalid(`percent-${i}`, `固定元素 ${element} 的基准含量必须大于 0。`);
    return { fixed_component: { element, mass_g: readGrams('fixed-mass', '每份固定元素质量') } };
  }
  function payload(withSweep) {
    // Leaving the target empty reuses the stock's definition, including its basis. Never guess percentages.
    if (withSweep && quickStock()) {
      const {fixed_stock} = stockConstraint();
      const target = el('target-definition').value.trim() ? readDefinition('target-definition', '目标组成') : fixed_stock;
      const shorthand = target.basis === 'formula' ? { basis: 'at', target_formula: target.formula }
        : { basis: 'wt', target_mass_ratio: target.components };
      return { ...shorthand, fixed_stock, sweep: null };
    }
    const parts = components.map(({element, percent}, i) => {
      if (!options.elements.includes(element)) invalid(`element-${i}`, `请选择第 ${i + 1} 个组分的可用元素。`);
      if (components.slice(0, i).some(c => c.element === element)) invalid(`element-${i}`, '各组分不能重复使用同一元素。');
      const n = Number(percent);
      if (percent === '' || !Number.isFinite(n) || n < 0 || n > 100) invalid(`percent-${i}`, `请填写 ${element} 的${unit[basis]}，范围为 0–100。`);
      return { element, percent: n };
    });
    // Unit conversion needs only the composition; it must work before a mass is entered.
    const target = withSweep ? massConstraint(parts) : {sample_mass_g: 1};
    if (!near100(parts.reduce((sum, c) => sum + c.percent, 0))) invalid('percent-0', `组分必须合计 100 ${basis}%，请调整基准。`);
    let sweep = null;
    if (withSweep && el('sweep').checked) {
      const vary = el('vary').value, balance = el('balance').value;
      const step = Number(el('step').value), each_side = Number(el('each-side').value);
      if (!vary || !balance || vary === balance) invalid('balance', '变化元素和补偿元素必须不同。');
      if (!Number.isFinite(step) || step < 1e-6 || step > 100) invalid('step', '步长应在 0.000001 至 100 个百分点之间。');
      if (!Number.isInteger(each_side) || each_side < 1 || each_side > 5) invalid('each-side', '每侧份数必须是 1–5 的整数。');
      sweep = { vary, balance, step, each_side };
    }
    return { basis, ...target, components: parts, sweep };
  }
  const check = ok => { if (!ok) throw new Error('服务返回的称量单不完整或与请求不符。'); };
  // Relative tolerance in grams: a nonzero trace mass must not be mistaken for zero.
  const sameMass = (a, b) => Number.isFinite(a) && Number.isFinite(b) && Math.abs(a - b) <= 1e-12 * Math.max(a, b);
  // Stock outputs round decimal inputs only once. Account for half a binary64 quantum
  // in a subnormal input and rounding of the product, but never erase a positive trace.
  function sameScaled(actual, input, scale) {
    const expected = input * scale;
    return Number.isFinite(scale) && scale > 0 && Number.isFinite(actual) && actual >= 0 && (actual > 0) === (input > 0) && (sameMass(actual, expected) ||
      Math.abs(actual - expected) <= Number.MIN_VALUE * (1 + scale / 2));
  }
  const sumOf = values => values.reduce((a, b) => a + b, 0);
  const formulaKey = text => text.trim().replace(/（/g, '(').replace(/）/g, ')')
    .replace(/[₀-₉]/g, d => String(d.charCodeAt(0) - 0x2080));

  function checkStock(plan, spec) {
    const stock = plan.fixed_stock;
    if (!spec) { check(stock === undefined); return; }
    check(stock?.basis === spec.basis && stock.policy === spec.policy && stock.mass_g === spec.mass_g);
    const fractions = stock.wt_fractions;
    check(fractions && typeof fractions === 'object' && !Array.isArray(fractions));
    const entries = Object.entries(fractions);
    check(entries.length >= 2 && entries.every(([e, f]) => plan.elements.includes(e) && Number.isFinite(f) && f > 0 && f <= 1));
    check(sameMass(sumOf(Object.values(fractions)), 1));
    if (spec.basis === 'formula') {
      // Trust the service's formula parser, but not a response to a different formula.
      check(!('components' in stock) && typeof stock.formula === 'string' && formulaKey(stock.formula) === formulaKey(spec.formula));
    } else {
      check(spec.basis === 'mass_ratio' && !('formula' in stock) && sameRatios(spec.components, stock.components));
      check(entries.length === spec.components.length && RecipeSheet.ratiosMatch(spec.components, fractions));
    }
  }

  function sameRatios(a, b) {
    return Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((p, i) =>
      p.element === b[i]?.element && p.ratio === b[i].ratio);
  }

  // Match the declared decimal proportions, not rounded wt.%: a real trace addition may be below one ulp of total mass.
  function proportionalRatios(a, b) {
    if (!a || a.length !== b.length) return false;
    const units = parts => {
      const terms = parts.map(({element, ratio}) => ({element, ...decimalTerm(ratio)}));
      const lowest = Math.min(...terms.map(t => t.power));
      return new Map(terms.map(t => [t.element, BigInt(t.digits) * 10n ** BigInt(t.power - lowest)]));
    };
    const x = units(a), y = units(b), ref = a[0].element;
    return y.has(ref) && a.every(({element: e}) => y.has(e) && x.get(e) * y.get(ref) === y.get(e) * x.get(ref));
  }

  function checkStockRow(plan, row) {
    const stock = plan.fixed_stock, parts = row.components, byWeight = plan.basis === 'wt';
    const amounts = parts.map(c => byWeight ? c.wt_pct / plan.molar_masses_g_mol[c.element] : c.at_pct * plan.molar_masses_g_mol[c.element]);
    const total = sumOf(amounts);
    for (const [i, c] of parts.entries()) {
      const fraction = stock.wt_fractions[c.element] ?? 0;
      const pct = byWeight ? c.wt_pct : c.at_pct, molar = plan.molar_masses_g_mol[c.element];
      check(sameScaled(byWeight ? c.at_pct : c.wt_pct, pct, (byWeight ? 100 / molar : 100 * molar) / total));
      // Scale the input percentage, not a possibly underflowed mass fraction.
      check(sameScaled(c.mass_g, pct, byWeight ? row.sample_mass_g / 100 : row.sample_mass_g * molar / total));
      check(Number.isFinite(c.add_g) && c.add_g >= 0 && c.stock_g >= 0 && sameMass(c.stock_g, stock.mass_g * fraction));
      check(c.mass_g >= c.stock_g && sameMass(c.mass_g, c.stock_g + c.add_g) && (!fraction || c.stock_g > 0 && c.wt_pct > 0));
      if (fraction && stock.policy === 'outside') check(c.add_g === 0);
    }
    check(sameMass(sumOf(parts.map(c => c.stock_g)), stock.mass_g));
    check(row.sample_mass_g >= stock.mass_g && sameMass(stock.mass_g + sumOf(parts.map(c => c.add_g)), row.sample_mass_g));
    // A minimum-makeup solution exhausts at least one stock element without adding more of it.
    check(parts.some(c => c.stock_g > 0 && c.add_g === 0));
  }

  function checkStockGradient(plan) {
    const {sweep, basis, fixed_stock: stock} = plan, base = plan.rows.find(r => !r.offset).components;
    const rows = new Map(plan.rows.map(r => [r.offset, r]));
    let massSkips = 0;
    for (let offset = -sweep.each_side; offset <= sweep.each_side; ++offset) {
      if (!offset) continue;
      const delta = offset * sweep.step;
      // Start from the service's sum-corrected baseline. Snap only machine roundoff at endpoints.
      const pcts = base.map(c => {
        const p = c[`${basis}_pct`], d = c.element === sweep.vary ? delta : c.element === sweep.balance ? -delta : 0;
        if (!d) return p;
        const next = p + d;
        if (Math.abs(next) <= Number.EPSILON * Math.max(p, Math.abs(d))) return 0;
        return Math.abs(next - 100) <= Number.EPSILON * 100 ? 100 : next;
      });
      const row = rows.get(offset);
      if (pcts.some(p => p < 0 || p > 100)) { check(!row); continue; }
      if (row) { check(pcts.every((p, i) => sameMass(p, row.components[i][`${basis}_pct`]))); continue; }
      ++massSkips;
      // An in-range omission needs a physical reason. Each stock constituent sets a lower
      // bound on final mass; outside-only requires all those bounds to coincide.
      const weights = pcts.map((p, i) => basis === 'wt' ? p : p * plan.molar_masses_g_mol[base[i].element]);
      const total = sumOf(weights), bounds = base.flatMap((c, i) => c.stock_g ? [c.stock_g / (weights[i] / total)] : []);
      const needed = Math.max(...bounds);
      // At the cap or at floating-point precision limits the service adjudicates feasibility.
      const cap = needed >= 1e6 * (1 - 8 * Number.EPSILON);
      const minNormal = 2 ** -1022;
      const precisionEdge = pcts.some((p, i) => p > 0 && (p < 100 * minNormal * plan.molar_masses_g_mol[base[i].element] ||
        needed * (weights[i] / total) < minNormal));
      const mismatch = stock.policy === 'outside' && bounds.some(m => needed - m > 4 * Number.EPSILON * needed);
      check(cap || precisionEdge || mismatch);
    }
    check(massSkips === plan.skipped_mass);
  }

  function checkPlan(plan, request, original, supported = options?.elements) {
    const {basis, target_formula, target_mass_ratio, sweep, fixed_component: fixed, fixed_stock: stock, model_key} = request;
    const sides = sweep?.each_side ?? 0;
    check(plan?.basis === basis && plan.sample_mass_g === (request.sample_mass_g ?? null));
    check(target_formula ? typeof plan.target_formula === 'string' && formulaKey(plan.target_formula) === formulaKey(target_formula)
      : plan.target_formula === undefined);
    check(target_mass_ratio ? sameRatios(target_mass_ratio, plan.target_mass_ratio) : plan.target_mass_ratio === undefined);
    let parts = request.components;
    if (target_formula || target_mass_ratio) {
      // The service converts both forms to an elemental target; use that same target for the rest of the checks.
      const base = Array.isArray(plan.rows) && plan.rows.find(r => r?.offset === 0);
      check(Array.isArray(base?.components) && base.components.length >= 2 && base.components.length <= 6);
      check(base.components.every(c => /^[A-Z][a-z]?$/.test(c?.element) && (!supported || supported.includes(c.element)) && c[`${basis}_pct`] > 0));
      parts = base.components.map(c => ({ element: c.element, percent: c[`${basis}_pct`] }));
      check(new Set(parts.map(p => p.element)).size === parts.length);
      if (target_mass_ratio) {
        check(parts.length === target_mass_ratio.length && parts.every((p, i) => p.element === target_mass_ratio[i].element));
        check(RecipeSheet.ratiosMatch(target_mass_ratio, Object.fromEntries(parts.map(p => [p.element, p.percent])), 100));
      }
      if ((target_formula && stock?.basis === 'formula' && formulaKey(target_formula) === formulaKey(stock.formula)) ||
          (stock?.basis === 'mass_ratio' && proportionalRatios(target_mass_ratio, stock.components))) {
        check(base.sample_mass_g === stock.mass_g && base.components.every(c => c.add_g === 0));
      }
    }
    check(fixed ? plan.fixed_component?.element === fixed.element && plan.fixed_component.mass_g === fixed.mass_g : plan.fixed_component === null);
    check(sweep ? ['vary', 'balance', 'step', 'each_side'].every(k => plan.sweep?.[k] === sweep[k]) : plan.sweep === null);
    check(model_key ? plan.model?.key === model_key && typeof plan.model.name === 'string' && plan.model.name.trim() : plan.model === null);
    check(Array.isArray(plan.elements) && plan.elements.length === parts.length && parts.every((p, i) => p.element === plan.elements[i]));
    check(plan.elements.every(e => Number.isFinite(plan.molar_masses_g_mol?.[e]) && plan.molar_masses_g_mol[e] > 0));
    checkStock(plan, stock);
    check(Array.isArray(plan.rows) && plan.rows.some(r => r?.offset === 0) &&
      Number.isInteger(plan.skipped) && plan.skipped >= 0 && plan.skipped + plan.rows.length === 2 * sides + 1 &&
      Number.isInteger(plan.skipped_mass) && plan.skipped_mass >= 0 && plan.skipped_mass <= (fixed || stock ? plan.skipped : 0));
    let previous = -sides - 1;
    for (const r of plan.rows) {
      check(Number.isInteger(r?.offset) && r.offset > previous && r.offset <= sides && r.delta_pct === r.offset * (sweep?.step ?? 0));
      previous = r.offset;
      check(massInRange(r.sample_mass_g) && (stock || fixed || r.sample_mass_g === request.sample_mass_g));
      check(model_key ? Number.isFinite(r.predicted_tc_k) && r.predicted_tc_k >= 0 : r.predicted_tc_k === null);
      check(Array.isArray(r.components) && r.components.length === parts.length);
      let wt = 0, at = 0, grams = 0;
      for (const [i, c] of r.components.entries()) {
        const {element, percent} = parts[i];
        check(c?.element === element && [c.wt_pct, c.at_pct].every(n => Number.isFinite(n) && n >= 0 && n <= 100));
        // The service may absorb up to 1e-6 percentage points of input-sum roundoff.
        const shift = element === sweep?.vary ? r.delta_pct : element === sweep?.balance ? -r.delta_pct : 0;
        check(Math.abs(c[`${basis}_pct`] - (percent + shift)) <= 1e-6 + 1e-12);
        if (!stock) {
          // Match the service's multiplication order so representable trace grams aren't lost.
          const gramsAtPct = fixed ? r.sample_mass_g * c.wt_pct / 100 : r.sample_mass_g * (c.wt_pct / 100);
          check(c.mass_g >= 0 && sameMass(c.mass_g, gramsAtPct) && !('stock_g' in c) && !('add_g' in c));
          if (element === fixed?.element) check(c.mass_g === fixed.mass_g); // This input is echoed, not derived.
        }
        wt += c.wt_pct; at += c.at_pct; grams += c.mass_g;
      }
      check(near100(wt) && near100(at) && sameMass(grams, r.sample_mass_g));
      if (stock) checkStockRow(plan, r);
    }
    if (stock && sweep) checkStockGradient(plan);
    // Prediction may add Tc, but must never replace the weights or renumber the selected specimens.
    const weights = stock ? ['wt_pct', 'at_pct', 'mass_g', 'stock_g', 'add_g'] : ['wt_pct', 'at_pct', 'mass_g'];
    if (original && (plan.skipped_mass !== original.skipped_mass || plan.rows.length !== original.rows.length ||
        plan.elements.some(e => plan.molar_masses_g_mol[e] !== original.molar_masses_g_mol[e] ||
          plan.fixed_stock?.wt_fractions[e] !== original.fixed_stock?.wt_fractions[e]) ||
        !plan.rows.every((r, i) => {
          const old = original.rows[i];
          return r.offset === old.offset && r.sample_mass_g === old.sample_mass_g && r.components.every((c, j) =>
            weights.every(k => c[k] === old.components[j][k]));
        }))) throw new Error('预测返回的配方或称量与原单不一致。');
  }

  const ratioName = parts => `${RecipeSheet.ratioText(parts)}（质量比）`;
  const stockName = stock => stock.basis === 'formula' ? stock.formula : ratioName(stock.components);
  const quickTargetName = plan => plan?.target_formula || (plan?.target_mass_ratio ? ratioName(plan.target_mass_ratio) : '');
  function selection() {
    const plan = sheet.prediction || sheet.base, stock = plan.fixed_stock;
    const rows = plan.rows.filter(r => sheet.selected.has(r.offset));
    const masses = new Map(plan.elements.map(s => [s, 0]));
    for (const row of rows) for (const c of row.components) masses.set(c.element, masses.get(c.element) + (stock ? c.add_g : c.mass_g));
    const total = rows.reduce((sum, r) => sum + r.sample_mass_g, 0);
    const reviewed = sheet.reviews.size ? ` · 含 ${rows.filter(r => sheet.reviews.has(r.offset)).length} 份实称记录` : '';
    el('selection').textContent = `已选 ${rows.length} / ${plan.rows.length} 份 · 共 ${fmt(total)} g${reviewed}`;
    const pure = [...masses].filter(([, g]) => !stock || g > 0).map(([s, g]) => `${s} ${fmt(g)} g`).join(' · ');
    if (!rows.length) el('totals').textContent = '请勾选需要配制的份数。';
    else if (stock) el('totals').textContent = `固定原料（${stockName(stock)}）：共 ${fmt(rows.length * stock.mass_g)} g（${rows.length} 份 × ${stock.mass_g} g） · ${pure ? `另称纯元素：${pure}` : '无需另称纯元素'}`;
    else el('totals').textContent = pure;
    el('select-all').checked = rows.length === plan.rows.length;
    el('select-all').indeterminate = rows.length > 0 && rows.length < plan.rows.length;
    controls();
  }
  function renderSheet() {
    WeighReview.park(); // The same live editor travels with its row, including uncommitted keyboard input.
    WeighReview.setSheet(sheet);
    RecipeWorkflow.setSheet(sheet);
    const plan = sheet && (sheet.prediction || sheet.base);
    if (referencedPlan !== plan && typeof RecipeReference !== 'undefined') {
      referencedPlan = plan;
      RecipeReference.setPlan(plan);
    }
    el('result').hidden = !plan;
    el('jump').hidden = !plan;
    if (!plan) {
      el('table').innerHTML = '';
      for (const name of ['count', 'summary', 'skipped', 'selection', 'totals']) el(name).textContent = '';
      el('skipped').hidden = true;
      controls();
      return;
    }
    const {sweep, fixed_component: fixed, fixed_stock: stock} = plan;
    const target = stock ? `每份固定母体 ${stock.mass_g} g` : fixed ? `每份固定 ${fixed.element} ${fmt(fixed.mass_g)} g` : `每份 ${fmt(plan.sample_mass_g)} g`;
    el('count').textContent = `${plan.rows.length} 份 · ${target}`;
    const material = stock ? ` · 母体：${stockName(stock)} · ${stock.policy === 'outside' ? '只补母体以外的元素' : '最少补料'}` : '';
    const goal = quickTargetName(plan);
    let description;
    if (goal) {
      const feed = stockName(stock), additions = plan.rows[0].components.some(c => c.add_g > 0);
      description = `母体 ${feed}${goal === feed ? '' : ` → 目标 ${goal}`} · ${additions ? '最少补料' : '无需补料'}`;
    } else description = `${plan.basis}% 基准${sweep ? ` · ${sweep.vary} 每步 ${fmt(sweep.step)} 个百分点，${sweep.balance} 反向补偿` : ' · 无梯度'}${material}`;
    el('summary').textContent = description + (plan.model ? ` · 预测模型：${plan.model.name}` : '');
    const reasons = [], rangeCount = plan.skipped - plan.skipped_mass;
    if (rangeCount) reasons.push(`${rangeCount} 份超出比例范围`);
    if (plan.skipped_mass) {
      const why = stock ? `无法按固定原料配制（原料元素目标占比为 0、${stock.policy === 'outside' ? '原料内比例不符、' : ''}总质量超限或补料低于计算精度）`
        : `的 ${fixed.element} 含量为 0 或总质量超过 1000000 g`;
      reasons.push(`${plan.skipped_mass} 份${why}`);
    }
    el('skipped').hidden = !plan.skipped;
    el('skipped').textContent = plan.skipped ? `已跳过 ${plan.skipped} 份梯度：${reasons.join('；')}。` : '';
    const baseTc = plan.rows.find(r => r.offset === 0).predicted_tc_k;
    const groups = plan.rows.map((r, i) => {
      const code = RecipeSheet.sampleCode(i), span = r.components.length;
      const delta = r.offset === 0 ? '基准' : `${escapeHtml(sweep.vary)} ${signed(r.delta_pct)} 点`;
      const tc = r.predicted_tc_k;
      const total = fixed || stock ? `<small>总质量：${fmt(r.sample_mass_g)} g</small>` : '';
      const dose = stock ? `<small class="recipe-stock-dose">称原料：${stock.mass_g} g（一次）</small>` : '';
      const reading = !plan.model ? '' : `<small>预测 Tc：${fmt(tc)} K</small><small>ΔTc：${signed(tc - baseTc)} K</small>`;
      const portion = `<td rowspan="${span}" class="recipe-check"><label><input id="recipe-pick-${r.offset}" type="checkbox" data-recipe-offset="${r.offset}" aria-label="选择 ${code} ${delta}"${sheet.selected.has(r.offset) ? ' checked' : ''}></label></td>
        <th scope="rowgroup" rowspan="${span}" class="recipe-portion">${code}<small>${delta}</small>${dose}${total}${reading}</th>`;
      const task = `<tr><td colspan="${stock ? 7 : 6}" class="recipe-task-cell"><div id="recipe-task-${r.offset}"></div><p class="recipe-precision" id="recipe-precision-${r.offset}" hidden></p><div id="recipe-review-slot-${r.offset}"></div></td></tr>`;
      return `<tbody${r.offset === 0 ? ' class="recipe-baseline"' : ''}>${r.components.map((c, j) => `<tr>${j === 0 ? portion : ''}<th scope="row">${escapeHtml(c.element)}</th><td>${fmt(c.wt_pct)}</td><td>${fmt(c.at_pct)}</td><td>${fmt(c.mass_g)}</td>${stock ? `<td>${fmt(c.add_g)}</td>` : ''}</tr>`).join('')}${task}</tbody>`;
    });
    const caption = stock ? '每份只称一次固定原料，再按末列补加纯元素。最终元素量仅供核对，不是另称克数。' : '各份相对基准的变化（百分点）、质量百分比、原子百分比和各元素称量克数';
    const grams = stock ? '<th scope="col">最终元素量（g）</th><th scope="col">另称纯元素（g）</th>' : '<th scope="col">称量（g）</th>';
    el('table').innerHTML = `<caption class="${stock ? 'recipe-stock-caption' : 'recipe-sr-only'}">${caption}</caption><thead><tr><th scope="col" class="recipe-check"><label><input type="checkbox" id="recipe-select-all" aria-label="全选或取消选择所有份"></label></th><th scope="col" class="recipe-portion">样号 / 变化</th><th scope="col">元素</th><th scope="col">wt%</th><th scope="col">at%</th>${grams}</tr></thead>${groups.join('')}`;
    RecipeWorkflow.renderRows(); WeighReview.dock(); selection();
  }
  function changed(message = '配方草稿未保存，请重新生成称量单。') {
    const hadReviews = WeighReview.hasWork();
    ++jobId; busy = ''; sheet = null; edited = true; autoWeigh = false;
    note('status', message + (hadReviews ? ' 上一单的实称与曲线记录已清空。' : ''));
    note('prediction-status', '');
    renderSheet();
  }
  function targetChanged(message) {
    manualTargetEdited = true;
    changed(message);
  }
  function toggleManualTarget() {
    const manual = el('manual-target').checked;
    if (WeighReview.hasWork() && !mayDiscardReviews()) {
      el('manual-target').checked = !manual;
      return;
    }
    const plan = sheet?.base, goal = manual && quickTargetName(plan);
    let hint = manual ? '请填写最终目标的百分比；梯度可选。' : '目标可填化学式或质量比，留空时不补料。';
    if (goal && !manualTargetEdited) {
      const base = plan.rows.find(r => r.offset === 0);
      basis = el('basis').value = plan.basis; source = null;
      components = base.components.map(c => ({ element: c.element, percent: c[`${basis}_pct`] }));
      showSource(goal, `已将目标组成换算为${unit[basis]}。`);
      el('sweep').checked = false; renderComponents(); // Keep the manual policy; quick requests always use minimum.
      hint = `已填入 ${goal} 的${unit[basis]}，可调整目标或开启梯度。`;
    } else if (manual && manualTargetEdited) hint = '已恢复原来的百分比草稿与梯度设置。';
    showMassFields(); changed(hint);
  }
  function discardPrediction(message) {
    if (busy === 'predict') { ++jobId; busy = ''; }
    if (sheet) sheet.prediction = null;
    note('prediction-status', message);
    renderSheet();
  }

  async function run(kind, nextBasis, focusResult = false) {
    const predict = kind === 'predict', convert = kind === 'convert';
    if (!options || (predict && (!sheet || optionsState !== 'ready' || !el('model').value))) return;
    if (!predict && !mayDiscardReviews()) return;
    const id = ++jobId, status = predict ? 'prediction-status' : 'status';
    busy = kind; autoWeigh = false;
    if (predict) sheet.prediction = null;
    else { sheet = null; note('prediction-status', ''); }
    note(status, predict ? '正在用所选模型预测各份 Tc' : convert ? `正在换算为${unit[nextBasis]}` : '正在生成称量单');
    renderSheet();
    try {
      const request = predict ? { ...sheet.request, model_key: el('model').value } : payload(!convert);
      const data = await fetchJson('/api/recipes/plan', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(request), timeout: predict ? 120000 : 30000 });
      if (id !== jobId) return; // Inputs or model changed while the service was working.
      checkPlan(data, request, predict ? sheet.base : null);
      if (convert) {
        const base = data.rows.find(r => r.offset === 0);
        components = base.components.map(c => ({ element: c.element, percent: c[`${nextBasis}_pct`] }));
        basis = el('basis').value = nextBasis;
        el('sweep').checked = false; el('step').value = '';
        edited = manualTargetEdited = true;
        renderComponents();
        note(status, `已换算为${unit[basis]}。旧梯度已关闭，请按新基准生成称量单。`);
      } else if (predict) {
        sheet.prediction = data;
        note(status, '预测已完成。');
      } else {
        sheet = { request, source: request.target_formula || request.target_mass_ratio ? null : source, base: data, prediction: null,
          selected: new Set(data.rows.map(r => r.offset)), reviews: new Map(), curves: new Map() };
        note(status, focusResult ? '称量单已生成。' : '');
        if (focusResult && $('section-recipes').classList.contains('active')) el('sheet-heading').focus();
      }
    } catch (error) {
      if (id !== jobId) return;
      const hint = predict ? ' 已保留无预测的称量单。' : convert ? ` 输入仍为 ${basis}%。` : '';
      let {message, field} = error;
      if (!predict && stockMode() && !field && typeof message === 'string') {
        // An empty quick target inherits the stock, so point to the field that was actually entered.
        message = message.replace('固定原料化学式', '母体化学式');
        if (quickStock() && !el('target-definition').value.trim()) message = message.replace(/目标(化学式|质量比)/, '母体$1');
        if (/母体(化学式|质量比)|固定原料质量比/.test(message)) field = 'stock-definition';
        else if (quickStock() && /目标(化学式|质量比)/.test(message)) field = 'target-definition';
      }
      note(status, `${message}${hint}`, true);
      if (field) el(field)?.focus();
    } finally {
      if (id === jobId) { busy = ''; renderSheet(); }
    }
  }

  function showSource(title, reference, preset = '') {
    for (const name of ['ga-in', 'ga-in-sn']) el(`example-${name}`).setAttribute('aria-pressed', String(name === preset));
    el('source').textContent = preset ? '' : `起点：${title}`;
    el('source-detail').textContent = reference;
  }
  function replace(parts, nextBasis, origin, title, reference, sweep, {stock = null, preset = ''} = {}) {
    changed('');
    components = parts; basis = el('basis').value = nextBasis; source = origin;
    showSource(title, reference, preset);
    el('mass-mode').value = stock ? 'stock' : 'total'; el('mass').value = '10';
    el('fixed-element').value = el('fixed-mass').value = '';
    el('stock-policy').value = 'minimum'; el('stock-mass').value = stock?.mass_g ?? '';
    el('stock-definition').value = stock?.definition ?? ''; el('target-definition').value = stock?.target ?? '';
    el('manual-target').checked = false; manualTargetEdited = origin !== null;
    showMassFields();
    el('step').value = '2'; el('each-side').value = '1'; el('sweep').checked = sweep;
    edited = false; autoWeigh = true;
    renderComponents(parts[1].element, parts[0].element);
    controls();
  }
  const mayDiscardReviews = () => !WeighReview.hasWork() || confirm('此操作会清空当前称量单、实称、曲线及未记入的输入。如需保留，请取消，先记入本份并保存整批文件。确定继续？');
  const mayReplace = () => WeighReview.hasWork() ? mayDiscardReviews() : !edited || confirm('当前配方草稿已经编辑。确定用新起点替换草稿和称量单吗？');
  function preset(paper) {
    if (!mayReplace()) return;
    const parts = paper ? [['Ga', 67], ['In', 20.5], ['Sn', 12.5]] : [['Ga', 75], ['In', 25]];
    const reference = paper ? '研究配比 Ga / In / Sn = 67 / 20.5 / 12.5 wt%（JMaterSci_2025_60/data/inputs/alloy_prediction.csv 第 2 行）。' : 'Ga / In = 75 / 25 wt%，每份 10 g。此配比为称量算例。';
    replace(parts.map(([element, percent]) => ({ element, percent })), 'wt', paper ? 'paper-ga-in-sn' : null,
      paper ? 'Ga–In–Sn 研究配比' : 'Ga–In 算例', reference, true, {preset: paper ? 'ga-in-sn' : 'ga-in'});
    if (options) return run('weigh');
  }
  function stockExample() {
    if (el('stock-example').disabled || !mayReplace()) return;
    replace([{element: 'Ga', percent: 60}, {element: 'In', percent: 20}, {element: 'Sn', percent: 20}],
      'wt', null, 'Ga–In 母体补 Sn 算例',
      '每份使用 8 g 的 Ga:In=3:1 母体，另加 2 g 纯 Sn，得到 10 g Ga:In:Sn=60:20:20 的目标配方（均为质量比）。',
      false, {stock: {mass_g: 8, definition: 'Ga:In=3:1', target: 'Ga:In:Sn=60:20:20'}});
    if (options) return run('weigh');
  }
  function fromSample(sample) {
    const parts = sample?.composition;
    if (!Array.isArray(parts) || parts.length < 2 || parts.length > 6) {
      toast('配方设计支持 2–6 种元素，此记录不能作为基准；原草稿未变。', 'error'); return false;
    }
    if (!Number.isSafeInteger(sample.row) || sample.row < 2 || parts.some(c => !/^[A-Z][a-z]?$/.test(c?.element) || !Number.isFinite(c.fraction) || c.fraction <= 0 || c.fraction > 1) ||
        new Set(parts.map(c => c.element)).size !== parts.length || !near100(parts.reduce((sum, c) => sum + 100 * c.fraction, 0))) {
      toast('记录缺少有效的 CSV 行号或原子分数，未替换草稿。', 'error'); return false;
    }
    if (options && parts.some(c => !options.elements.includes(c.element))) {
      toast('记录含当前服务不支持的称量元素，未替换草稿。', 'error'); return false;
    }
    init();
    if (!mayReplace()) return false;
    replace(parts.map(c => ({ element: c.element, percent: 100 * c.fraction })), 'at', sample.row,
      `样本馆第 ${sample.row} 行 · ${sample.formula}`, `基准取自 data/superconductors.csv 第 ${sample.row} 行的原子分数。`, false);
    switchTab('recipes');
    el('source').focus();
    return true;
  }

  // Resume only the archived nominal request and recorded work, never a model or an in-flight job.
  function restoreBatch(next) {
    const q = next.request, stock = q.fixed_stock, fixed = q.fixed_component;
    ++jobId; busy = ''; autoWeigh = false; edited = false;
    sheet = next; source = next.source; basis = el('basis').value = q.basis;
    const baseline = next.base.rows.find(r => r.offset === 0);
    components = q.components ? q.components.map(c => ({...c})) : baseline.components.map(c => ({element: c.element, percent: c[`${basis}_pct`]}));
    const definition = s => s.basis === 'formula' ? s.formula : RecipeSheet.ratioText(s.components);
    el('mass-mode').value = stock ? 'stock' : fixed ? 'component' : 'total';
    el('mass').value = q.sample_mass_g ?? '10'; el('fixed-mass').value = fixed?.mass_g ?? '';
    el('stock-mass').value = stock?.mass_g ?? ''; el('stock-definition').value = stock ? definition(stock) : '';
    el('stock-policy').value = stock?.policy ?? 'minimum';
    el('target-definition').value = q.target_formula ?? (q.target_mass_ratio ? RecipeSheet.ratioText(q.target_mass_ratio) : '');
    el('manual-target').checked = Boolean(stock && q.components); manualTargetEdited = Boolean(q.components);
    el('sweep').checked = Boolean(q.sweep); el('step').value = q.sweep?.step ?? '2'; el('each-side').value = q.sweep?.each_side ?? '1';
    const origin = Number.isInteger(source) ? `样本馆第 ${source} 行` : source === 'paper-ga-in-sn' ? 'Ga–In–Sn 研究配比' : '本地批次';
    showSource(origin, '配比和质量条件来自已打开的批次文件。');
    showMassFields(); renderComponents(q.sweep?.vary, q.sweep?.balance);
    el('fixed-element').value = fixed?.element ?? '';
    note('status', '已恢复称量单，可从样品行继续操作。'); note('prediction-status', '');
    renderSheet();
  }

  async function open() {
    init();
    const id = ++optionsId;
    optionsState = 'loading'; el('retry-options').hidden = true;
    note('options-status', '正在读取元素和本地模型'); controls();
    try {
      const next = await fetchJson('/api/recipes/options');
      if (id !== optionsId) return;
      if (!Array.isArray(next.elements) || next.elements.length < 2 || !Array.isArray(next.models)) throw new Error('称量选项不完整。');
      const elementsChanged = options?.elements.join() !== next.elements.join();
      const old = options?.models.find(m => m.key === el('model').value);
      const model = next.models.find(m => m.key === old?.key) || next.models[0];
      options = next; optionsState = 'ready';
      el('model').innerHTML = next.models.length ? next.models.map(m => option(m.key, m.name)).join('') : option('', '暂无本地模型');
      el('model').value = model?.key || '';
      el('no-model').hidden = Boolean(model);
      if (elementsChanged) {
        renderComponents();
        // In quick mode only the resolved target matters; the hidden percentage draft may be unrelated.
        const symbols = quickStock() ? (sheet?.base.elements ?? []) : components.map(c => c.element);
        if (symbols.some(e => e && !next.elements.includes(e))) {
          if (WeighReview.hasWork() || RecipeWorkflow.hasFile()) note('status', '有元素不在新的称量选项中；已保留原称量单和实称复核，请先保存批次再修改。');
          else changed('有元素不在当前称量选项中，请重新选择。');
        }
      }
      if (old && (old.key !== model?.key || old.name !== model?.name)) discardPrediction('模型选项已更改；称量不依赖模型。');
      note('options-status', next.model_warning || '', Boolean(next.model_warning));
      el('retry-options').hidden = !next.model_warning;
      controls();
      if (autoWeigh) await run('weigh');
    } catch (error) {
      if (id !== optionsId) return;
      optionsState = 'error'; el('retry-options').hidden = false;
      note('options-status', `无法读取称量选项：${error.message} 草稿已保留。`, true);
      if (sheet?.prediction || busy === 'predict') discardPrediction('模型列表不可用，保留无预测称量单。');
      controls();
    }
  }

  function init() {
    if (initialized) return;
    initialized = true;
    WeighReview.init(offset => { RecipeWorkflow.changed(offset); selection(); }, RecipeWorkflow.fileStatus);
    RecipeWorkflow.init({checkPlan: (plan, request) => checkPlan(plan, request, null, null), restore: restoreBatch,
      mayOpen: () => !(WeighReview.isDirty() || RecipeWorkflow.hasChanges() || (edited && !RecipeWorkflow.hasFile())) ||
        confirm('打开批次会替换当前配方和未导出的修改。需要保留时请取消并先保存本批。确定打开？')});
    el('unlock').addEventListener('click', () => {
      if (!el('editor-fields').disabled || !mayDiscardReviews()) return;
      changed('已解锁基准配方，请修改后重新生成称量单。');
      el(quickStock() ? 'stock-definition' : 'basis').focus();
    });
    preset(false); // No network in init; even with models installed open() only requests weights.
    el('form').addEventListener('submit', e => { e.preventDefault(); if (!busy) return run('weigh', null, true); });
    el('jump').addEventListener('click', () => el('sheet-heading').focus());
    el('example-ga-in').addEventListener('click', () => preset(false));
    el('example-ga-in-sn').addEventListener('click', () => preset(true));
    el('retry-options').addEventListener('click', open);
    el('basis').addEventListener('change', e => {
      const dest = e.target.value;
      el('basis').value = basis; // Keep units and values paired until conversion succeeds.
      if (!quickStock() && dest !== basis) return run('convert', dest);
    });
    el('manual-target').addEventListener('change', toggleManualTarget);
    el('stock-example').addEventListener('click', stockExample);
    for (const name of ['mass-mode', 'stock-policy']) el(name).addEventListener('change', () => { showMassFields(); changed(); });
    el('fixed-element').addEventListener('change', () => changed());
    for (const name of ['stock-definition', 'target-definition']) el(name).addEventListener('input', () => { showDefinitionKinds(); changed(); });
    for (const name of ['mass', 'fixed-mass', 'stock-mass']) el(name).addEventListener('input', () => changed());
    for (const name of ['step', 'each-side']) el(name).addEventListener('input', () => targetChanged());
    for (const name of ['sweep', 'vary', 'balance']) el(name).addEventListener('change', () => { sweepChoices(); targetChanged(); });
    el('components').addEventListener('input', ({target}) => {
      const i = target.dataset.recipePercent;
      if (i !== undefined) { components[i].percent = target.value; updateTotal(); targetChanged(); }
    });
    el('components').addEventListener('change', ({target}) => {
      const i = target.dataset.recipeElement;
      if (i !== undefined) { components[i].element = target.value; targetChanged(); renderComponents(); el(`element-${i}`).focus(); }
    });
    el('add').addEventListener('click', () => {
      if (el('add').disabled) return;
      components.push({element: '', percent: ''}); renderComponents(); targetChanged(); el(`element-${components.length - 1}`).focus();
    });
    el('components').addEventListener('click', e => {
      const fill = e.target.closest('[data-recipe-fill]');
      if (fill) {
        const i = Number(fill.dataset.recipeFill);
        const rest = components.filter((_, j) => j !== i);
        if (!components[i].element || rest.some(c => !c.element || c.percent === '' || !Number.isFinite(Number(c.percent)) || Number(c.percent) < 0)) {
          return note('status', '请先选好元素并填写其他组分的非负含量。', true);
        }
        const remainder = 100 - rest.reduce((sum, c) => sum + Number(c.percent), 0);
        if (remainder < -1e-6) return note('status', '其他组分合计已超过 100%，无法补余量。', true);
        const value = fmt(Math.max(0, remainder), 14);
        components[i].percent = el(`percent-${i}`).value = value;
        updateTotal(); targetChanged(`已将 ${components[i].element} 补至 ${value} ${basis}%，请生成称量单。`);
        el(`percent-${i}`).focus(); return;
      }
      const btn = e.target.closest('[data-recipe-remove]');
      if (!btn || components.length <= 2) return;
      const i = Number(btn.dataset.recipeRemove);
      components.splice(i, 1); targetChanged(); renderComponents(); el(`element-${Math.min(i, components.length - 1)}`).focus();
    });
    el('model').addEventListener('change', () => discardPrediction('已更换模型，点击「预测各份 Tc」才会运行。'));
    el('predict').addEventListener('click', () => { if (!el('predict').disabled) return run('predict'); });
    el('table').addEventListener('change', ({target}) => {
      if (!sheet) return;
      if (target.id === 'recipe-select-all') {
        sheet.selected = new Set(target.checked ? sheet.base.rows.map(r => r.offset) : []);
        $$('[data-recipe-offset]', el('table')).forEach(cb => { cb.checked = target.checked; });
      } else if (target.dataset.recipeOffset !== undefined) {
        const offset = Number(target.dataset.recipeOffset);
        if (target.checked) sheet.selected.add(offset); else sheet.selected.delete(offset);
      } else return;
      RecipeWorkflow.selectionChanged(); selection();
    });
    el('export').addEventListener('click', () => {
      if (!sheet || el('export').disabled || !WeighReview.readyToExport(sheet.selected)) return;
      const plan = sheet.prediction || sheet.base;
      const offsets = plan.rows.filter(r => sheet.selected.has(r.offset)).map(r => r.offset);
      try {
        const csv = RecipeSheet.toCsv(plan, offsets, sheet.source, sheet.reviews, sheet.curves);
        downloadBlob(new Blob([csv], { type: 'text/csv;charset=utf-8' }), 'LMSC_recipe_sheet.csv');
      } catch (error) { toast(`无法导出称量单：${error.message}`, 'error'); }
    });
  }
  return { init, open, fromSample };
})();
