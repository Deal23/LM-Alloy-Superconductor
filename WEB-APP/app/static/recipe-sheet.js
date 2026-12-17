/* One specimen per CSV row. Numeric cells stay numeric; text uses the workspace CSV escaper. */
const RecipeSheet = (() => {
  const sampleCode = index => `S${String(index + 1).padStart(2, '0')}`;
  const nonnegative = n => Number.isFinite(n) && n >= 0;
  const close = (a, b) => nonnegative(a) && nonnegative(b) && Math.abs(a - b) <= 1e-12 * Math.max(a, b);

  // Keep the entered order and parts; this text can be pasted back into either composition field.
  const ratioText = parts => `${parts.map(p => p.element).join(':')}=${parts.map(p => p.ratio).join(':')}`;

  function ratiosMatch(parts, byElement, total = 1) {
    if (!Array.isArray(parts) || parts.length < 2 || parts.length > 6 || !byElement || typeof byElement !== 'object' ||
        Array.isArray(byElement) || !Number.isFinite(total) || total <= 0) return false;
    const scientific = (n, digits) => n.toExponential(digits).split('e').map(Number);
    const seen = new Set(), terms = [];
    for (const p of parts) {
      const e = p?.element;
      if (typeof e !== 'string' || !/^[A-Z][a-z]?$/.test(e) || seen.has(e) || !Number.isFinite(p.ratio) || p.ratio <= 0 ||
          !Object.hasOwn(byElement, e) || !Number.isFinite(byElement[e]) || byElement[e] <= 0) return false;
      seen.add(e); terms.push(scientific(p.ratio));
    }
    if (Object.entries(byElement).some(([e, n]) => !nonnegative(n) || n > total || (n > 0 && !seen.has(e)))) return false;
    // Sum the declared JSON decimal parts at a common exponent: even six MAX_VALUEs cannot overflow,
    // and comparable subnormal inputs retain their decimal ratio (as in the service).
    const peak = Math.max(...terms.map(([, power]) => power));
    const sum = terms.reduce((s, [m, power]) => s + Number(`${m}e${power - peak}`), 0);
    const [unit, order] = scientific(total);
    return terms.every(([m, power], i) => {
      // Compare in normal-sized units rather than rounding a tiny expected share to zero or one subnormal.
      const [got, exponent] = scientific(byElement[parts[i].element], 16);
      return close(Number(`${got}e${exponent - (power - peak + order)}`), m / sum * unit);
    });
  }

  // Use the frozen mass fractions, never the raw mass parts, formula subscripts or alloy at.% to split a weighing.
  function stockFractions(plan) {
    const stock = plan.fixed_stock, fractions = stock.wt_fractions;
    if (!fractions || typeof fractions !== 'object' || Array.isArray(fractions) ||
        Object.entries(fractions).some(([e, f]) => !plan.elements.includes(e) || !nonnegative(f) || f > 1) ||
        !close(Object.values(fractions).reduce((sum, f) => sum + f, 0), 1)) {
      throw new Error('固定原料的元素质量分数无效，请重新生成称量单。');
    }
    if (stock.basis === 'mass_ratio' && (stock.formula != null || !ratiosMatch(stock.components, fractions))) {
      throw new Error('固定原料的质量比与元素质量分数不符，请重新计算。');
    }
    return fractions; // Elements outside the stock have no entry (or an explicit zero).
  }

  const minNormal = 2 ** -1022, scale = 2 ** 52; // Exact powers of two for binary64 subnormals.
  function stockShare(grams, fraction, element) {
    const share = grams * fraction;
    // A tiny stock can split into two zeros or into rounded grams that no longer describe its composition.
    if (grams > 0 && fraction > 0 && share < minNormal && (!share || !close(share * scale, grams * (fraction * scale)))) {
      throw new Error(`${element} 的原料折算质量超出计算精度，请检查克数。`);
    }
    return share;
  }

  function scaledRatio(grams, total, factor) {
    const fraction = grams / total;
    // When the ratio is subnormal, grams is small enough to scale first. Round only the final percentage.
    return fraction >= minNormal ? fraction * factor : (grams * scale / total) * factor / scale;
  }

  function actualComposition(plan, record) {
    const {masses_g, experiment_id = '', measured_tc_k = null, note = ''} = record || {};
    if (typeof experiment_id !== 'string' || experiment_id.length > 80) throw new Error('实验编号最多 80 个字符。');
    if (typeof note !== 'string' || note.length > 160) throw new Error('实测判据 / 备注最多 160 个字符。');
    if (measured_tc_k !== null && !nonnegative(measured_tc_k)) throw new Error('实测 Tc 须为非负的有限数值，未测请留空。');
    const stock = plan.fixed_stock, fractions = stock && stockFractions(plan);
    const stock_mass_g = stock ? record?.stock_mass_g : 0;
    if (!nonnegative(stock_mass_g)) throw new Error('请填写固定原料的实际称量（非负的有限克数）。');
    if (stock && Object.keys(masses_g || {}).some(e => !plan.elements.includes(e))) throw new Error('实称补加记录含配方以外的元素。');
    const parts = new Map();
    let total_g = stock_mass_g;
    for (const e of plan.elements) {
      const grams = masses_g?.[e];
      if (!nonnegative(grams)) throw new Error(`请补齐 ${e} 的实际${stock ? '纯料补加量' : '称量'}（非负的有限克数）。`);
      if (stock && Math.min(total_g, grams) > Number.MAX_VALUE - Math.max(total_g, grams)) throw new Error('实际总质量超出可表示范围。');
      total_g += grams; // Count physical weighings only: the stock once, then each pure addition.
      if (stock) {
        const stock_g = stockShare(stock_mass_g, fractions[e] ?? 0, e);
        parts.set(e, {stock_g, add_g: grams, mass_g: stock_g + grams});
      } else parts.set(e, {mass_g: grams});
    }
    if (!Number.isFinite(total_g) || total_g <= 0) throw new Error('实际总质量必须是大于 0 的有限数值。');
    // Normalize before dividing by molar mass so even tiny, comparable weighings have a valid denominator.
    let molSum = 0;
    for (const [e, c] of parts) {
      const molarMass = plan.molar_masses_g_mol?.[e];
      if (!Number.isFinite(molarMass) || molarMass <= 0) throw new Error(`称量单缺少 ${e} 的有效原子量，请重新生成。`);
      c.wt_pct = stock ? scaledRatio(c.mass_g, total_g, 100) : c.mass_g / total_g * 100;
      molSum += c.wt_pct / molarMass;
    }
    if (!Number.isFinite(molSum) || molSum <= 0) throw new Error('无法换算实际原子百分比，请检查原子量和称量。');
    for (const [e, c] of parts) {
      const molarMass = plan.molar_masses_g_mol[e];
      const atomFraction = (c.wt_pct / molarMass) / molSum;
      // Convert a stock trace from grams again: an intermediate subnormal wt.% can invent or erase an at.%.
      c.at_pct = stock && atomFraction < minNormal ? scaledRatio(c.mass_g, total_g, 100 / molSum / molarMass * 100) : atomFraction * 100;
      if (!Number.isFinite(c.at_pct) || (c.mass_g > 0 && (!c.at_pct || !c.wt_pct))) throw new Error(`${e} 的实称比例超出计算精度，请检查克数。`);
    }
    return {total_g, parts, experiment_id, measured_tc_k, note, ...(stock ? {stock_mass_g} : {})};
  }

  function stockCells(plan, fractions) {
    const s = plan.fixed_stock;
    if (plan.sample_mass_g !== null || plan.fixed_component !== null || !nonnegative(s.mass_g) || !s.mass_g ||
        !['minimum', 'outside'].includes(s.policy)) throw new Error('固定原料的定量方式无效，请重新计算。');
    if (s.basis === 'mass_ratio') return ['质量比', ratioText(s.components), s.policy, s.mass_g]; // Checked against the frozen fractions above.
    if (s.basis === 'formula' && s.components == null && typeof s.formula === 'string' && s.formula.trim()) return ['化学式', s.formula, s.policy, s.mass_g];
    if (['wt', 'at'].includes(s.basis) && s.formula == null && Array.isArray(s.components) && s.components.length) {
      const symbols = new Set(s.components.map(c => c?.element));
      if (symbols.size === s.components.length && Object.entries(fractions).every(([e, f]) => !f || symbols.has(e)) &&
          s.components.every(c => plan.elements.includes(c?.element) && nonnegative(c.percent) && c.percent <= 100 && (c.percent > 0) === (fractions[c.element] > 0)) &&
          Math.abs(s.components.reduce((sum, c) => sum + c.percent, 0) - 100) <= 1e-6) {
        // Keep the legacy percent syntax and its wt.% / at.% label; these are not raw mass parts.
        return [`${s.basis}.%`, s.components.map(c => `${c.element}:${c.percent}`).join(', '), s.policy, s.mass_g];
      }
    }
    throw new Error('固定原料的化学式或预合金定义不完整，请重新计算。');
  }

  function checkStockRow(plan, row, parts, fractions) {
    const grams = plan.fixed_stock.mass_g;
    if (parts.size !== row.components.length || parts.size !== plan.elements.length) throw new Error('固定原料称量单的元素明细不完整，请重新计算。');
    let feedTotal = grams;
    for (const e of plan.elements) {
      const c = parts.get(e), fraction = fractions[e] ?? 0;
      if (!c || !nonnegative(c.add_g) || !close(c.stock_g, grams * fraction) || (fraction > 0 && !c.stock_g) ||
          !close(c.mass_g, c.stock_g + c.add_g)) throw new Error(`${e} 的固定原料折算、纯料补加与元素当量不符，请重新计算。`);
      feedTotal += c.add_g;
    }
    if (!close(row.sample_mass_g, feedTotal)) throw new Error('原料与补加总质量不符，请重新计算。');
  }

  function toCsv(plan, offsets, source = null, reviews = null, curves = null) {
    const wanted = new Set(offsets);
    const selected = plan.rows.filter(row => wanted.has(row.offset));
    if (!selected.length || selected.length !== wanted.size) throw new Error('请重新选择要导出的样品。');
    const {elements, fixed_component: fixed, fixed_stock: stock} = plan;
    const fractions = stock && stockFractions(plan), definition = stock && stockCells(plan, fractions);
    const columns = (...suffixes) => suffixes.flatMap(s => elements.map(e => `${e}_${s}`));
    // A stock has one physical weighing, not one weighing per constituent. Its blank and reviewed schemas match.
    const amounts = stock ? ['实际总质量_g', '固定原料基准', '固定原料定义', '补加策略', '固定原料_计划称量_g', '固定原料_实际称量_g',
      ...columns('计划纯料补加_g', '实际纯料补加_g', '目标元素当量_g', '实际元素当量_g', '目标_wt_pct', '目标_at_pct', '实际_wt_pct', '实际_at_pct')]
      : columns('计划称量_g', '实际称量_g', 'wt_pct', 'at_pct');
    const base = plan.rows.find(row => row.offset === 0), ratios = plan.target_mass_ratio;
    const ratioTarget = ratios != null;
    if (ratioTarget) {
      const wt = Array.isArray(base?.components) && Object.fromEntries(base.components.map(c => [c?.element, c?.wt_pct]));
      if (plan.target_formula || plan.basis !== 'wt' || ratios.length !== elements.length || !ratiosMatch(ratios, wt, 100) ||
          !ratios.every(p => elements.includes(p.element))) throw new Error('目标质量比与基准配方不符，请重新计算。');
    }
    const targetLabel = ratioTarget ? ['目标质量比'] : plan.target_formula ? ['目标化学式'] : [];
    const targetValue = ratioTarget ? ratioText(ratios) : plan.target_formula;
    const inputBasis = ratioTarget ? '质量比' : plan.basis === 'wt' ? 'wt.%' : 'at.%';
    const heading = ['计划内样号', '实验编号', '组别', '每份目标质量_g', ...targetLabel, ...amounts,
      '输入基准', '变化元素', '补偿元素', '偏移_百分点', '预测_Tc_K', '相对基准预测温差_K',
      '实测_Tc_K', '模型键', '模型名称', '起点参考文件', '起点CSV行号', '原子量表', '备注', '定量方式'];
    if (!stock) heading.push('固定元素', '每份固定元素质量_g');
    // Preserve both legacy layouts byte-for-byte, including a blank export with only unselected reviews.
    const withActual = !stock && selected.some(r => reviews?.has(r.offset));
    if (withActual) heading.push('实际总质量_g', ...columns('实际_wt_pct', '实际_at_pct'));
    // A curve-derived Tc50 never replaces a separately entered measurement. Old sheets keep their CSV layout.
    const withCurves = selected.some(r => curves?.get(r.offset)?.length);
    if (withCurves) heading.push('R-T曲线次数', '最近曲线_Tc50_K', '最近曲线_来源', '最近曲线_参考下限_K', '最近曲线_参考上限_K');
    // Origin refers to the starting composition, never a measurement of a derived specimen.
    const builtin = Number.isSafeInteger(source) && source >= 2;
    const paper = source === 'paper-ga-in-sn';
    const sourceFile = builtin ? 'WEB-APP/data/superconductors.csv（LM-based-SC 冻结数据）' : paper ? 'JMaterSci_2025_60/data/inputs/alloy_prediction.csv' : '';
    const baseline = base?.predicted_tc_k;
    const data = selected.map(row => {
      const parts = new Map(row.components.map(c => [c.element, c]));
      const values = field => elements.map(e => {
        const value = parts.get(e)?.[field];
        if (!Number.isFinite(value)) throw new Error('配方结果不完整，请重新计算。');
        return value;
      });
      const tc = plan.model?.key && Number.isFinite(row.predicted_tc_k) ? row.predicted_tc_k : null;
      if (stock) checkStockRow(plan, row, parts, fractions);
      else if (!Number.isFinite(row.sample_mass_g) || row.sample_mass_g <= 0 ||
          (fixed ? parts.get(fixed.element)?.mass_g !== fixed.mass_g : row.sample_mass_g !== plan.sample_mass_g)) {
        throw new Error('称量结果的质量与定量方式不符，请重新计算。');
      }
      const actual = reviews?.has(row.offset) ? actualComposition(plan, reviews.get(row.offset)) : null;
      const measured = field => elements.map(e => actual?.parts.get(e)[field] ?? '');
      const history = curves?.get(row.offset), latest = history?.at(-1);
      const weights = stock ? [actual?.total_g, ...definition, actual?.stock_mass_g, ...values('add_g'), ...measured('add_g'),
        ...values('mass_g'), ...measured('mass_g'), ...values('wt_pct'), ...values('at_pct'), ...measured('wt_pct'), ...measured('at_pct')]
        : [...values('mass_g'), ...measured('mass_g'), ...values('wt_pct'), ...values('at_pct')];
      return [sampleCode(plan.rows.indexOf(row)), actual?.experiment_id, row.offset === 0 ? '基准' : '对照', row.sample_mass_g,
        ...(targetLabel.length ? [row.offset === 0 ? targetValue : ''] : []), ...weights,
        inputBasis, plan.sweep?.vary, plan.sweep?.balance, row.delta_pct,
        tc, tc !== null && Number.isFinite(baseline) ? tc - baseline : null, actual?.measured_tc_k,
        tc !== null ? plan.model.key : '', tc !== null ? plan.model.name : '',
        sourceFile, builtin ? source : paper ? 2 : '', 'periodictable 2.1.0', actual?.note,
        ...(stock ? ['固定原料质量'] : [fixed ? '固定元素质量' : '固定总质量', fixed?.element, fixed?.mass_g]),
        ...(withActual ? [actual?.total_g, ...measured('wt_pct'), ...measured('at_pct')] : []),
        ...(withCurves ? [history?.length || 0, latest?.tc50, latest?.source, latest?.min, latest?.max] : [])];
    });
    // Limit formatting noise only at export; rounding Number.MAX_VALUE must not emit Infinity.
    const cell = value => {
      if (typeof value !== 'number') return csvCell(value);
      const rounded = Number(value.toPrecision(12));
      return String(Number.isFinite(rounded) ? rounded : value);
    };
    return '\uFEFF' + [heading, ...data].map(row => row.map(cell).join(',')).join('\r\n') + '\r\n';
  }
  return Object.freeze({ sampleCode, ratioText, ratiosMatch, actualComposition, toCsv });
})();
