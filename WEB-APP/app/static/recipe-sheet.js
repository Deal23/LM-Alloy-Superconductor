/* One specimen per CSV row. Numeric cells stay numeric; text uses the workspace CSV escaper. */
const RecipeSheet = (() => {
  const sampleCode = index => `S${String(index + 1).padStart(2, '0')}`;
  const nonnegative = n => Number.isFinite(n) && n >= 0;

  function actualComposition(plan, record) {
    const {masses_g, experiment_id = '', measured_tc_k = null, note = ''} = record || {};
    if (typeof experiment_id !== 'string' || experiment_id.length > 80) throw new Error('实验编号最多 80 个字符。');
    if (typeof note !== 'string' || note.length > 160) throw new Error('实测判据 / 备注最多 160 个字符。');
    if (measured_tc_k !== null && !nonnegative(measured_tc_k)) throw new Error('实测 Tc 须为非负的有限数值，未测请留空。');
    const parts = new Map();
    let total_g = 0;
    for (const e of plan.elements) {
      const mass_g = masses_g?.[e];
      if (!nonnegative(mass_g)) throw new Error(`请补齐 ${e} 的实际称量（非负的有限克数）。`);
      parts.set(e, {mass_g}); total_g += mass_g;
    }
    if (!Number.isFinite(total_g) || total_g <= 0) throw new Error('实际总质量必须是大于 0 的有限数值。');
    // Normalize before dividing by molar mass so even tiny, comparable weighings have a valid denominator.
    let molSum = 0;
    for (const [e, c] of parts) {
      const molarMass = plan.molar_masses_g_mol?.[e];
      if (!Number.isFinite(molarMass) || molarMass <= 0) throw new Error(`称量单缺少 ${e} 的有效原子量，请重新生成。`);
      c.wt_pct = c.mass_g / total_g * 100;
      molSum += c.wt_pct / molarMass;
    }
    if (!Number.isFinite(molSum) || molSum <= 0) throw new Error('无法换算实际原子百分比，请检查原子量和称量。');
    for (const [e, c] of parts) {
      c.at_pct = (c.wt_pct / plan.molar_masses_g_mol[e]) / molSum * 100;
      if (!Number.isFinite(c.at_pct) || (c.mass_g > 0 && !c.at_pct)) throw new Error(`${e} 的实称比例超出计算精度，请检查克数。`);
    }
    return {total_g, parts, experiment_id, measured_tc_k, note};
  }

  function toCsv(plan, offsets, source = null, reviews = null) {
    const wanted = new Set(offsets);
    const selected = plan.rows.filter(row => wanted.has(row.offset));
    if (!selected.length || selected.length !== wanted.size) throw new Error('请重新选择要导出的样品。');
    const elements = plan.elements;
    const heading = ['计划内样号', '实验编号', '组别', '每份目标质量_g',
      ...elements.map(e => `${e}_计划称量_g`), ...elements.map(e => `${e}_实际称量_g`),
      ...elements.map(e => `${e}_wt_pct`), ...elements.map(e => `${e}_at_pct`),
      '输入基准', '变化元素', '补偿元素', '偏移_百分点', '预测_Tc_K', '相对基准预测温差_K',
      '实测_Tc_K', '模型键', '模型名称', '起点参考文件', '起点CSV行号', '原子量表', '备注',
      '定量方式', '固定元素', '每份固定元素质量_g'];
    // A blank worksheet keeps the original schema. Append actuals only if some exported specimen was reviewed.
    const withActual = selected.some(r => reviews?.has(r.offset));
    if (withActual) heading.push('实际总质量_g', ...elements.map(e => `${e}_实际_wt_pct`), ...elements.map(e => `${e}_实际_at_pct`));
    const fixed = plan.fixed_component;
    // Origin refers to the starting composition, never a measurement of a derived specimen.
    const builtin = Number.isSafeInteger(source) && source >= 2;
    const paper = source === 'paper-ga-in-sn';
    const sourceFile = builtin ? 'WEB-APP/data/superconductors.csv（LM-based-SC 冻结数据）' : paper ? 'JMaterSci_2025_60/data/inputs/alloy_prediction.csv' : '';
    const baseline = plan.rows.find(row => row.offset === 0)?.predicted_tc_k;
    const data = selected.map(row => {
      const parts = new Map(row.components.map(c => [c.element, c]));
      const values = field => elements.map(e => {
        const value = parts.get(e)?.[field];
        if (!Number.isFinite(value)) throw new Error('配方结果不完整，请重新计算。');
        return value;
      });
      const tc = plan.model?.key && Number.isFinite(row.predicted_tc_k) ? row.predicted_tc_k : null;
      if (!Number.isFinite(row.sample_mass_g) || row.sample_mass_g <= 0 ||
          (fixed ? parts.get(fixed.element)?.mass_g !== fixed.mass_g : row.sample_mass_g !== plan.sample_mass_g)) {
        throw new Error('称量结果的质量与定量方式不符，请重新计算。');
      }
      const actual = reviews?.has(row.offset) ? actualComposition(plan, reviews.get(row.offset)) : null;
      const measured = field => elements.map(e => actual?.parts.get(e)[field] ?? '');
      return [sampleCode(plan.rows.indexOf(row)), actual?.experiment_id, row.offset === 0 ? '基准' : '对照', row.sample_mass_g,
        ...values('mass_g'), ...measured('mass_g'), ...values('wt_pct'), ...values('at_pct'),
        plan.basis === 'wt' ? 'wt.%' : 'at.%', plan.sweep?.vary, plan.sweep?.balance, row.delta_pct,
        tc, tc !== null && Number.isFinite(baseline) ? tc - baseline : null, actual?.measured_tc_k,
        tc !== null ? plan.model.key : '', tc !== null ? plan.model.name : '',
        sourceFile, builtin ? source : paper ? 2 : '', 'periodictable 2.1.0', actual?.note,
        fixed ? '固定元素质量' : '固定总质量', fixed?.element, fixed?.mass_g,
        ...(withActual ? [actual?.total_g, ...measured('wt_pct'), ...measured('at_pct')] : [])];
    });
    // Limit formatting noise only at export; rounding Number.MAX_VALUE must not emit Infinity.
    const cell = value => {
      if (typeof value !== 'number') return csvCell(value);
      const rounded = Number(value.toPrecision(12));
      return String(Number.isFinite(rounded) ? rounded : value);
    };
    return '\uFEFF' + [heading, ...data].map(row => row.map(cell).join(',')).join('\r\n') + '\r\n';
  }
  return Object.freeze({ sampleCode, actualComposition, toCsv });
})();
