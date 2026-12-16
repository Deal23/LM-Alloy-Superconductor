/* One specimen per CSV row. Numeric cells stay numeric; text uses the workspace CSV escaper. */
const RecipeSheet = (() => {
  function toCsv(plan, offsets, source = null) {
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
      const position = plan.rows.indexOf(row) + 1;
      if (!Number.isFinite(row.sample_mass_g) || row.sample_mass_g <= 0 ||
          (fixed ? parts.get(fixed.element)?.mass_g !== fixed.mass_g : row.sample_mass_g !== plan.sample_mass_g)) {
        throw new Error('称量结果的质量与定量方式不符，请重新计算。');
      }
      return [`S${String(position).padStart(2, '0')}`, '', row.offset === 0 ? '基准' : '对照', row.sample_mass_g,
        ...values('mass_g'), ...elements.map(() => ''), ...values('wt_pct'), ...values('at_pct'),
        plan.basis === 'wt' ? 'wt.%' : 'at.%', plan.sweep?.vary, plan.sweep?.balance, row.delta_pct,
        tc, tc !== null && Number.isFinite(baseline) ? tc - baseline : null, '',
        tc !== null ? plan.model.key : '', tc !== null ? plan.model.name : '',
        sourceFile, builtin ? source : paper ? 2 : '', 'periodictable 2.1.0', '',
        fixed ? '固定元素质量' : '固定总质量', fixed?.element, fixed?.mass_g];
    });
    // Limit formatting noise only at export, never in mass balance or prediction.
    const cell = value => typeof value === 'number' ? String(Number(value.toPrecision(12))) : csvCell(value);
    return '\uFEFF' + [heading, ...data].map(row => row.map(cell).join(',')).join('\r\n') + '\r\n';
  }
  return Object.freeze({ toCsv });
})();
