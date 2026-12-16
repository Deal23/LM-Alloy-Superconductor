/* Read-only comparison for one generated candidate. Only the search button makes a request. */
const RecipeReference = (() => {
  const el = name => $(`recipe-reference-${name}`);
  const fmt = n => String(Number(n.toPrecision(8))); // Do not round trace distances down to zero.
  let plan = null, initialized = false, requestId = 0;

  function clearResult() {
    ++requestId;
    el('status').textContent = '';
    el('status').dataset.error = 'false';
    el('samples').innerHTML = '';
    el('result').hidden = true;
    el('search').disabled = !plan?.rows?.length;
  }

  function setPlan(next) {
    plan = next;
    if (!initialized) return;
    const rows = plan?.rows || [], select = el('candidate');
    select.disabled = !rows.length;
    select.innerHTML = rows.map((r, i) => {
      const code = `S${String(i + 1).padStart(2, '0')}`;
      const unit = plan.basis === 'wt' ? '质量' : plan.basis === 'at' ? '原子' : '';
      const label = r.offset === 0 ? '基准' : `${plan.sweep?.vary || '偏移'} ${r.delta_pct > 0 ? '+' : ''}${fmt(r.delta_pct)} ${unit}百分点`;
      return `<option value="${escapeHtml(r.offset)}">${code} · ${escapeHtml(label)}</option>`;
    }).join('') || '<option value="">请先生成称量单</option>';
    select.value = String((rows.find(r => r.offset === 0) || rows[0])?.offset ?? '');
    clearResult();
  }

  function render({system_count, nearest_count, distance_pp, min_tc_k, max_tc_k, samples}) {
    if (system_count === 0) {
      el('status').textContent = '匹配 0 条。本表没有与该候选非零元素集合完全相同的内置记录，不代表该体系不存在超导材料。';
      return;
    }
    const valid = s => Number.isSafeInteger(s?.row) && typeof s.formula === 'string' && Number.isFinite(s.tc_k);
    if (![system_count, nearest_count, distance_pp, min_tc_k, max_tc_k].every(Number.isFinite) ||
        !Array.isArray(samples) || !samples.length || !samples.every(valid)) {
      throw new Error('返回的内置记录不完整，请重试。');
    }
    const nearest = nearest_count === 1 ? '最近 1 条' : `最近并列 ${nearest_count} 条`;
    el('status').textContent = `匹配 ${system_count} 条内置记录；最近距离 ${fmt(distance_pp)} 原子百分点。${nearest}，记录 Tc 范围 ${min_tc_k}–${max_tc_k} K。`;
    el('samples').innerHTML = samples.map(s => `<tr><td>${escapeHtml(s.row)}</td><td>${escapeHtml(s.formula)}</td><td>${escapeHtml(s.tc_k)}</td></tr>`).join('');
    el('result').hidden = false;
  }

  async function lookup() {
    const row = plan?.rows?.find(r => String(r.offset) === el('candidate').value);
    if (!row || el('search').disabled) return;
    clearResult();
    const id = requestId;
    el('search').disabled = true;
    el('status').textContent = '正在查找内置记录…';
    try {
      const components = row.components.map(({element, at_pct}) => ({element, at_pct}));
      const data = await fetchJson('/api/dataset/builtin/composition-reference', {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({components}),
      });
      if (id === requestId) render(data);
    } catch (error) {
      if (id === requestId) {
        el('status').textContent = `无法查找内置记录：${error.message}`;
        el('status').dataset.error = 'true';
      }
    } finally {
      if (id === requestId) el('search').disabled = false;
    }
  }

  function init() {
    if (initialized || !el('candidate')) return;
    initialized = true;
    el('candidate').addEventListener('change', clearResult);
    el('search').addEventListener('click', lookup);
    setPlan(plan);
  }
  return { init, setPlan };
})();
