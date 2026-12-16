/* Offline report renderer. Loaded as a classic script; needs no DOM or libraries. */
const SampleReport = (() => {
  'use strict';

  const TITLE = '超导样本临界温度对照';
  const NOTICE = '数据集记录值，非模型预测';
  const SOURCE = '来源：LM-based-SC 冻结数据 · data/superconductors.csv / Tc_K';
  const CAVEAT = '同一配方可能有多条记录，测量条件可能不同；仅凭组成和 Tc 不能判定样品物态。';
  const PROJECT = '项目 GitHub：https://github.com/Deal23/LM-Alloy-Superconductor';
  const FRACTIONS = '原子分数（最多 4 位有效数字）';
  const EMPTY = '未选择记录';

  const ink = '#163438', teal = '#08676a', muted = '#4c6669', rule = '#cbd9d7';
  const margin = 52, bodyTop = 195, footerHeight = 108;
  const formulaSize = 25, formulaStep = 31, fractionSize = 17, fractionStep = 23;

  function label(value, fallback) {
    if (typeof value !== 'string') return fallback;
    // XML 1.0 cannot represent these code points, even as character references.
    return value.replace(/[^\t\n\r\u0020-\uD7FF\uE000-\uFFFD\u{10000}-\u{10FFFF}]/gu, '�')
      .replace(/\s+/gu, ' ').trim() || fallback;
  }

  const entities = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&apos;' };
  const xml = text => text.replace(/[&<>"']/g, ch => entities[ch]);

  const decimal = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i;
  function nonnegative(value) {
    if (typeof value === 'string' && decimal.test(value.trim())) value = Number(value);
    return Number.isFinite(value) && value >= 0 ? value : null;
  }

  function prepare(samples = []) {
    if (!Array.isArray(samples)) throw new TypeError('样本须为记录数组');
    if (samples.length > 4) throw new RangeError('一次最多可导出 4 条记录');
    return Array.from(samples, sample => {
      const row = nonnegative(sample?.row), tc = nonnegative(sample?.tc_k);
      const fractions = Array.isArray(sample?.composition) ? sample.composition.map(part => {
        const fraction = nonnegative(part?.fraction);
        const value = fraction !== null && fraction <= 1 ? Number(fraction.toPrecision(4)) : '—';
        return `${label(part?.element, '未知元素')} ${value}`;
      }) : [];
      return {
        rowLabel: Number.isSafeInteger(row) && row > 0 ? `CSV 第 ${row} 行` : 'CSV 行号未提供',
        formula: label(sample?.formula, '未提供配方'), tc, tcLabel: tc === null ? '无有效值' : `${tc} K`,
        fractions: fractions.length ? fractions : ['未提供'],
      };
    });
  }

  function textReport(records) {
    const entries = records.map(r => `${r.rowLabel}｜${r.formula}｜Tc：${r.tcLabel}\n${FRACTIONS}：${r.fractions.join(' · ')}`);
    return [`${TITLE}（${records.length} 条记录）`, NOTICE, '', entries.join('\n\n') || EMPTY,
      '', SOURCE, CAVEAT, PROJECT].join('\n');
  }

  // Monospaced data columns: reserve two cells for non-ASCII glyphs. Prefer
  // breaks between elements, but allow an oversized token to wrap losslessly.
  const cells = ch => ch.codePointAt(0) < 128 ? 1 : 2;
  function wrap(tokens, columns, separator = '') {
    const lines = [];
    let line = '', used = 0;
    for (const token of tokens) {
      const next = line ? separator + token : token;
      if (line && used + Array.from(next).reduce((n, ch) => n + cells(ch), 0) > columns) {
        lines.push(line); line = ''; used = 0;
      }
      for (const ch of line ? next : token) {
        const width = cells(ch);
        if (used + width > columns) { lines.push(line); line = ''; used = 0; }
        line += ch; used += width;
      }
    }
    lines.push(line);
    return lines;
  }

  function layout(records) {
    // Keep the chart landscape even for unusually long formulas. Widen the
    // figure rather than clipping labels or reducing their type size.
    for (let width = 1280; ; width = Math.ceil(width * 1.25)) {
      const plotX = Math.round(width * 0.57), labelWidth = plotX - margin - 48;
      let y = bodyTop;
      const rows = records.map(record => {
        const formula = wrap(record.formula.split(/(?=[A-Z])/), Math.floor(labelWidth / (0.68 * formulaSize)));
        const composition = wrap(record.fractions, Math.floor(labelWidth / (0.68 * fractionSize)), ' · ');
        const top = y, formulaY = top + 54, compositionY = formulaY + (formula.length - 1) * formulaStep + 26;
        y = compositionY + (composition.length - 1) * fractionStep + 18;
        return { record, formula, composition, top, formulaY, compositionY, bottom: y };
      });
      const footerY = rows.length ? y + 6 : bodyTop + 75;
      const height = footerY + footerHeight;
      if (height <= width * 0.7) return { rows, width, height, footerY, plotX, plotEnd: width - margin };
    }
  }

  function text(x, y, content, attrs = '') {
    return `<text x="${x}" y="${y}" ${attrs}>${xml(content)}</text>`;
  }

  function multiline(name, lines, y, step, size, attrs) {
    const spans = lines.map((line, i) => `<tspan x="${margin}" y="${y + i * step}">${xml(line)}</tspan>`).join('');
    return `<text class="${name}" font-family="monospace" font-size="${size}" ${attrs}>${spans}</text>`;
  }

  function sampleRow(row, plotX, plotEnd, max) {
    const { record, top, bottom } = row, barY = (top + bottom) / 2 + 10;
    const plotWidth = plotEnd - plotX;
    // Divide first: even the largest finite input cannot overflow the width.
    const barWidth = max > 0 && record.tc !== null ? (record.tc / max) * plotWidth : 0;
    return `<g class="sample-row">
  ${text(margin, top + 23, record.rowLabel, `font-size="16" fill="${muted}"`)}
  ${multiline('formula', row.formula, row.formulaY, formulaStep, formulaSize, 'font-weight="600"')}
  ${multiline('composition', row.composition, row.compositionY, fractionStep, fractionSize, `fill="${muted}"`)}
  ${text(plotEnd, barY - 12, record.tcLabel, `class="tc-value" text-anchor="end" font-size="29" font-weight="600" fill="${teal}"`)}
${record.tc === null ? '' : `
  ${max > 0 ? `<rect class="tc-track" x="${plotX}" y="${barY}" width="${plotWidth}" height="10" fill="#e3edeb"/>` : ''}
  <rect class="tc-bar" x="${plotX}" y="${barY}" width="${barWidth}" height="10" fill="${teal}"/>
  <line x1="${plotX}" x2="${plotX}" y1="${barY - 3}" y2="${barY + 13}" stroke="${muted}"/>`}
  <line x1="${margin}" x2="${plotEnd}" y1="${bottom}" y2="${bottom}" stroke="${rule}"/>
</g>`;
  }

  function toSvg(samples) {
    const records = prepare(samples);
    const { rows, width, height, footerY, plotX, plotEnd } = layout(records);
    const values = records.map(r => r.tc).filter(tc => tc !== null), max = Math.max(0, ...values);
    const scaleEnd = max > 0 ? `${max} K` : values.length ? '有效记录均为 0 K' : '无有效记录值';
    return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-labelledby="report-title" aria-describedby="report-desc" xml:lang="zh-CN" font-family="sans-serif" fill="${ink}">
<title id="report-title">${TITLE}</title>
<desc id="report-desc">条长从 0 K 起按同一比例绘制。\n${xml(textReport(records))}</desc>
<rect width="${width}" height="${height}" fill="#fff"/>
<rect width="${width}" height="6" fill="${teal}"/>
${text(margin, 44, 'LMSC　/　液态金属基合金超导工作台', `fill="${teal}" font-size="18" font-weight="600"`)}
${text(plotEnd, 44, `选中 ${records.length} 条记录`, `text-anchor="end" fill="${muted}" font-size="18"`)}
${text(margin, 94, TITLE, 'font-size="43" font-weight="700"')}
${text(plotEnd, 91, NOTICE, `text-anchor="end" fill="${teal}" font-size="20"`)}
<line x1="${margin}" x2="${plotEnd}" y1="115" y2="115" stroke="${ink}"/>
${text(margin, 149, '记录、配方与组成', 'font-size="20" font-weight="600"')}
${text(margin, 178, FRACTIONS, `font-size="17" fill="${muted}"`)}
${text(plotX, 149, '临界温度 Tc（K）', 'font-size="20" font-weight="600"')}
${text(plotX, 178, '0 K', `font-size="17" fill="${muted}"`)}
${text(plotEnd, 178, scaleEnd, `text-anchor="end" font-size="17" fill="${muted}"`)}
${max > 0 ? `<path d="M ${plotX} 194 v -5 H ${plotEnd} v 5" fill="none" stroke="${muted}"/>` : ''}
${rows.map(row => sampleRow(row, plotX, plotEnd, max)).join('\n') || text(margin, bodyTop + 45, EMPTY, 'font-size="22"')}
<rect x="0" y="${footerY}" width="${width}" height="${footerHeight}" fill="#eff5f3"/>
${text(margin, footerY + 31, SOURCE, 'font-size="18" font-weight="600"')}
${text(margin, footerY + 60, CAVEAT, `font-size="17" fill="${muted}"`)}
${text(margin, footerY + 87, PROJECT, `font-size="17" fill="${muted}"`)}
</svg>`;
  }

  return Object.freeze({ toSvg, toText: samples => textReport(prepare(samples)) });
})();
