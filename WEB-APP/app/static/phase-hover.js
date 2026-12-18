/* Read actual grid predictions on the PNG. The renderer supplies image-relative coordinates (origin: top left). */
const PhaseHover = (() => {
  'use strict';
  const unit = n => Number.isFinite(n) && n >= 0 && n <= 1;

  function nearest({domain, points}, x, y, width, height) {
    // The convex plot domain excludes the margins, tick labels and the ternary colorbar.
    let side = 0;
    for (let i = 0; i < domain.length; i++) {
      const [ax, ay] = domain[i], [bx, by] = domain[(i + 1) % domain.length];
      const cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax);
      if (Math.abs(cross) < 1e-10) continue; // Include the boundary itself.
      if (side && side !== Math.sign(cross)) return -1;
      side = Math.sign(cross);
    }
    let index = -1, best = Infinity;
    // A binary curve is read by composition (x); on a triangle use distance in screen pixels.
    const yScale = domain.length === 3 ? height : 0;
    for (let i = 0; i < points.length; i++) {
      const p = points[i], dx = (x - p.x) * width, dy = (y - p.y) * yScale;
      const distance = dx * dx + dy * dy;
      if (distance < best) { best = distance; index = i; }
    }
    return index;
  }

  function attach(image, marker, tip, hint) {
    let data = null, selected = -1;
    function hide() {
      selected = -1;
      marker.hidden = tip.hidden = true;
      tip.textContent = '';
    }
    function position(rect) {
      const point = data.hover.points[selected];
      const x = point.x * rect.width, y = point.y * rect.height;
      marker.style.left = `${x}px`; marker.style.top = `${y}px`;
      const w = tip.offsetWidth, h = tip.offsetHeight, gap = 9;
      const left = x + w + gap <= rect.width ? x + gap : x - w - gap;
      const top = y - h - gap >= 0 ? y - h - gap : y + gap;
      tip.style.left = `${Math.max(0, Math.min(left, rect.width - w))}px`;
      tip.style.top = `${Math.max(0, Math.min(top, rect.height - h))}px`;
    }
    function show(i, rect) {
      if (i === selected) return;
      if (i < 0) return hide();
      selected = i;
      const point = data.hover.points[i];
      const composition = data.elements.map((e, j) => `${e} ${recordedNumber(point.fractions[j] * 100, 4)}${j >= 3 ? '（固定）' : ''}`);
      tip.textContent = `网格点 · 预测 Tc：${recordedNumber(point.tc, 3)} K\n原子组成（at.%）：${composition.join(' · ')}`;
      marker.hidden = tip.hidden = false;
      position(rect);
    }
    function atPointer(event) {
      if (!data || !image.complete || !image.naturalWidth) return;
      const rect = image.getBoundingClientRect();
      if (!rect.width || !rect.height) return hide();
      const x = (event.clientX - rect.left) / rect.width, y = (event.clientY - rect.top) / rect.height;
      show(nearest(data.hover, x, y, rect.width, rect.height), rect);
    }
    image.addEventListener('pointermove', atPointer);
    image.addEventListener('pointerdown', atPointer);
    image.addEventListener('pointerleave', e => { if (e.pointerType !== 'touch') hide(); });
    image.addEventListener('pointercancel', hide);
    image.addEventListener('blur', hide);
    image.addEventListener('keydown', e => {
      if (!data || !image.complete || !image.naturalWidth || !['ArrowLeft', 'ArrowRight'].includes(e.key)) return;
      e.preventDefault();
      const last = data.hover.points.length - 1;
      const next = e.key === 'ArrowRight' ? Math.min(selected + 1, last) : selected === -1 ? last : Math.max(0, selected - 1);
      show(next, image.getBoundingClientRect());
    });
    document.addEventListener('keydown', e => { if (selected !== -1 && e.key === 'Escape') hide(); });
    document.addEventListener('pointerdown', e => { if (selected !== -1 && e.target !== image) hide(); });
    if (typeof ResizeObserver !== 'undefined') new ResizeObserver(() => {
      if (selected !== -1) position(image.getBoundingClientRect());
    }).observe(image);

    function setResult(result) {
      hide();
      const hover = result?.hover, count = result?.elements?.length;
      const valid = Array.isArray(result?.elements) && count >= 2 && Array.isArray(hover?.domain) &&
        hover.domain.length === (count === 2 ? 4 : 3) && hover.domain.every(p => Array.isArray(p) && p.length === 2 && p.every(unit)) &&
        Array.isArray(hover.points) && hover.points.length && hover.points.every(p => unit(p?.x) && unit(p.y) && Number.isFinite(p.tc) &&
          Array.isArray(p.fractions) && p.fractions.length === count && p.fractions.every(unit));
      data = valid ? result : null;
      image.tabIndex = valid ? 0 : -1;
      if (!valid) { hint.textContent = result ? '本图未附悬停读数，可下载完整数据查看。' : ''; return; }
      const sample = hover.points.length < result.total ? `可读 ${hover.points.length.toLocaleString()} 个代表点；完整 ${result.total.toLocaleString()} 点见下载数据。` : '';
      hint.textContent = `悬停或轻点查看最近可读网格点；也可聚焦图像后按 ← / → 逐点查看。${sample}`;
    }
    return {setResult};
  }
  return {attach};
})();
