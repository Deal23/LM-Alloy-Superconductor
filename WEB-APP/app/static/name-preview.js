// A single full-name preview for compact labels and native single-select controls.
// The underlying text, selected value, and all click/keyboard actions stay native.
(() => {
  const tip = document.getElementById('name-preview');
  if (!tip) return;
  const labels = '[data-full-name]', selects = 'select:not([multiple]):not([size])';
  const targets = `${labels},${selects}`;
  let candidate = null, owner = null, leaveTimer;

  function describe(el) {
    if (el.matches(selects)) return SelectName.describe(el);
    const label = el.querySelector('[data-name-text]') || el;
    return { text: label.textContent, clipped: label.clientWidth > 0 && label.scrollWidth > label.clientWidth };
  }
  function syncTab(el) {
    // Plain labels shouldn't add a keyboard stop when the name is already readable.
    if (describe(el).clipped) el.tabIndex = 0;
    else el.removeAttribute('tabindex');
  }
  function reference(el, add) {
    const ids = (el.getAttribute('aria-describedby') || '').split(/\s+/).filter(id => id && id !== tip.id);
    if (add) ids.push(tip.id);
    if (ids.length) el.setAttribute('aria-describedby', ids.join(' '));
    else el.removeAttribute('aria-describedby');
  }
  function hide() {
    if (!owner) return;
    reference(owner, false);
    owner = null;
    tip.hidden = true;
  }
  function close() {
    clearTimeout(leaveTimer);
    if (candidate?.matches(selects)) sizes?.unobserve(candidate);
    candidate = null;
    hide();
  }
  function show(el) {
    if (!el?.isConnected || !el.getClientRects().length || el.closest('[hidden], [inert], details:not([open]), dialog:not([open])')) return close();
    if (el !== candidate) {
      close(); candidate = el;
      if (el.matches(selects)) sizes?.observe(el);
    }
    const { text, clipped } = describe(el);
    if (!clipped || !text) return hide();
    const anchor = el.getBoundingClientRect();
    const view = window.visualViewport;
    const left = view?.offsetLeft || 0, top = view?.offsetTop || 0;
    const width = view?.width || document.documentElement.clientWidth, height = view?.height || window.innerHeight;
    const right = left + width, bottom = top + height, gap = 6, edge = 8;
    if (anchor.right <= left || anchor.left >= right || anchor.bottom <= top || anchor.top >= bottom) return close();
    if (el !== owner) {
      owner = el;
      reference(el, true);
    }
    const layer = el.closest('dialog[open]') || document.body;
    if (tip.parentElement !== layer) layer.append(tip);
    if (tip.textContent !== text) tip.textContent = text; // Names may contain markup or intentional punctuation.
    tip.style.maxWidth = `min(32rem, ${Math.max(1, width - 2 * edge)}px)`;
    tip.style.maxHeight = `${Math.max(1, height / 2)}px`;
    tip.hidden = false;
    const box = tip.getBoundingClientRect();
    const y = anchor.bottom + gap + box.height <= bottom - edge ? anchor.bottom + gap : anchor.top - box.height - gap;
    tip.style.left = `${Math.max(left + edge, Math.min(anchor.left, right - box.width - edge))}px`;
    tip.style.top = `${Math.max(top + edge, Math.min(y, bottom - box.height - edge))}px`;
  }

  const sizes = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(entries => {
    for (const {target} of entries) if (target.matches(labels)) syncTab(target);
    if (candidate) show(candidate);
  });
  function visit(root, fn) {
    if (!root.querySelectorAll || root === tip) return;
    if (root.matches?.(labels)) fn(root);
    root.querySelectorAll(labels).forEach(fn);
  }
  const watch = el => { if (sizes) sizes.observe(el); else syncTab(el); };
  visit(document, watch);
  new MutationObserver(changes => {
    let refresh = false;
    for (const change of changes) {
      if (tip.contains(change.target)) continue;
      const target = change.target.nodeType === 1 ? change.target : change.target.parentElement;
      if (candidate && (candidate.contains(target) || (change.type === 'attributes' && target?.contains(candidate)))) refresh = true;
      if (change.type === 'attributes') continue;
      change.removedNodes.forEach(node => visit(node, el => sizes?.unobserve(el)));
      change.addedNodes.forEach(node => visit(node, watch));
      const label = target?.closest(labels);
      if (label) syncTab(label); // The string can change without the box resizing.
    }
    if (candidate && (!candidate.isConnected || refresh)) show(candidate);
  }).observe(document.body, {subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ['class', 'hidden', 'open', 'inert', 'label', 'selected']});

  const find = event => event.target.closest?.(targets);
  const enter = el => { clearTimeout(leaveTimer); show(el); };
  document.addEventListener('pointerover', event => {
    if (event.pointerType === 'touch') return;
    if (tip.contains(event.target)) return clearTimeout(leaveTimer);
    const el = find(event);
    if (el && !el.contains(event.relatedTarget)) enter(el);
  });
  document.addEventListener('pointerout', event => {
    if (!candidate || event.pointerType === 'touch' || candidate.contains(event.relatedTarget) || tip.contains(event.relatedTarget)) return;
    if (!candidate.contains(event.target) && !tip.contains(event.target)) return;
    if (candidate.matches(':focus-visible')) return;
    clearTimeout(leaveTimer);
    leaveTimer = setTimeout(close, 140); // Allow crossing the small gap to read or select the preview.
  });
  document.addEventListener('focusin', event => { if (!tip.contains(event.target)) enter(find(event)); });
  document.addEventListener('focusout', event => { if (candidate?.contains(event.target) && !tip.contains(event.relatedTarget)) close(); });
  document.addEventListener('pointerdown', event => {
    if (tip.contains(event.target)) return;
    const el = find(event);
    if (!el || el.matches(selects)) close(); // Do not intercept opening the native chooser.
    else if (event.pointerType === 'touch') enter(el);
  });
  const selectionChanged = event => {
    if (event.target.matches?.(selects) && (candidate === event.target || document.activeElement === event.target)) enter(event.target);
  };
  document.addEventListener('change', selectionChanged);
  document.addEventListener('input', selectionChanged);
  document.addEventListener('lmsc:models-synced', () => { if (candidate?.matches(selects)) show(candidate); });
  document.addEventListener('keydown', event => { if (event.key === 'Escape') close(); });
  const scrolled = event => {
    if (!candidate || tip.contains(event.target)) return;
    // Tab can scroll a new target into view after focusin. Keep that preview anchored.
    if (document.activeElement !== candidate || !candidate.matches(':focus-visible')) return close();
    if (event.target.getBoundingClientRect && event.target.contains(candidate)) {
      const clip = event.target.getBoundingClientRect(), a = candidate.getBoundingClientRect();
      if (a.right <= clip.left || a.left >= clip.right || a.bottom <= clip.top || a.top >= clip.bottom) return close();
    }
    show(candidate);
  };
  document.addEventListener('scroll', scrolled, true);
  const resized = () => { if (!sizes) visit(document, syncTab); if (candidate) show(candidate); };
  window.addEventListener('resize', resized);
  window.visualViewport?.addEventListener('resize', resized);
  window.visualViewport?.addEventListener('scroll', close);
  window.addEventListener('blur', close);
  document.fonts?.ready.then(() => { visit(document, syncTab); if (candidate) show(candidate); });
})();
