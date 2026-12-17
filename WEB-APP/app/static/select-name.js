/* The workspace's collapsed selects reserve their arrow inside padding-inline-end. */
const SelectName = (() => {
  const probes = new WeakMap();
  const textStyles = ['fontFamily', 'fontSize', 'fontSizeAdjust', 'fontStyle', 'fontWeight', 'fontStretch',
    'fontVariant', 'fontFeatureSettings', 'fontVariationSettings', 'fontOpticalSizing', 'fontKerning',
    'letterSpacing', 'wordSpacing', 'textTransform', 'textRendering', 'textIndent', 'tabSize', 'direction', 'writingMode'];

  function labelWidth(select, css, text) {
    const doc = select.ownerDocument;
    let probe = probes.get(doc);
    if (!probe?.isConnected) {
      // One inert ruler. Its text/style changes aren't updates to the form or to document observers.
      const host = doc.createElement('span');
      host.setAttribute('aria-hidden', 'true');
      host.style.cssText = 'position:fixed;inset:0 auto auto 0;width:0;height:0;contain:strict;overflow:hidden;visibility:hidden;pointer-events:none';
      probe = doc.createElement('span');
      probe.style.cssText = 'display:block;inline-size:max-content;white-space:pre';
      host.attachShadow({mode: 'closed'}).append(probe);
      doc.body.append(host);
      probes.set(doc, probe);
    }
    for (const key of textStyles) probe.style[key] = css[key];
    probe.lang = select.closest('[lang]')?.lang || '';
    if (select.currentCSSZoom) probe.style.zoom = select.currentCSSZoom / doc.body.currentCSSZoom;
    probe.textContent = text;
    return parseFloat(doc.defaultView.getComputedStyle(probe).inlineSize);
  }

  function describe(select) {
    const option = select?.options?.[select.selectedIndex];
    const text = (option?.label || option?.text || '').trim();
    const result = {text, clipped: false};
    if (!text || select.hidden || select.multiple || select.size > 1 ||
        select.checkVisibility?.({checkVisibilityCSS: true, checkOpacity: true}) === false) return result;
    const {width, height} = select.getBoundingClientRect();
    if (!width || !height) return result;
    const css = select.ownerDocument.defaultView.getComputedStyle(select);
    if (css.visibility !== 'visible' || css.opacity === '0') return result;

    // Resolved inline sizes are in layout CSS pixels, including at fractional zoom or in a flex row.
    let available = parseFloat(css.inlineSize);
    if (css.boxSizing === 'border-box') {
      for (const key of ['paddingInlineStart', 'paddingInlineEnd', 'borderInlineStartWidth', 'borderInlineEndWidth']) {
        available -= parseFloat(css[key]);
      }
    }
    result.clipped = labelWidth(select, css, text) > available + .01; // Allow CSSOM decimal rounding.
    return result;
  }

  return {describe};
})();
