const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync, readdirSync} = require('node:fs');
const {join} = require('node:path');
const vm = require('node:vm');
const assets = join(__dirname, '../app/static');

function bench() {
  const events = {}, windowEvents = {}, timers = new Set();
  let onResize, onMutation;
  function node(tag, props = {}) {
    return Object.assign({nodeType:1, isConnected:true, tag, clientWidth:80, scrollWidth:80, textContent:'', style:{}, attrs:{},
      getAttribute(k) { return this.attrs[k]; }, setAttribute(k,v) { this.attrs[k] = v; },
      removeAttribute(k) { delete this.attrs[k]; if (k === 'tabindex') delete this.tabIndex; },
      matches(s) { return s === ':focus-visible' ? this.keyboardFocus : (this.compact && s.includes('[data-full-name]')) || (tag === 'select' && s.includes('select:')); },
      contains(n) { return !!n && (n === this || this.contains(n.parentElement)); },
      closest(s) { return this.matches(s) ? this : this.parentElement?.closest(s); },
      querySelector() { return null; }, querySelectorAll() { return []; },
      getClientRects() { return this.clientWidth ? [this.getBoundingClientRect()] : []; },
      getBoundingClientRect() { return {left:240, top:345, width:80, height:30, right:320, bottom:375}; },
      append(n) { n.parentElement = this; },
    }, props);
  }
  const body = node('body'), label = node('span', {parentElement:body, compact:true, textContent:'短名'});
  const select = node('select', {parentElement:body, value:'immutable-key', selectedLabel:'完整选择项', spill:true});
  const tip = node('div', {parentElement:body, id:'name-preview', hidden:true,
    getBoundingClientRect: () => ({width:195,height:44})});
  // A real DOM would interpret innerHTML; the preview must never use it for a name.
  Object.defineProperty(tip, 'innerHTML', {set() { assert.fail('name must be text'); }});
  const document = {body, documentElement:{clientWidth:320}, querySelectorAll:()=>[label], getElementById:()=>tip,
    addEventListener:(type,fn)=>{events[type]=fn;}};
  const window = {innerHeight:380, addEventListener:(type,fn)=>{windowEvents[type]=fn;}};
  const observed = new Set();
  class ResizeObserver { constructor(fn) { onResize = fn; } observe(n) { observed.add(n); } unobserve(n) { observed.delete(n); } }
  class MutationObserver { constructor(fn) { onMutation = fn; } observe() {} }
  const SelectName = {describe:el=>({text:el.selectedLabel, clipped:el.spill})};
  vm.runInNewContext(readFileSync(join(assets, 'name-preview.js'), 'utf8'), {document, window, SelectName, ResizeObserver, MutationObserver,
    setTimeout:fn=>{timers.add(fn); return fn;}, clearTimeout:fn=>timers.delete(fn)});
  function event(type, target = body, extra = {}) { events[type]({target, pointerType:'mouse', relatedTarget:null, ...extra}); }
  const resize = el => onResize([{target:el}]);
  const mutate = (target, removedNodes = [], addedNodes = []) => onMutation([{type:'childList', target, addedNodes, removedNodes}]);
  return {label, select, tip, body, document, event, resize, mutate, observed, flush:()=>{for(const fn of timers) fn(); timers.clear();}};
}

test('only clipped labels enter the tab order; names are literal text and the preview stays inside the viewport', () => {
  const {label, tip, event, resize, mutate, body, document, observed} = bench();
  resize(label); event('pointerover', label);
  assert.equal(tip.hidden, true); assert.equal(label.tabIndex, undefined);
  label.attrs['aria-describedby'] = 'existing-hint';
  label.scrollWidth = 430; label.textContent = 'Ga–In… <img onerror=bad> ... 原样'; mutate(label);
  assert.equal(label.tabIndex, 0); event('focusin', label);
  assert.equal(tip.hidden, false); assert.equal(tip.textContent, label.textContent);
  assert.equal(label.attrs['aria-describedby'], 'existing-hint name-preview');
  assert.equal(tip.style.left, '117px'); assert.equal(tip.style.top, '295px');
  label.keyboardFocus = true; document.activeElement = label;
  event('scroll', document); assert.equal(tip.hidden, false); // A keyboard focus scroll keeps the preview anchored.
  event('keydown', label, {key:'Escape'}); assert.equal(tip.hidden, true); assert.equal(label.attrs['aria-describedby'], 'existing-hint');
  event('pointerover', label); label.textContent = '新的完整名字'; mutate(label); assert.equal(tip.textContent, label.textContent);
  label.clientWidth = 480; resize(label);
  assert.equal(tip.hidden, true); assert.equal(label.tabIndex, undefined);
  label.clientWidth = 40; resize(label); event('pointerdown', label, {pointerType:'touch'}); assert.equal(tip.hidden, false);
  event('pointerdown', body, {pointerType:'touch'}); assert.equal(tip.hidden, true);
  event('pointerover', label); label.isConnected = false; mutate(body, [label]);
  assert.equal(tip.hidden, true); assert.equal(observed.has(label), false);
});

test('crossing to the floating name does not dismiss it; leaving or scrolling dismisses it', () => {
  const {label, body, tip, event, flush} = bench(); label.scrollWidth = 100;
  event('pointerover', label); event('pointerout', label, {relatedTarget:body}); event('pointerover', tip); flush();
  assert.equal(tip.hidden, false);
  event('scroll', tip); assert.equal(tip.hidden, false);
  event('pointerout', tip, {relatedTarget:body}); flush(); assert.equal(tip.hidden, true);
  event('pointerover', label); event('scroll', body); assert.equal(tip.hidden, true);
});

test('native and programmatically synchronized selections reveal the displayed name, never the key', () => {
  const {select, tip, event, document} = bench(); document.activeElement = select;
  event('focusin', select); assert.equal(tip.textContent, '完整选择项');
  select.selectedLabel = '<下一条>'; event('change', select); assert.equal(tip.textContent, '<下一条>');
  select.selectedLabel = '同步之后'; event('lmsc:models-synced'); assert.equal(tip.textContent, '同步之后');
  select.spill = false; event('input', select); assert.equal(tip.hidden, true);
  select.spill = true; event('lmsc:models-synced'); assert.equal(tip.hidden, false);
  assert.equal(select.value, 'immutable-key'); assert.equal(select.tabIndex, undefined);
});

test('workspace styles never replace the end of a displayed name with dots', () => {
  for (const f of readdirSync(assets).filter(f => f.endsWith('.css'))) {
    assert.doesNotMatch(readFileSync(join(assets, f), 'utf8'), /text-overflow\s*:\s*(?:ellipsis|["'](?:…|\.{3})["'])|(?:-webkit-)?line-clamp\s*:\s*\d/i, f);
  }
});
