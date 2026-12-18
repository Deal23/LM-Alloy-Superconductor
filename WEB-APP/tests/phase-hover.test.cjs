const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const vm = require('node:vm');
const asset = file => readFileSync(join(__dirname, '../app/static', file), 'utf8');

function bench() {
  function target() {
    return {events: {}, hidden: true, style: {}, textContent: '',
      addEventListener(type, fn) { this.events[type] = fn; },
      fire(type, fields) { this.events[type]({target: this, preventDefault() {}, ...fields}); }};
  }
  const document = target(), image = target(), marker = target(), tip = target(), hint = target();
  const rect = {left: 37, top: 18, width: 600, height: 400};
  Object.assign(image, {complete: true, naturalWidth: 2100, getBoundingClientRect: () => rect});
  Object.assign(tip, {offsetWidth: 200, offsetHeight: 64});
  let resize;
  class ResizeObserver { constructor(fn) { resize = fn; } observe(el) { assert.equal(el, image); } }
  const ctx = vm.createContext({document, ResizeObserver});
  vm.runInContext(asset('phase-hover.js') + '\n' + asset('app.js'), ctx);
  const view = vm.runInContext('PhaseHover.attach', ctx)(image, marker, tip, hint);
  function pointer(x, y, event = 'pointermove', pointerType = 'mouse') {
    image.fire(event, {clientX: rect.left + x * rect.width, clientY: rect.top + y * rect.height, pointerType});
  }
  return {document, image, marker, tip, hint, rect, resize, view, pointer};
}
const point = (x, y, fractions, tc) => ({x, y, fractions, tc});
const binary = {elements: ['Ga', 'In'], total: 3, hover: {
  domain: [[.1,.8], [.9,.8], [.9,.2], [.1,.2]],
  points: [point(.1,.8,[0,1],0), point(.5,.45,[.5,.5],3.125), point(.9,.2,[1,0],6)]
}};
const slice = {elements: ['Ga','In','Sn','Bi'], total: 50005000, hover: {
  domain: [[.1,.8], [.7,.8], [.4,.2]],
  points: [point(.1,.8,[.9,0,0,.1],0), point(.7,.8,[0,.9,0,.1],5.125), point(.4,.2,[0,0,.9,.1],9)]
}};

test('binary hover selects by composition inside the axes, using live image dimensions and the recorded Tc including zero', () => {
  const w = bench(); w.view.setResult(binary);
  w.pointer(.12,.22); // Far from the curve in y; the first x still means pure In.
  assert.equal(w.tip.hidden, false); assert.match(w.tip.textContent, /预测 Tc：0 K/);
  assert.match(w.tip.textContent, /at\.%.*Ga 0 · In 100/);
  assert.deepEqual(w.marker.style, {left:'60px', top:'320px'});
  w.rect.width /= 2; w.rect.height /= 2; w.resize();
  assert.deepEqual(w.marker.style, {left:'30px', top:'160px'});
  Object.assign(w.rect, {left:240, top:-17}); w.pointer(.53,.7);
  assert.match(w.tip.textContent, /3\.125 K[\s\S]*Ga 50 · In 50/);
  assert.ok(parseFloat(w.tip.style.left) + w.tip.offsetWidth <= w.rect.width);
  w.pointer(.5,.9); assert.equal(w.tip.hidden, true); assert.equal(w.marker.hidden, true);
});

test('multi-element hover uses whole-sample at.% including fixed components, not the projected axis or a colour interpolation', () => {
  const w = bench(); w.view.setResult(slice);
  assert.match(w.hint.textContent, /3 个代表点.*下载数据/);
  for (const [x, y, text] of [[.1,.8,/Ga 90 · In 0 · Sn 0/], [.7,.8,/Ga 0 · In 90 · Sn 0/], [.4,.2,/Ga 0 · In 0 · Sn 90/]]) {
    w.pointer(x,y); assert.equal(w.tip.hidden, false); assert.match(w.tip.textContent, text);
    assert.match(w.tip.textContent, /Bi 10（固定）/);
  }
  w.pointer(.66,.78); assert.match(w.tip.textContent, /5\.125 K/); // Snap to the actual B vertex.
  for (const [x, y] of [[.13,.21], [.86,.55], [.4,.82]]) { // Inside image, but whitespace / colorbar / below axis.
    w.pointer(x,y); assert.equal(w.tip.hidden, true); assert.equal(w.marker.hidden, true);
  }
});

test('ternary picking measures distance in the non-square displayed image, not a normalized square', () => {
  const w = bench();
  w.view.setResult({elements:['Ga','In','Sn'], total:2, hover:{domain:slice.hover.domain, points:[
    point(.325,.5,[.375,.125,.5],4), point(.4,.6,[1/3,1/3,1/3],7),
  ]}});
  w.pointer(.4,.5); // First point is 45 horizontal pixels away; the other only 40 vertical pixels.
  assert.match(w.tip.textContent, /预测 Tc：7 K/);
});

test('touch, keyboard, dismissal and result changes never expose points from another image', () => {
  const w = bench(); w.view.setResult(binary);
  w.pointer(.51,.7,'pointerdown','touch'); w.image.fire('pointerleave', {pointerType:'touch'});
  assert.equal(w.tip.hidden, false);
  w.document.fire('pointerdown', {target:w.hint}); assert.equal(w.tip.hidden, true);
  w.image.fire('keydown', {key:'ArrowRight'}); assert.match(w.tip.textContent, /0 K/);
  w.image.fire('keydown', {key:'ArrowRight'}); assert.match(w.tip.textContent, /3\.125 K/);
  w.document.fire('keydown', {key:'Escape'}); assert.equal(w.tip.hidden, true);
  w.image.fire('keydown', {key:'ArrowLeft'}); assert.match(w.tip.textContent, /Ga 100 · In 0/);
  w.image.fire('blur'); assert.equal(w.tip.hidden, true);
  w.pointer(.5,.5); w.image.fire('pointerleave', {pointerType:'mouse'}); assert.equal(w.tip.hidden, true);
  w.pointer(.5,.5); w.view.setResult(null); w.pointer(.5,.5);
  assert.equal(w.tip.hidden, true); assert.equal(w.tip.textContent, ''); assert.equal(w.image.tabIndex, -1);
  w.view.setResult({elements: ['Ga','Sn']}); // Old result: image/CSV still usable but no invented reading.
  assert.match(w.hint.textContent, /未附悬停读数/); w.pointer(.5,.5); assert.equal(w.tip.hidden, true);
  w.view.setResult(slice); w.image.complete = false; w.pointer(.4,.2);
  assert.equal(w.tip.hidden, true); w.image.complete = true; w.pointer(.4,.2);
  assert.match(w.tip.textContent, /Bi 10（固定）/); assert.equal(w.image.tabIndex, 0);
});
