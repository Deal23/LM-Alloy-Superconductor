const {test} = require('node:test');
const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const vm = require('node:vm');

const helper = vm.runInNewContext(readFileSync(join(__dirname, '../app/static/select-name.js'), 'utf8') + '\nSelectName');
const describe = select => ({...helper.describe(select)});

test('selected display name uses label then option text, never a key or another option', () => {
  // Hidden controls still report their full name; no layout or browser globals are needed in this path.
  const selected = {label: '样品 A（完整名）', text: '不同的文本', get value() { throw Error('read value'); }};
  const control = {hidden: true, selectedIndex: 1, options: [{label: '不是当前选项'}, selected]};
  assert.deepEqual(describe(control), {text: selected.label, clipped: false});
  selected.label = '';
  assert.deepEqual(describe(control), {text: selected.text, clipped: false});
});

test('empty display, absent selection, invisible ancestor and zero-sized controls need no measurement', () => {
  for (const select of [null, {options: [], selectedIndex: -1}, {options: [{label: '  ', value: 'key'}], selectedIndex: 0}]) {
    assert.deepEqual(describe(select), {text: '', clipped: false});
  }
  const select = {options: [{text: '显示名', value: ''}], selectedIndex: 0};
  for (const hidden of [{checkVisibility: () => false}, {getBoundingClientRect: () => ({width: 0, height: 44})}]) {
    assert.deepEqual(describe({...select, ...hidden}), {text: '显示名', clipped: false});
  }
});

test('uses the measured label and current content box, subtracting border and arrow padding exactly once', () => {
  const css = {visibility: 'visible', boxSizing: 'border-box', inlineSize: '140.5px', paddingInlineStart: '8px',
    paddingInlineEnd: '29px', borderInlineStartWidth: '1px', borderInlineEndWidth: '2px'};
  // Supply layout results, not a mocked string-length formula. The control's outer pixels can also be transformed.
  const doc = {body: {append() {}}, createElement: () => ({style: {}, isConnected: true, setAttribute() {},
    attachShadow: () => ({append() {}})})};
  const select = {ownerDocument: doc, options: [{label: '窄'}, {label: '宽'}], selectedIndex: 1,
    getBoundingClientRect: () => ({width: 280, height: 88}), closest: () => null,
    get scrollWidth() { throw Error('outer control cannot measure the selected text'); }};
  doc.defaultView = {getComputedStyle: node => node === select ? css : {inlineSize: node.textContent === '宽' ? '100.5px' : '14px'}};
  assert.equal(describe(select).clipped, false); // Exactly fits: 140.5 - (8 + 29 + 1 + 2).
  css.inlineSize = '140.25px';
  assert.equal(describe(select).clipped, true);
  select.selectedIndex = 0;
  assert.equal(describe(select).clipped, false); // The wider unselected option is irrelevant.
  select.selectedIndex = 1; css.boxSizing = 'content-box'; css.inlineSize = '100.5px';
  assert.equal(describe(select).clipped, false);
});
