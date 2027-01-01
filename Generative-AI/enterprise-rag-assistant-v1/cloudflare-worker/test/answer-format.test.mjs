import test from 'node:test';
import assert from 'node:assert/strict';
import { renderAnswer } from '../src/answer-format.mjs';
import { clientJs, css, html } from '../src/ui.mjs';

test('Browser answer renderer is bundled without a library or unsafe HTML injection', () => {
  assert.doesNotThrow(() => new Function(clientJs));
  assert.match(clientJs, /function renderAnswer\(text, sources\)/);
  assert.match(clientJs, /document\.createTextNode/);
  assert.match(clientJs, /sourceDialog\.showModal\(\)/);
  assert.doesNotMatch(renderAnswer.toString(), /innerHTML|outerHTML|insertAdjacentHTML/);
  assert.match(css, /answer-table-wrap/);
  assert.ok(css.lastIndexOf('.answer{white-space:normal}') > css.lastIndexOf('.answer{white-space:pre-wrap'));
  assert.match(html('public-key'), /style\.css\?v=7/);
  assert.match(html('public-key'), /app\.js\?v=7/);
});

test('Existing citation, generation, verification, and request paths remain in client JS', () => {
  assert.match(clientJs, /renderAnswer\(data\.answer, data\.sources \|\| \[\]\)/);
  assert.match(clientJs, /turnstile_token: currentToken/);
  assert.match(clientJs, /renderTiming\(roundTripMs, data\.timing_ms\)/);
});

test('Formats bold numbered sections, lists, tables and clickable citations as safe DOM nodes', () => {
  class Node {
    constructor(tag, content = '') { this.tag = tag; this.children = []; this.textContent = content; }
    replaceChildren(...nodes) { this.children = nodes; }
    append(...nodes) { this.children.push(...nodes); }
    setAttribute(key, value) { this[key] = value; }
    addEventListener() {}
    showModal() { this.open = true; }
  }
  const lookup = new Map([
    ['source-dialog-title', new Node('h2')],
    ['source-dialog-meta', new Node('div')],
    ['source-dialog-text', new Node('div')],
  ]);
  globalThis.answer = new Node('root');
  globalThis.sourceDialog = new Node('dialog');
  globalThis.document = {
    createElement: name => new Node(name),
    createTextNode: value => new Node('#text', value),
    getElementById: name => lookup.get(name),
  };
  const walk = node => [node, ...node.children.flatMap(walk)];
  const sample = [
    '**1. Initiation**',
    '* **Manager** checks status. [Evidence 2]',
    '* **HR** verifies records.',
    '',
    '| Step | Owner |',
    '| --- | --- |',
    '| Return asset | **Manager** |',
    '',
    '<img src=x onerror=alert(1)>',
  ].join('\n');
  try {
    renderAnswer(sample, [{ evidence_id: 2, document_name: 'Policy', text: 'Evidence text', page_start: 10 }]);
    const nodes = walk(globalThis.answer);
    const count = name => nodes.filter(n => n.tag === name).length;
    assert.equal(count('h3'), 1);
    assert.equal(count('ul'), 1);
    assert.equal(count('li'), 2);
    assert.equal(count('strong'), 3);
    assert.equal(count('table'), 1);
    assert.equal(count('th'), 2);
    assert.equal(count('td'), 2);
    assert.equal(count('button'), 1);
    assert.equal(count('img'), 0);
    assert.ok(nodes.some(n => n.tag === '#text' && n.textContent.includes('<img src=x')));
  } finally {
    delete globalThis.document;
    delete globalThis.answer;
    delete globalThis.sourceDialog;
  }
});
