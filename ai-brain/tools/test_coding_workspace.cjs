/* Run: NODE_PATH=.cache/cw-tests/node_modules node ai-brain/tools/test_coding_workspace.cjs
   Requires linkedom for DOM fixtures. Not a browser sandbox/security certification. */
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {parseHTML} = require('linkedom');
const root = path.resolve(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'web/coding-workspace.js'), 'utf8');
const {explainLine, previewDocument, sanitizeMarkup} = require('../web/coding-workspace.js');
let count = 0;
function test(name, fn) { fn(); count++; console.log('PASS', name); }
const markup = fs.readFileSync(path.join(root, 'web/index.html'), 'utf8');
const {document, window} = parseHTML(markup);

test('three upper panels and full-width chat are integrated into existing tab system', () => {
  assert.equal(document.querySelectorAll('#tab-coding .cw-grid > section').length, 3);
  assert.ok(document.querySelector('[data-tab="tab-coding"]'));
  assert.ok(document.querySelector('#cwChatForm'));
  assert.ok(document.querySelector('#tab-chat')); // old interface preserved
});
test('preview sandbox has no privileges and no referrer', () => {
  const f = document.getElementById('cwPreview');
  assert.equal(f.getAttribute('sandbox'), '');
  assert.equal(f.getAttribute('referrerpolicy'), 'no-referrer');
});
test('active markup and navigation attributes are removed', () => {
  const clean = sanitizeMarkup('<meta http-equiv="refresh" content="0;url=https://example.com"><script>alert(1)</script><a href="https://example.com">link</a><img src="https://example.com/x" onerror="alert(1)"><iframe src="https://example.com"></iframe><form action="/api/chat"></form><svg onload="alert(1)"></svg>', document);
  assert.ok(!/script|iframe|https:|onerror|onload|form|svg|http-equiv/i.test(clean));
});
test('safe markup and inline styles survive while CSP precedes content', () => {
  const doc = previewDocument('<style>h1{color:red}</style><h1 class="hello">안녕</h1>', document);
  assert.ok(doc.includes('h1{color:red}'));
  assert.ok(doc.includes('안녕'));
  assert.ok(doc.includes("script-src 'none'"));
  assert.ok(doc.includes("connect-src 'none'"));
  assert.ok(doc.indexOf('Content-Security-Policy') < doc.indexOf('color:red'));
  assert.throws(() => previewDocument('<h1>raw</h1>'));
});
test('line hints expose unknowns rather than fabricated detailed meanings', () => {
  assert.ok(explainLine('def total(x):', 'python').includes('함수를 정의'));
  assert.ok(explainLine('return x', 'python').includes('반환값'));
  assert.ok(explainLine('mystery()', 'python').includes('해석하지 못한'));
  assert.ok(explainLine('', 'html').includes('빈 줄'));
});

// Execute the actual module against a small DOM with a stubbed conversation API.
const editor = document.getElementById('cwEditor');
Object.defineProperty(document.getElementById('cwLanguage'), 'value', {value:'html', writable:true});
editor.selectionStart = 0; editor.selectionEnd = 0;
editor.setSelectionRange = function(a,b) {this.selectionStart=a; this.selectionEnd=b;};
editor.focus = () => {};
for (const el of document.querySelectorAll('*')) el.scrollIntoView = () => {};
const calls = [];
const context = {document, window, URLSearchParams, URL, Blob, AbortController, setTimeout, clearTimeout,
  Event: window.Event, console, fetch: async (...args) => { calls.push(args); return {ok:true, json:async () => ({answer:'테스트 응답', engine:{online:false, engine_name:'테스트 기억 경로'}})}; }};
window.location = {search:''}; window.confirm = () => true;
vm.runInNewContext(source, context);
test('editor and line-by-line rows initialize', () => {
  assert.ok(editor.value.includes('우리 두뇌'));
  assert.equal(document.getElementById('cwExplanation').children.length, editor.value.split('\n').length);
});
test('clicking explanation selects corresponding source line', () => {
  const row = document.getElementById('cwExplanation').children[2]; row.click();
  assert.equal(row.getAttribute('aria-current'), 'true');
  assert.ok(document.getElementById('cwPosition').textContent.includes('3행'));
});
test('expanded workspace can be closed with Escape', () => {
  document.getElementById('cwExpand').click();
  assert.equal(document.getElementById('cwExpand').getAttribute('aria-pressed'), 'true');
  const event = new window.Event('keydown'); event.key = 'Escape'; document.dispatchEvent(event);
  assert.equal(document.getElementById('cwExpand').getAttribute('aria-pressed'), 'false');
});
test('HTML run sets sanitized srcdoc, not host execution', () => {
  document.getElementById('cwRun').click();
  assert.ok(document.getElementById('cwPreview').srcdoc.includes('Content-Security-Policy'));
  assert.ok(document.getElementById('cwResultStatus').textContent.includes('성공이나 코드 안전성 검증은 아닙니다'));
});
test('Python switch preserves HTML draft and does not pretend to execute', () => {
  const language = document.getElementById('cwLanguage');
  language.value = 'python'; language.dispatchEvent(new window.Event('change'));
  assert.ok(editor.value.includes('calculate_total'));
  document.getElementById('cwRun').click();
  assert.ok(document.getElementById('cwResultStatus').textContent.includes('실행 미지원'));
  language.value = 'html'; language.dispatchEvent(new window.Event('change'));
  assert.ok(editor.value.includes('우리 두뇌'));
});
(async () => {
  document.getElementById('cwChatInput').value = '<script>question</script>';
  document.getElementById('cwChatForm').dispatchEvent(new window.Event('submit', {cancelable:true}));
  await new Promise(resolve => setImmediate(resolve));
  test('conversation uses relative API and safely renders text', () => {
    assert.equal(calls[0][0], 'api/chat');
    assert.equal(JSON.parse(calls[0][1].body).question, '<script>question</script>');
    assert.equal(document.querySelectorAll('#cwChatLog script').length, 0);
    assert.ok(document.getElementById('cwChatLog').textContent.includes('테스트 응답'));
    assert.equal(document.getElementById('cwSend').disabled, false);
  });
  document.getElementById('cwIncludeCode').checked = true;
  const beforeCode = editor.value;
  document.getElementById('cwChatInput').value = '이 코드를 설명해줘';
  document.getElementById('cwChatForm').dispatchEvent(new window.Event('submit', {cancelable:true}));
  await new Promise(resolve => setImmediate(resolve));
  test('explicit code attachment reaches API but reply never replaces editor', () => {
    assert.ok(JSON.parse(calls[1][1].body).question.includes(beforeCode));
    assert.equal(editor.value, beforeCode);
  });
  console.log(`${count} tests passed (DOM fixtures; no real browser/network/model execution)`);
})().catch(error => {console.error(error);process.exitCode=1;});
