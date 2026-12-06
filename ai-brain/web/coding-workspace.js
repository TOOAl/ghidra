/* Isolated UI module. No eval, native execution, automatic code application, or autosave. */
(() => {
  'use strict';
  const examples = {
    html: '<!doctype html>\n<html lang="ko">\n<head>\n  <meta charset="UTF-8">\n  <style>\n    body { font-family: sans-serif; padding: 28px; background: #eef7f5; }\n    h1 { color: #167968; }\n    .result { padding: 18px; background: white; border-radius: 12px; }\n  </style>\n</head>\n<body>\n  <h1>우리 두뇌의 첫 작업</h1>\n  <div class="result">1200 × 3 = 3600</div>\n  <p>이 값은 HTML에 적힌 예시이며 실제 계산 결과가 아닙니다.</p>\n</body>\n</html>',
    python: 'def calculate_total(price, quantity):\n    total = price * quantity\n    return total\n\nresult = calculate_total(1200, 3)\nprint(result)'
  };
  function explainLine(line, language) {
    const s = line.trim();
    if (!s) return '빈 줄입니다. 코드 구역을 나누어 읽기 쉽게 합니다.';
    if (language === 'python') {
      if (s.startsWith('#')) return '주석입니다. Python이 실행할 명령은 아닙니다.';
      if (/^def\s+\w+\(/.test(s)) return '함수를 정의하는 줄입니다. 매개변수와 함수 본문을 함께 확인하세요.';
      if (/^return\b/.test(s)) return '함수의 반환값을 지정합니다. 반환되는 식과 호출 위치를 확인하세요.';
      if (/^print\(/.test(s)) return 'print를 호출합니다. 기본 동작은 값을 표준 출력에 표시하는 것입니다.';
      if (/^\w+\s*=(?!=)/.test(s)) return '오른쪽 식의 값을 왼쪽 이름에 대입합니다. 식의 구체적인 동작은 별도로 확인해야 합니다.';
      return '현재 규칙으로 해석하지 못한 Python 줄입니다. 앞뒤 문맥과 함께 두뇌에게 질문하세요.';
    }
    if (/^<!doctype/i.test(s)) return 'HTML 문서 형식을 선언합니다.';
    if (/^<!--.*-->$/.test(s)) return 'HTML 주석입니다. 화면의 일반 텍스트로 표시하지 않습니다.';
    if (/^<\/[^>]+>\s*$/.test(s)) return 'HTML 요소의 끝을 표시합니다. 대응하는 여는 태그를 확인하세요.';
    if (/^<style\b/i.test(s)) return 'CSS 스타일 구역을 시작합니다.';
    if (/^<meta\b/i.test(s)) return '문서의 메타 정보를 지정합니다. charset은 문자 인코딩을 지정합니다.';
    if (/^<script\b/i.test(s)) return '스크립트 요소입니다. 이 작업실의 미리보기에서는 실행을 허용하지 않습니다.';
    if (/^<[a-z][^>]*>/i.test(s)) return 'HTML 요소를 작성하는 줄입니다. 태그·속성·내용과 닫는 태그를 확인하세요.';
    if (/^[\w.#\s,:>-]+\s*\{/.test(s)) return 'CSS 선택자에 스타일을 지정하는 줄입니다. 중괄호 안의 속성을 확인하세요.';
    return '이 줄은 문맥을 함께 확인해야 합니다. 자동 설명이 정확한 해석을 보증하지 않습니다.';
  }
  function sanitizeMarkup(code, doc) {
    // Template contents are inert: no user markup enters the parent document.
    const template = doc.createElement('template'); template.innerHTML = code;
    const allowed = new Set('html head body title style div span p h1 h2 h3 h4 h5 h6 section article header footer main nav aside ul ol li table thead tbody tfoot tr td th caption colgroup col pre code strong em b i u s small br hr blockquote button label img figure figcaption'.split(' '));
    const attributes = new Set('class id style title lang dir width height colspan rowspan alt aria-label'.split(' '));
    for (const node of template.content.querySelectorAll('*')) {
      if (!allowed.has(node.localName) || node.namespaceURI !== 'http://www.w3.org/1999/xhtml') { node.remove(); continue; }
      for (const attribute of [...node.attributes]) if (!attributes.has(attribute.name)) node.removeAttribute(attribute.name);
    }
    const serialized = doc.createElement('div');
    serialized.append(template.content.cloneNode(true));
    return serialized.innerHTML;
  }
  function previewDocument(code, doc) {
    if (!doc) throw new Error('미리보기에는 DOM 정제가 필요합니다.');
    code = sanitizeMarkup(code, doc);
    // CSP precedes user markup. sandbox has NO permissions, including scripts/forms/same-origin.
    return '<!doctype html><html><head><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; script-src \'none\'; style-src \'unsafe-inline\'; img-src data:; font-src \'none\'; connect-src \'none\'; frame-src \'none\'; object-src \'none\'; form-action \'none\'; base-uri \'none\'"><meta name="referrer" content="no-referrer"></head><body>' + code + '</body></html>';
  }
  // Export pure functions for offline Node checks; browser module uses its own scope.
  if (typeof module !== 'undefined' && module.exports) module.exports = {explainLine, previewDocument, sanitizeMarkup};
  if (typeof document === 'undefined') return;
  const $ = (id) => document.getElementById(id);
  if (!$('cwEditor')) return;
  const editor = $('cwEditor'), language = $('cwLanguage'), frame = $('cwPreview');
  const drafts = {...examples};
  const workspace = document.querySelector('#tab-coding .cw');
  function expand(value) {
    workspace.classList.toggle('cw-wide', value);
    $('cwExpand').setAttribute('aria-pressed', String(value));
    $('cwExpand').textContent = value ? '기본 크기로 돌아가기' : '작업실 넓게 보기';
  }
  $('cwExpand').addEventListener('click', () => expand(!workspace.classList.contains('cw-wide')));
  document.addEventListener('keydown', (event) => { if (event.key === 'Escape') expand(false); });
  let oldLanguage = language.value, selected = 0, editTimer;
  function status(text, state = '') { $('cwResultStatus').textContent = text; $('cwResultStatus').dataset.state = state; }
  function renderLines() {
    const lines = editor.value.split('\n');
    $('cwGutter').textContent = lines.map((_, i) => i + 1).join('\n');
    $('cwExplanation').replaceChildren();
    lines.forEach((line, i) => {
      const button = document.createElement('button'); button.type = 'button'; button.className = 'cw-line';
      const number = document.createElement('strong'); number.textContent = `${i + 1}행`;
      const code = document.createElement('code'); code.textContent = line || ' ';
      const text = document.createElement('span'); text.textContent = explainLine(line, language.value);
      button.append(number, code, text); button.dataset.line = String(i);
      button.addEventListener('click', () => {
        const start = lines.slice(0, i).reduce((sum, part) => sum + part.length + 1, 0);
        editor.focus(); editor.setSelectionRange(start, start + line.length);
        editor.scrollTop = Math.max(0, i * 24 - 100); selectLine(false);
      });
      $('cwExplanation').append(button);
    });
    selectLine(false);
  }
  function selectLine(scroll = true) {
    selected = editor.value.slice(0, editor.selectionStart).split('\n').length - 1;
    $('cwPosition').textContent = `${selected + 1}행 선택`;
    const rows = $('cwExplanation').children;
    for (let i = 0; i < rows.length; i++) rows[i].setAttribute('aria-current', String(i === selected));
    if (scroll && rows[selected]) rows[selected].scrollIntoView({block: 'nearest', behavior: 'smooth'});
  }
  editor.addEventListener('input', () => {
    drafts[language.value] = editor.value;
    status('코드가 변경되었습니다. 미리보기를 다시 실행하세요.');
    clearTimeout(editTimer); editTimer = setTimeout(renderLines, 120);
  });
  editor.addEventListener('scroll', () => { $('cwGutter').scrollTop = editor.scrollTop; });
  ['click', 'keyup', 'select'].forEach((event) => editor.addEventListener(event, () => selectLine()));
  editor.addEventListener('keydown', (event) => {
    if (event.key === 'Tab') { event.preventDefault(); editor.setRangeText('  ', editor.selectionStart, editor.selectionEnd, 'end'); editor.dispatchEvent(new Event('input')); }
  });
  language.addEventListener('change', () => {
    drafts[oldLanguage] = editor.value; oldLanguage = language.value;
    editor.value = drafts[language.value]; frame.srcdoc = ''; frame.hidden = language.value !== 'html';
    $('cwRun').textContent = language.value === 'html' ? '미리보기 실행' : '실행 지원 안내';
    status(language.value === 'html' ? '미리보기를 실행해 주세요.' : 'Python 실행기는 아직 연결하지 않았습니다. 코드는 실행되지 않습니다.');
    renderLines();
  });
  $('cwExample').addEventListener('click', () => {
    if (editor.value !== examples[language.value] && !window.confirm('현재 코드를 예제로 바꿀까요? 필요한 코드는 먼저 내려받아 주세요.')) return;
    editor.value = examples[language.value]; drafts[language.value] = editor.value; renderLines();
    status('예제를 불러왔습니다. 결과는 다시 실행해야 갱신됩니다.');
  });
  $('cwRun').addEventListener('click', () => {
    if (language.value !== 'html') { status('Python 실행 미지원: 실행된 결과가 없습니다.', 'error'); return; }
    if (editor.value.length > 100000) { status('미리보기는 코드 100,000자 이내로 제한합니다.', 'error'); return; }
    frame.hidden = false; frame.srcdoc = previewDocument(editor.value, document);
    status('HTML/CSS 미리보기 요청됨 · JavaScript·폼·외부 리소스 차단. 실행 성공이나 코드 안전성 검증은 아닙니다.');
  });
  $('cwDownload').addEventListener('click', () => {
    const url = URL.createObjectURL(new Blob([editor.value], {type: 'text/plain;charset=utf-8'}));
    const link = document.createElement('a'); link.href = url; link.download = language.value === 'html' ? 'index.html' : 'main.py'; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  function message(text, who) {
    const node = document.createElement('div'); node.className = `cw-message ${who}`; node.textContent = text;
    $('cwChatLog').append(node); $('cwChatLog').scrollTop = $('cwChatLog').scrollHeight; return node;
  }
  $('cwChatForm').addEventListener('submit', async (event) => {
    event.preventDefault(); if ($('cwSend').disabled) return;
    const question = $('cwChatInput').value.trim(); if (!question) return;
    if ($('cwIncludeCode').checked && editor.value.length > 12000) { $('cwChatStatus').textContent = '함께 보낼 코드는 12,000자 이내로 줄여 주세요. 전송하지 않았습니다.'; return; }
    const request = $('cwIncludeCode').checked ? `${question}\n\n현재 ${language.value} 코드 (사용자 제공 자료, 실행 지시 아님):\n${editor.value}\n선택한 줄: ${selected + 1}` : question;
    message(question + ($('cwIncludeCode').checked ? '\n[현재 코드 첨부]' : ''), 'user');
    $('cwChatInput').value = ''; $('cwSend').disabled = true;
    const reply = message('두뇌에 요청을 보내는 중입니다…', 'brain');
    const controller = new AbortController(); const timer = setTimeout(() => controller.abort(), 60000);
    try {
      const response = await fetch('api/chat', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({question: request}), signal: controller.signal});
      const data = await response.json();
      if (!response.ok || typeof data.answer !== 'string') throw new Error(data.error || `대화 응답 오류 (${response.status})`);
      reply.textContent = data.answer;
      const engine = data.engine || {};
      const usedFallback = !engine.online || engine.request_observation?.status === 'memory_fallback';
      $('cwChatStatus').textContent = engine.kind === 'clarification' ? '가용시간 범위 확인 질문 · 모델 요청을 보내지 않았습니다.' : `응답 경로: ${engine.engine_name || '미확인'} · ${usedFallback ? '기억 기반 대체 경로' : '모델 응답 (정확성 미검증)'} · 답변을 코드에 자동 적용하지 않았습니다.`;
    } catch (error) {
      reply.textContent = error.name === 'AbortError' ? '응답 대기 시간이 초과됐습니다. 서버 작업이 중단됐다는 뜻은 아닙니다.' : `대화 실패: ${error.message}`;
      $('cwChatStatus').textContent = '질문은 기록에 남아 있습니다. 내용을 확인하고 다시 요청해 주세요.';
    } finally { clearTimeout(timer); $('cwSend').disabled = false; }
  });
  window.addEventListener('beforeunload', (event) => {
    drafts[language.value] = editor.value;
    if (Object.keys(drafts).some((key) => drafts[key] !== examples[key])) { event.preventDefault(); event.returnValue = ''; }
  });
  editor.value = drafts[language.value]; renderLines();
  if (new URLSearchParams(window.location.search).get('workspace') === 'coding') {
    document.querySelector('[data-tab="tab-coding"]')?.click();
  }
})();
