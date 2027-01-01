// Display-only, restricted Markdown renderer. The answer is still plain text from
// the API; no model-supplied HTML, attributes, or links are interpreted.
export function renderAnswer(text, sources) {
  answer.replaceChildren();
  const byNumber = new Map((sources || []).map(s => [Number(s.evidence_id), s]));

  function cite(parent, number, original) {
    const source = byNumber.get(Number(number));
    if (!source) {
      parent.append(document.createTextNode(original));
      return;
    }
    const button = document.createElement('button');
    button.className = 'cite';
    button.type = 'button';
    button.textContent = '[' + number + ']';
    button.setAttribute('aria-label', 'Read source ' + number);
    button.addEventListener('click', () => {
      document.getElementById('source-dialog-title').textContent = source.document_name || 'Source';
      document.getElementById('source-dialog-meta').textContent =
        'Page ' + (source.page_start ?? 'unknown') + (source.section_title ? ' · ' + source.section_title : '');
      document.getElementById('source-dialog-text').textContent = source.text || '';
      sourceDialog.showModal();
    });
    parent.append(button);
  }

  // Keep citations clickable when they appear in emphasis, list items, or cells.
  // Build elements and text nodes exclusively; never interpret untrusted markup.
  function inline(parent, input) {
    const token = /(\[Evidence[\s\u00a0\u202f]+(\d+)\]|\*\*([^*\n]+)\*\*|__([^_\n]+)__|(?<!\w)\*([^*\n]+)\*(?!\w)|(?<!\w)_([^_\n]+)_(?!\w)|`([^`\n]+)`)/gi;
    let last = 0;
    for (const m of input.matchAll(token)) {
      if (m.index > last) parent.append(document.createTextNode(input.slice(last, m.index)));
      if (m[2]) {
        cite(parent, m[2], m[0]);
      } else if (m[3] || m[4]) {
        const strong = document.createElement('strong');
        inline(strong, m[3] || m[4]);
        parent.append(strong);
      } else if (m[5] || m[6]) {
        const em = document.createElement('em');
        inline(em, m[5] || m[6]);
        parent.append(em);
      } else {
        const code = document.createElement('code');
        code.textContent = m[7];
        parent.append(code);
      }
      last = m.index + m[0].length;
    }
    if (last < input.length) parent.append(document.createTextNode(input.slice(last)));
  }

  // Some models escape Markdown asterisks or separate headings with multiple
  // spaces rather than newlines. Normalize those presentation artefacts only.
  const normalized = String(text || '')
    .replace(/\r\n?/g, '\n')
    .replace(/\\([*_`|])/g, '$1')
    .replace(/ {2,}(?=\*\*\d{1,2}[.)]\s)/g, '\n\n')
    .replace(/(\*\*\d{1,2}[.)][^*\n]{2,90}\*\*) {2,}(?=\S)/g, '$1\n')
    .trim();
  if (!normalized) return;
  const lines = normalized.split('\n');
  const isUnordered = s => /^\s*[-*•]\s+\S/u.test(s);
  const isOrdered = s => /^\s*\d{1,2}[.)]\s+\S/.test(s);
  const tableRow = s => /^\s*\|.*\|\s*$/.test(s);
  const isSeparator = s => /^\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*$/.test(s);
  const cells = s => s.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(c => c.trim());
  const heading = s => /^\s*#{1,4}\s+/.test(s) || /^\s*\*\*\d{1,2}[.)]\s+[^*]+\*\*\s*$/.test(s);

  function add(tag, value, parent = answer) {
    const el = document.createElement(tag);
    if (value !== undefined) inline(el, value);
    parent.append(el);
    return el;
  }

  let i = 0;
  while (i < lines.length) {
    const row = lines[i].trim();
    if (!row) { i++; continue; }

    if (heading(row)) {
      if (row.startsWith('#')) add('h3', row.replace(/^#{1,4}\s+/, ''));
      else add('h3', row.slice(2, -2));
      i++;
      continue;
    }
    if (tableRow(row) && i + 1 < lines.length && isSeparator(lines[i + 1])) {
      const wrap = add('div');
      wrap.className = 'answer-table-wrap';
      const table = add('table', undefined, wrap);
      const head = add('thead', undefined, table);
      const headRow = add('tr', undefined, head);
      for (const cell of cells(row)) add('th', cell, headRow);
      const body = add('tbody', undefined, table);
      i += 2;
      while (i < lines.length && tableRow(lines[i])) {
        const tr = add('tr', undefined, body);
        for (const cell of cells(lines[i])) add('td', cell, tr);
        i++;
      }
      continue;
    }
    if (isUnordered(row) || isOrdered(row)) {
      const ordered = isOrdered(row);
      const list = add(ordered ? 'ol' : 'ul');
      while (i < lines.length) {
        const current = lines[i].trim();
        if (!(ordered ? isOrdered(current) : isUnordered(current))) break;
        add('li', current.replace(ordered ? /^\d{1,2}[.)]\s+/ : /^[-*•]\s+/u, ''), list);
        i++;
      }
      continue;
    }

    // Preserve soft line breaks inside paragraphs without showing Markdown syntax.
    const paragraph = [];
    while (i < lines.length) {
      const current = lines[i].trim();
      if (!current || heading(current) || isUnordered(current) || isOrdered(current) ||
          (tableRow(current) && i + 1 < lines.length && isSeparator(lines[i + 1]))) break;
      paragraph.push(current);
      i++;
    }
    if (paragraph.length) {
      const p = add('p');
      paragraph.forEach((part, idx) => {
        if (idx) p.append(document.createElement('br'));
        inline(p, part);
      });
    } else i++;
  }
}
