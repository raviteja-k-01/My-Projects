import test from 'node:test';
import assert from 'node:assert/strict';
import worker, { normalizeCitations, hasAllowedCitations } from '../src/worker.mjs';

const row = { point_id: 1, chunk_id: 'IAM-1', text: 'User access is removed on separation.',
  payload_json: JSON.stringify({ document_name: 'Access Policy', document_id: 'iam', page_start: 3 }) };
function environment() {
  return {
    TURNSTILE_SITE_KEY: 'site', TURNSTILE_SECRET: 'secret',
    GEMINI_API_KEY: 'stub', GROQ_API_KEY: 'stub', GROQ_MODEL: 'openai/gpt-oss-120b',
    VECTORIZE: { async query() { return { matches: [{ id: '1' }] }; } },
    DB: { prepare(sql) { return { bind() { return {
      async all() { if (sql.includes('chunks_fts') || sql.includes('WHERE point_id IN')) return { results: [row] }; throw Error(sql); },
      async first() { return null; }, async run() { return { success: true }; },
    }; } }; } },
  };
}
const ask = () => new Request('https://example.com/api/ask', {
  method: 'POST', headers: { 'Content-Type': 'application/json', Origin: 'https://example.com' },
  body: JSON.stringify({ question: 'What happens to user access after separation?', turnstile_token: 'fake-token' }),
});
async function withStub(completions, callback) {
  const previous = globalThis.fetch;
  let groqCalls = 0;
  try {
    globalThis.fetch = async (url) => {
      const address = String(url);
      if (address.includes('siteverify')) return Response.json({ success: true, hostname: 'example.com', action: 'rag_ask' });
      if (address.includes(':embedContent')) return Response.json({ embedding: { values: Array(768).fill(0.03) } });
      if (address.includes('/chat/completions')) {
        const entry = completions[groqCalls++] ?? completions.at(-1);
        return entry === '503' ? new Response('', { status: 503 }) : Response.json({
          choices: [{ message: { content: entry }, finish_reason: 'stop' }],
        });
      }
      throw Error('Unexpected fetch: ' + address);
    };
    await callback(() => groqCalls);
  } finally { globalThis.fetch = previous; }
}

test('normalize bracket formats without fabricating a citation number', () => {
  assert.equal(normalizeCitations('Access is removed. [1]', 2), 'Access is removed. [Evidence 1]');
  assert.equal(normalizeCitations('Access is removed. [Evidence\u202f2]', 2), 'Access is removed. [Evidence 2]');
  assert.equal(normalizeCitations('Access is removed. 【Source #2】', 2), 'Access is removed. [Evidence 2]');
  assert.equal(normalizeCitations('Some claim [Evidence 3] another [1]', 2), null);
  assert.equal(normalizeCitations('Some claim [Evidence 1, 2]', 2), null);
  assert.equal(normalizeCitations('Some claim', 2), null);
  assert.equal(hasAllowedCitations('Some claim [Evidence 3]', 2), false);
});

test('a bare numeric citation is normalized and accepted on the first call', async () => {
  await withStub(['Account access ends. [1]'], async calls => {
    const result = await (await worker.fetch(ask(), environment())).json();
    assert.equal(result.answer_status, 'ai_generated_not_human_verified');
    assert.match(result.answer, /\[Evidence 1\]/);
    assert.equal(calls(), 1);
  });
});

test('missing citations trigger one evidence-grounded regeneration', async () => {
  await withStub(['Account access ends.', 'Account access must end. [Evidence 1]'], async calls => {
    const result = await (await worker.fetch(ask(), environment())).json();
    assert.equal(result.answer_status, 'ai_generated_not_human_verified');
    assert.equal(result.answer, 'Account access must end. [Evidence 1]');
    assert.equal(calls(), 2);
  });
});

test('two invalid responses remain unverified instead of inventing citations', async () => {
  await withStub(['Unsupported claim [Evidence 99]', 'Unsupported claim'], async calls => {
    const result = await (await worker.fetch(ask(), environment())).json();
    assert.equal(result.answer_status, 'sources_only_unverified');
    assert.equal(result.answer, '');
    assert.equal(calls(), 2);
  });
});

test('Groq HTTP failure does not trigger a retry', async () => {
  await withStub(['503'], async calls => {
    const result = await (await worker.fetch(ask(), environment())).json();
    assert.equal(result.answer_status, 'sources_only_unverified');
    assert.equal(calls(), 1);
  });
});
