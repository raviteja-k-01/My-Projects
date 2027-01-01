import test from 'node:test';
import assert from 'node:assert/strict';
import worker, { ftsQuery, fuseRanks, hasAllowedCitations } from '../src/worker.mjs';
import { clientJs, css, html } from '../src/ui.mjs';

const rows = [
  { point_id: 1, chunk_id: 'doc-1', text: 'Policy access requires manager approval before granting privileges.', payload_json: JSON.stringify({ document_name: 'Access Policy', document_id: 'access', page_start: 2, section_title: 'Approvals' }) },
  { point_id: 2, chunk_id: 'doc-2', text: 'Access must be revoked when employment ends.', payload_json: JSON.stringify({ document_name: 'Access Policy', document_id: 'access', page_start: 3 }) },
];

function fakeDB() {
  const sessions = new Map();
  return {
    sessions,
    prepare(sql) {
      return {
        bind(...args) {
          return {
            async all() {
              if (sql.includes('FROM chunks_fts')) return { results: rows };
              if (sql.includes('WHERE point_id IN')) return { results: rows.filter(r => args.includes(r.point_id)) };
              throw new Error('Unexpected all query: ' + sql);
            },
            async first() {
              if (sql.startsWith('SELECT remaining FROM rag_verification_sessions')) {
                const s = sessions.get(args[0]);
                return s && s.expires_at > args[1] && s.remaining > 0 ? { remaining: s.remaining } : null;
              }
              if (sql.startsWith('UPDATE rag_verification_sessions')) {
                const s = sessions.get(args[0]);
                if (!s || s.expires_at <= args[1] || s.remaining <= 0) return null;
                s.remaining -= 1;
                return { remaining: s.remaining };
              }
              throw new Error('Unexpected first query: ' + sql);
            },
            async run() {
              if (sql.startsWith('INSERT INTO rag_verification_sessions')) {
                sessions.set(args[0], { expires_at: args[1], remaining: args[2], created_at: args[3] });
                return { success: true };
              }
              if (sql.startsWith('DELETE FROM rag_verification_sessions')) {
                for (const [key, value] of sessions.entries()) {
                  if (value.expires_at <= args[0]) sessions.delete(key);
                }
                return { success: true };
              }
              throw new Error('Unexpected run query: ' + sql);
            },
          };
        },
      };
    },
  };
}

function fakeEnv() {
  return {
    DB: fakeDB(),
    VECTORIZE: { async query(values, opts) { assert.equal(values.length, 768); assert.equal(opts.topK, 20); return { matches: [{ id: '1' }, { id: '2' }] }; } },
    TURNSTILE_SITE_KEY: 'site', TURNSTILE_SECRET: 'secret', GEMINI_API_KEY: 'gemini-test', GROQ_API_KEY: 'groq-test',
    GROQ_MODEL: 'openai/gpt-oss-120b',
  };
}

function req(question = 'What is the policy for access?', cookie = '', token = 'captcha') {
  return new Request('https://example.com/api/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Origin: 'https://example.com', ...(cookie ? { Cookie: cookie } : {}) },
    body: JSON.stringify({ question, turnstile_token: token }),
  });
}

function stubFetch({ embedFails = false, groqFails = false, invalidCitation = false, hostname = 'example.com' } = {}) {
  const oldFetch = globalThis.fetch;
  let challenges = 0;
  globalThis.fetch = async (url, options) => {
    const address = String(url);
    if (address.includes('siteverify')) {
      challenges++;
      return Response.json({ success: true, hostname, action: 'rag_ask' });
    }
    if (address.includes(':embedContent')) {
      const input = JSON.parse(options.body);
      assert.match(input.content.parts[0].text, /^task: question answering \| query: /);
      assert.equal(input.output_dimensionality, 768);
      return embedFails ? new Response('unavailable', { status: 503 }) : Response.json({ embedding: { values: new Array(768).fill(0.01) } });
    }
    if (address.includes('/chat/completions')) {
      const input = JSON.parse(options.body);
      assert.equal(input.model, 'openai/gpt-oss-120b');
      assert.equal(input.reasoning_effort, 'low');
      assert.match(input.messages[1].content, /\[Evidence 1\]/);
      return groqFails ? new Response('unavailable', { status: 503 }) :
        Response.json({ choices: [{ message: { content: invalidCitation ? 'Approval [Evidence 500]' : 'Manager approval is required. [Evidence 1]' }, finish_reason: 'stop' }] });
    }
    throw new Error('Unexpected upstream URL: ' + address);
  };
  return { restore() { globalThis.fetch = oldFetch; }, get challenges() { return challenges; } };
}

function cookieFrom(response) {
  return response.headers.get('Set-Cookie')?.split(';')[0] || '';
}

test('FTS5 escaping quotes raw terms', () => {
  assert.equal(ftsQuery('What does "policy" OR near:evil mean?'), '"policy" OR "or" OR "near" OR "evil" OR "mean"');
  assert.equal(ftsQuery(''), '');
  assert.equal(ftsQuery('manager approval'), '"manager" OR "approval"');
});

test('RRF favors passages in both rankings', () => {
  const ranked = fuseRanks(['1', '2'], ['2', '3']);
  assert.equal(ranked[0].id, '2');
  assert.deepEqual(ranked[0].methods, ['semantic', 'keyword']);
});

test('Invalid citations are rejected', () => {
  assert.equal(hasAllowedCitations('A claim [Evidence 1]', 2), true);
  assert.equal(hasAllowedCitations('A claim', 2), false);
  assert.equal(hasAllowedCitations('A claim [Evidence 30]', 2), false);
});

test('Home removes recruiter badge and stats; missing protection fails closed', async () => {
  const home = await worker.fetch(new Request('https://example.com/'), {});
  assert.equal(home.status, 200);
  const html = await home.text();
  assert.match(html, /Verification is not configured/);
  assert.match(html, /Workplace policies,/);
  assert.doesNotMatch(html, /Evidence passages|Retrieved sources only|<span class="eyebrow">ANSWER|Hybrid retrieval/);
  assert.match(html, /<dialog id="source-dialog"/);
  assert.doesNotMatch(html, /RECRUITER DEMO|1,985 indexed passages|12<\/b>/);
  const check = await worker.fetch(new Request('https://example.com/health'), {});
  assert.equal((await check.json()).protected, false);
  const fail = await worker.fetch(req(), { DB: fakeDB(), VECTORIZE: fakeEnv().VECTORIZE });
  assert.equal(fail.status, 503);
});

test('Turnstile hostname mismatch rejects access and never writes session', async () => {
  const stub = stubFetch({ hostname: 'attacker.com' });
  const env = fakeEnv();
  try {
    const response = await worker.fetch(req(), env);
    assert.equal(response.status, 403);
    assert.equal(env.DB.sessions.size, 0);
  } finally { stub.restore(); }
});

test('One Turnstile verification allows five questions, then requires another', async () => {
  const stub = stubFetch();
  const env = fakeEnv();
  try {
    const first = await worker.fetch(req(), env);
    assert.equal(first.status, 200);
    const setCookie = first.headers.get('Set-Cookie');
    assert.match(setCookie, /HttpOnly; Secure; SameSite=Strict; Path=\/; Max-Age=1200/);
    const cookie = cookieFrom(first);
    assert.match(cookie, /^rag_v1_session=/);
    assert.equal((await first.json()).remaining_questions, 4);
    assert.equal(stub.challenges, 1);
    assert.equal(env.DB.sessions.size, 1);
    assert.doesNotMatch([...env.DB.sessions.keys()][0], /rag_v1_session/);

    let check = await worker.fetch(new Request('https://example.com/api/session', { headers: { Cookie: cookie } }), env);
    assert.deepEqual(await check.json(), { active: true, remaining_questions: 4 });

    for (let expected = 3; expected >= 0; expected--) {
      const response = await worker.fetch(req('What is the policy for access?', cookie, ''), env);
      assert.equal(response.status, 200);
      assert.equal((await response.json()).remaining_questions, expected);
    }
    assert.equal(stub.challenges, 1);
    check = await worker.fetch(new Request('https://example.com/api/session', { headers: { Cookie: cookie } }), env);
    assert.deepEqual(await check.json(), { active: false, remaining_questions: 0 });
    const exhausted = await worker.fetch(req('What is the policy for access?', cookie, ''), env);
    assert.equal(exhausted.status, 403);
    assert.equal(stub.challenges, 1);
    const renewed = await worker.fetch(req('What is the policy for access?', cookie, 'new-valid-captcha'), env);
    assert.equal(renewed.status, 200);
    assert.equal(stub.challenges, 2);
  } finally { stub.restore(); }
});

test('Gemini failure falls back to D1; Groq failure labels sources unverified', async () => {
  const stub = stubFetch({ embedFails: true, groqFails: true });
  try {
    const response = await worker.fetch(req(), fakeEnv());
    const data = await response.json();
    assert.equal(data.retrieval_mode, 'keyword_fallback');
    assert.equal(data.answer_status, 'sources_only_unverified');
    assert.equal(data.remaining_questions, 4);
    assert.equal(data.sources.length, 2);
  } finally { stub.restore(); }
});

test('Invalid AI citation is downgraded, not presented as verified', async () => {
  const stub = stubFetch({ invalidCitation: true });
  try {
    const response = await worker.fetch(req(), fakeEnv());
    const data = await response.json();
    assert.equal(data.answer_status, 'sources_only_unverified');
    assert.equal(data.remaining_questions, 4);
  } finally { stub.restore(); }
});


test('Minimal answer UI is valid JS and cites original passages on demand', () => {
  assert.doesNotThrow(() => new Function(clientJs));
  assert.match(clientJs, /sourceDialog\.showModal\(\)/);
  assert.match(clientJs, /renderAnswer\(data\.answer/);
  assert.doesNotMatch(html('test-public-key'), /Retrieved sources only|Evidence passages|POLICY INTELLIGENCE/);
});


test('Brand uses requested name across header and browser title', () => {
  const page = html('test-public-key');
  assert.match(page, /<span>Enterprise Rag Assistant<\/span>/);
  assert.match(page, /<title>Enterprise Rag Assistant \| Workplace Policies<\/title>/);
  assert.doesNotMatch(page, /POLICY GUIDE|Policy Guide/);
});

test('Answer guidance adapts to question scope and preserves evidence grounding', async () => {
  const oldFetch = globalThis.fetch;
  let systemPrompt = '';
  const upstream = stubFetch();
  // Wrap upstream stub so we can inspect the generation request without changing test behavior.
  const forwarded = globalThis.fetch;
  globalThis.fetch = async (url, options) => {
    if (String(url).includes('/chat/completions')) {
      const body = JSON.parse(options.body);
      systemPrompt = body.messages[0].content;
      assert.equal(body.max_completion_tokens, 2400);
    }
    return forwarded(url, options);
  };
  try {
    const response = await worker.fetch(req('Explain all conditions and exceptions in the policy'), fakeEnv());
    assert.equal(response.status, 200);
    assert.equal((await response.json()).answer_status, 'ai_generated_not_human_verified');
    assert.match(systemPrompt, /Match the depth to the actual question AND what the evidence can support/);
    assert.match(systemPrompt, /For a straightforward factual question, a brief direct answer is enough/);
    assert.match(systemPrompt, /For a broad, multi-part, comparative, procedural, or explicitly detailed question/);
    assert.match(systemPrompt, /Place \[Evidence N\] immediately after each material policy claim/);
    assert.doesNotMatch(systemPrompt, /under 65 words|For multi-part questions, give a short paragraph/);
  } finally { upstream.restore(); globalThis.fetch = oldFetch; }
});


test('Per-stage latency is present and nonnegative on successful answers', async () => {
  const stub = stubFetch();
  try {
    const response = await worker.fetch(req(), fakeEnv());
    const data = await response.json();
    assert.equal(data.answer_status, 'ai_generated_not_human_verified');
    for (const key of ['access_ms', 'keyword_ms', 'embedding_ms', 'vectorize_ms',
      'source_lookup_ms', 'generation_ms', 'worker_total_ms']) {
      assert.ok(Number.isFinite(data.timing_ms[key]), key + ' must be a number');
      assert.ok(data.timing_ms[key] >= 0, key + ' must not be negative');
    }
  } finally { stub.restore(); }
});

test('Latency does not manufacture stages that were skipped by embedding failure', async () => {
  const stub = stubFetch({ embedFails: true, groqFails: true });
  try {
    const response = await worker.fetch(req(), fakeEnv());
    const data = await response.json();
    assert.equal(data.answer_status, 'sources_only_unverified');
    assert.ok(Number.isFinite(data.timing_ms.embedding_ms));
    assert.equal(data.timing_ms.vectorize_ms, null);
    assert.equal(data.timing_ms.source_lookup_ms, null);
    assert.ok(Number.isFinite(data.timing_ms.generation_ms));
    assert.ok(Number.isFinite(data.timing_ms.worker_total_ms));
  } finally { stub.restore(); }
});

test('Premium black-and-red UI shows measured latency beneath the answer', () => {
  const page = html('site');
  assert.match(page, /id="timing"/);
  assert.match(page, /id="answer"[\s\S]*id="timing"/);
  assert.match(css, /--bg:#08090c/);
  assert.match(css, /--accent:#ff5367/);
  assert.match(clientJs, /performance\.now\(\) - requestStarted/);
  assert.match(clientJs, /\['Gemini', 'embedding_ms'\]/);
  assert.match(clientJs, /\['Groq', 'generation_ms'\]/);
  assert.match(clientJs, /Skipped stage: no fake 0ms measurement/);
  assert.doesNotThrow(() => new Function(clientJs));
});

// Real conversational quick paths must never invent an evidence-backed answer,
// spend a verification credit, or call an external AI service.
test('Simple greetings bypass verification, retrieval and generation', async () => {
  const env = fakeEnv();
  const oldFetch = globalThis.fetch;
  let externalCalls = 0;
  globalThis.fetch = async () => { externalCalls++; throw new Error('No external calls expected'); };
  try {
    const response = await worker.fetch(req("hi what's up?", '', ''), env);
    assert.equal(response.status, 200);
    const data = await response.json();
    assert.equal(data.answer_status, 'direct_response');
    assert.match(data.answer, /^Hi!/);
    assert.deepEqual(data.sources, []);
    assert.equal(data.retrieval_mode, 'not_needed');
    assert.equal(data.timing_ms.embedding_ms, null);
    assert.equal(data.timing_ms.generation_ms, null);
    assert.equal(env.DB.sessions.size, 0);
    assert.equal(externalCalls, 0);
    assert.equal(response.headers.get('Set-Cookie'), null);
  } finally { globalThis.fetch = oldFetch; }
});

test('Obvious off-topic questions return bounded scope explanation without AI', async () => {
  const env = fakeEnv();
  const oldFetch = globalThis.fetch;
  globalThis.fetch = async () => { throw new Error('Should not need provider'); };
  try {
    const response = await worker.fetch(req('Tell me a joke', '', ''), env);
    assert.equal(response.status, 200);
    const data = await response.json();
    assert.equal(data.answer_status, 'direct_response');
    assert.match(data.answer, /workplace policies/);
    assert.deepEqual(data.sources, []);
    assert.equal(env.DB.sessions.size, 0);
  } finally { globalThis.fetch = oldFetch; }
});

test('Mixed greetings and workplace policy questions are never routed as smalltalk', async () => {
  const { classifyQuickIntent } = await import('../src/quick-intent.mjs');
  assert.equal(classifyQuickIntent('Hi, what is the access revocation policy?').kind, 'policy');
  assert.equal(classifyQuickIntent('Hey, what about employee leave rules?').kind, 'policy');
  assert.equal(classifyQuickIntent('Good morning, tell me about offboarding').kind, 'policy');
  assert.equal(classifyQuickIntent('What is the policy on weather alerts?').kind, 'policy');
  assert.equal(classifyQuickIntent('hi whats up?').kind, 'greeting');
  assert.equal(classifyQuickIntent('Thank you!').kind, 'greeting');
  assert.equal(classifyQuickIntent('How is the weather in Hyderabad?').kind, 'out_of_scope');
  const env = fakeEnv();
  const stub = stubFetch();
  try {
    const response = await worker.fetch(req('Hi, what is the access revocation policy?'), env);
    const data = await response.json();
    assert.equal(data.answer_status, 'ai_generated_not_human_verified');
    assert.equal(stub.challenges, 1);
  } finally { stub.restore(); }
});

test('UI enables the Get answer button for known smalltalk without CAPTCHA', () => {
  assert.match(clientJs, /classifyQuickIntent\(question\)/);
  assert.match(clientJs, /challenge\.hidden = hasSession\(\) \|\| quick/);
  assert.match(clientJs, /data\.answer_status === 'direct_response'/);
  assert.doesNotThrow(() => new Function(clientJs));
});
