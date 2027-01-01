import { classifyQuickIntent } from './quick-intent.mjs';
import { renderAnswer } from './answer-format.mjs';
function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

export function html(siteKey) {
  const challenge = siteKey
    ? `<div id="turnstile" class="cf-turnstile" data-sitekey="${escapeHtml(siteKey)}" data-action="rag_ask" data-callback="onChallenge" data-expired-callback="onChallengeExpired" data-error-callback="onChallengeExpired"></div>`
    : `<p class="setup-alert">Verification is not configured. Questions are unavailable.</p>`;
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Clear answers to workplace policy questions, backed by source documents.">
<title>Enterprise Rag Assistant | Workplace Policies</title><link rel="stylesheet" href="/style.css?v=7">
<script defer src="/app.js?v=7-namefix"></script>${siteKey ? '<script async defer src="https://challenges.cloudflare.com/turnstile/v0/api.js"></script>' : ''}
</head><body>
<div class="shell">
<header class="top"><div class="brand"><span class="logo" aria-hidden="true">◈</span><span>Enterprise Rag Assistant</span></div></header>
<main><section class="intro"><h1>Workplace policies,<br><em>explained.</em></h1>
<p>Ask about workplace rules, responsibilities, or procedures.</p></section>
<section class="workspace"><form id="ask"><label for="question">Your question</label><textarea id="question" maxlength="400" rows="3" placeholder="What happens when an employee leaves the company?" required></textarea>
<div class="formbottom"><div class="challenge">${challenge}</div><button id="submit" type="submit" disabled>Get answer <span aria-hidden="true">→</span></button></div></form>
<div id="status" role="status" aria-live="polite"></div>
<section id="result" aria-label="Answer" hidden><div id="answer" class="answer" aria-live="polite"></div><div id="timing" class="timing" aria-label="Response timing" hidden></div></section>
</section></main>
<footer>Fictional policy documents. Answers may contain errors; select a citation to check its source.</footer>
</div>
<dialog id="source-dialog" aria-labelledby="source-dialog-title"><div class="dialog-head"><h2 id="source-dialog-title">Source</h2><button id="close-source" type="button">Close <span aria-hidden="true">×</span></button></div><div id="source-dialog-meta" class="source-meta"></div><div id="source-dialog-text" class="source-text"></div></dialog>
</body></html>`;
}

export const css = `
:root{color-scheme:dark;--bg:#08090c;--panel:#141318;--panel-2:#19141b;--line:#33272d;--text:#f5f2f3;--muted:#ada1a8;--accent:#ff5367;--accent-bright:#ff7686;--accent-dim:#9e3346}
*{box-sizing:border-box}
html{min-height:100%}
body{min-height:100vh;margin:0;color:var(--text);font-family:Inter,ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif;line-height:1.6;background:radial-gradient(ellipse 660px 380px at 82% 3%,#4a152341,transparent 78%),radial-gradient(ellipse 700px 500px at -18% 56%,#420b1b2c,transparent 78%),linear-gradient(180deg,#101016 0%,#08090c 68%)}
body::before{content:'';position:fixed;inset:0;z-index:-1;pointer-events:none;background:linear-gradient(120deg,transparent 0%,#be294109 40%,transparent 60%)}
.shell{max-width:870px;margin:0 auto;padding:0 27px}.top{height:88px;display:flex;align-items:center;border-bottom:1px solid #33242b66}
.brand{font-size:13px;letter-spacing:.105em;text-transform:uppercase;font-weight:760;display:flex;align-items:center;gap:13px;color:#f2ecf0}
.logo{display:inline-flex;align-items:center;justify-content:center;width:36px;height:36px;border:1px solid #a63a4d91;border-radius:11px;background:linear-gradient(135deg,#46172588,#161217);color:var(--accent);font-size:25px;box-shadow:0 0 25px #b3284416}
main{padding:65px 0 78px}.intro{margin-bottom:36px}.intro h1{font-size:clamp(40px,6.5vw,62px);font-weight:760;letter-spacing:-.058em;line-height:1.09;margin:0 0 19px;text-wrap:balance}.intro em{font-style:normal;background:linear-gradient(95deg,#ff586b,#f1a2ae);-webkit-background-clip:text;background-clip:text;color:transparent}.intro p{font-size:16px;color:#bab0b6;margin:0;max-width:620px}
.workspace{position:relative;overflow:hidden;background:linear-gradient(145deg,#1e1921 0%,#151319 52%,#111116 100%);border:1px solid #4b303a;border-radius:20px;padding:31px;box-shadow:0 26px 75px #0007,0 0 45px #a5243710}
.workspace::before{content:'';position:absolute;inset:0 0 auto;height:1px;background:linear-gradient(90deg,transparent,#fb4f657d,transparent)}
form label{display:block;color:#e6dde1;font-size:13px;font-weight:720;margin-bottom:11px;letter-spacing:.015em}
textarea{display:block;width:100%;padding:17px 18px;border:1px solid #53414a;background:#0c0c11;border-radius:12px;min-height:106px;resize:vertical;font:inherit;color:var(--text);outline:none;transition:border-color .18s,box-shadow .18s}
textarea:focus{border-color:#fa6375;box-shadow:0 0 0 3px #e72f4c23}textarea::placeholder{color:#94858c}
.formbottom{display:flex;justify-content:space-between;align-items:center;gap:16px;margin-top:20px;flex-wrap:wrap}
.challenge{min-height:28px}.setup-alert{color:#ffbec8;font-size:12px;margin:0}
button{background:linear-gradient(115deg,#ff5368,#d8324f);border:1px solid #ff6b7b44;border-radius:11px;color:#fff;font:inherit;font-size:13px;font-weight:770;padding:13px 22px;cursor:pointer;box-shadow:0 8px 26px #d72d472e;transition:transform .15s,filter .15s,box-shadow .15s}
button:hover:not(:disabled){transform:translateY(-1px);filter:brightness(1.1);box-shadow:0 12px 30px #d72d473a}button:disabled{opacity:.5;cursor:not-allowed;box-shadow:none}button span{margin-left:8px}
#status{font-size:13px;color:var(--muted);margin-top:13px}#status:empty{display:none}
#result{border-top:1px solid #45313b;margin-top:26px;padding-top:26px}.answer{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.85;font-size:16px;color:#f1eaf0}

.answer{white-space:normal}
.answer>p{margin:0 0 1em}
.answer>p:last-child{margin-bottom:0}
.answer h3{font-size:1.05em;line-height:1.45;letter-spacing:0;margin:1.3em 0 .55em;color:#fff}
.answer h3:first-child{margin-top:0}
.answer ul,.answer ol{margin:.35em 0 1em;padding-left:1.55em}
.answer li{margin:.3em 0;padding-left:.1em}
.answer strong{font-weight:740;color:#fff}
.answer em{font-style:italic}
.answer code{font-size:.9em;padding:1px 4px;border-radius:4px;background:#35252c}
.answer-table-wrap{max-width:100%;overflow-x:auto;margin:1em 0;border:1px solid #543841;border-radius:9px}
.answer table{width:100%;border-collapse:collapse;min-width:410px;font-size:.87em;line-height:1.55}
.answer th,.answer td{text-align:left;vertical-align:top;padding:10px 12px;border-bottom:1px solid #442f37}
.answer th{font-weight:700;background:#2a1b24;color:#fff}
.answer tbody tr:last-child td{border-bottom:0}
.cite{background:transparent;border:0;padding:0 2px;margin:0;color:#ff8795;font:inherit;font-size:.8em;text-decoration:underline;text-underline-offset:3px;vertical-align:baseline;box-shadow:none}.cite:hover,.cite:focus-visible{color:#ffbbc3;transform:none;box-shadow:none}
.timing{margin-top:27px;padding:16px 18px;border:1px solid #48303a;border-radius:13px;background:linear-gradient(120deg,#2817207d,#151217bd)}
.timing-top{display:flex;justify-content:space-between;gap:14px;align-items:baseline}.timing-title{color:#bbaab2;font-size:10px;font-weight:790;letter-spacing:.15em;text-transform:uppercase}.timing-total{color:#ff8998;font-size:19px;line-height:1.2;font-weight:760;font-variant-numeric:tabular-nums}.timing-note{color:#9e919a;font-size:11px;margin-top:3px}
.timing-stages{display:flex;gap:7px 17px;flex-wrap:wrap;margin-top:13px;padding-top:12px;border-top:1px solid #51333d77;color:#b3a7ae;font-size:11px}.timing-stages span{white-space:nowrap}.timing-stages b{color:#e8dfe4;font-weight:650;font-variant-numeric:tabular-nums;margin-left:4px}
footer{color:#94878e;font-size:11px;padding:0 0 35px}dialog{width:min(610px,calc(100% - 28px));max-height:80vh;overflow:auto;background:#19131b;color:var(--text);border:1px solid #68414f;border-radius:16px;padding:24px;box-shadow:0 24px 80px #000c}dialog::backdrop{background:#060408d9}.dialog-head{display:flex;justify-content:space-between;gap:15px;align-items:center}.dialog-head h2{font-size:18px;margin:0}.dialog-head button{background:transparent;border:1px solid #63404d;color:var(--text);padding:7px 12px;font-size:12px;box-shadow:none}.source-meta{margin:16px 0;color:#f18b9a;font-size:13px}.source-text{white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px;line-height:1.75;color:#e2d8dd}
:focus-visible{outline:2px solid #ff8fa0;outline-offset:3px}
@media(max-width:650px){.shell{padding:0 17px}.top{height:70px}.brand{font-size:11px;letter-spacing:.07em}main{padding:43px 0 52px}.intro h1{font-size:clamp(36px,10vw,48px)}.intro p{font-size:14px}.workspace{padding:21px}.formbottom{align-items:stretch}.formbottom>button{width:100%}.timing{padding:14px}.timing-stages{gap:7px 13px}}
`;

export const clientJs = `
(() => {
  const __name = (fn, _label) => fn;
  ${classifyQuickIntent.toString()}
  const form = document.getElementById('ask');
  const button = document.getElementById('submit');
  const status = document.getElementById('status');
  const result = document.getElementById('result');
  const answer = document.getElementById('answer');
  const timingPanel = document.getElementById('timing');
  const challenge = document.querySelector('.challenge');
  const turnstile = document.getElementById('turnstile');
  const questionInput = document.getElementById('question');
  const sourceDialog = document.getElementById('source-dialog');
  document.getElementById('close-source').addEventListener('click', () => sourceDialog.close());
  let token = '';
  let busy = false;
  let sessionRemaining = 0;
  let checkingSession = true;

  function hasSession() { return sessionRemaining > 0; }
  function updateControls() {
    const question = questionInput.value.trim();
    const quick = classifyQuickIntent(question).kind !== 'policy';
    if (challenge) challenge.hidden = hasSession() || quick;
    button.disabled = busy || !question || (!quick && (checkingSession || !(hasSession() || token)));
  }
  questionInput.addEventListener('input', updateControls);
  function resetChallenge() {
    token = '';
    if (window.turnstile && turnstile) {
      try { window.turnstile.reset('#turnstile'); } catch {}
    }
  }

  window.onChallenge = function(t) {
    token = t;
    if (!busy && !checkingSession) status.textContent = '';
    updateControls();
  };
  window.onChallengeExpired = function() {
    token = '';
    if (!hasSession() && !busy && !checkingSession) status.textContent = 'Please complete verification to continue.';
    updateControls();
  };

  // Render only the answer. Citations open their exact source on demand;
  // no evidence dump or raw model HTML is ever injected into the page.
  ${renderAnswer.toString()}

  // Browser-measured elapsed time includes the network and Pages proxy.
  // Worker stage durations are separately measured around awaited I/O.
  function renderTiming(roundTripMs, stages) {
    timingPanel.replaceChildren();
    const value = n => Number.isFinite(n) && n >= 0 ? n : null;
    const fmt = n => n >= 1000 ? (n / 1000).toFixed(2) + 's' : Math.round(n) + 'ms';
    const total = value(roundTripMs);
    if (total === null) { timingPanel.hidden = true; return; }
    timingPanel.hidden = false;
    const heading = document.createElement('div');
    heading.className = 'timing-top';
    const label = document.createElement('span');
    label.className = 'timing-title';
    label.textContent = 'Response time';
    const duration = document.createElement('strong');
    duration.className = 'timing-total';
    duration.textContent = fmt(total);
    heading.append(label, duration);
    const note = document.createElement('div');
    note.className = 'timing-note';
    note.textContent = 'From submitting your question to receiving the answer';
    timingPanel.append(heading, note);
    if (!stages || typeof stages !== 'object') return;
    const parts = [
      ['Worker', 'worker_total_ms'], ['Access', 'access_ms'],
      ['D1 search', 'keyword_ms'], ['Gemini', 'embedding_ms'],
      ['Vectorize', 'vectorize_ms'], ['D1 sources', 'source_lookup_ms'],
      ['Groq', 'generation_ms'],
    ];
    const details = document.createElement('div');
    details.className = 'timing-stages';
    for (const [name, key] of parts) {
      const ms = value(stages[key]);
      if (ms === null) continue; // Skipped stage: no fake 0ms measurement.
      const line = document.createElement('span');
      line.textContent = name;
      const number = document.createElement('b');
      number.textContent = fmt(ms);
      line.append(number);
      details.append(line);
    }
    if (details.childNodes.length) timingPanel.append(details);
  }

  async function checkSession() {
    checkingSession = true;
    updateControls();
    try {
      const response = await fetch('/api/session', { credentials: 'same-origin', cache: 'no-store' });
      if (!response.ok) throw new Error('Session check failed');
      const data = await response.json();
      sessionRemaining = data.active ? Number(data.remaining_questions || 0) : 0;
    } catch {
      sessionRemaining = 0;
    } finally {
      checkingSession = false;
      status.textContent = '';
      updateControls();
    }
  }

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const question = questionInput.value.trim();
    if (!question || busy) return;
    const quick = classifyQuickIntent(question).kind !== 'policy';
    if (!quick && (checkingSession || (!hasSession() && !token))) return;
    busy = true;
    updateControls();
    status.textContent = quick ? 'One moment…' : 'Looking into the policy…';
    result.hidden = true;
    timingPanel.hidden = true;
    const currentToken = quick || hasSession() ? '' : token;
    if (currentToken) token = '';
    const requestStarted = performance.now();
    try {
      const response = await fetch('/api/ask', {
        method: 'POST', credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, turnstile_token: currentToken }),
      });
      const data = await response.json();
      const roundTripMs = performance.now() - requestStarted;
      if (!response.ok) throw new Error(data.error || 'The request failed');
      if (data.answer_status !== 'direct_response') {
        sessionRemaining = Number(data.remaining_questions || 0);
      }
      result.hidden = false;
      if ((data.answer_status === 'ai_generated_not_human_verified' ||
          data.answer_status === 'direct_response') && data.answer) {
        renderAnswer(data.answer, data.sources || []);
      } else {
        // Never present retrieved fragments as if they were a generated answer.
        renderAnswer((data.sources || []).length
          ? 'I couldn’t generate a reliable answer right now. Please try again.'
          : 'I couldn’t find enough relevant information in the available policies to answer that.', []);
      }
      renderTiming(roundTripMs, data.timing_ms);
      status.textContent = '';
      if (!hasSession() && !quick) resetChallenge();
    } catch (err) {
      result.hidden = false;
      renderAnswer('I couldn’t complete that request. ' + (err.message || 'Please try again.'), []);
      renderTiming(performance.now() - requestStarted, null);
      if (!quick) {
        await checkSession();
        if (!hasSession()) resetChallenge();
      }
      status.textContent = '';
    } finally {
      busy = false;
      updateControls();
    }
  });

  checkSession();
})();
`;
