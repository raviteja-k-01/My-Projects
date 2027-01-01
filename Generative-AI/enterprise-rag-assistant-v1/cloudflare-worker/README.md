# Cloudflare Worker for the live demo

This folder has the code behind the [live demo](https://enterprise-rag-assistant-v1.pages.dev/). One Worker serves the web page and the question-answering API.

## How a question is answered

1. Greetings and clearly unrelated questions get a fixed reply, with no search or model call.
2. Cloudflare Turnstile checks that the visitor is human. Each check allows 5 questions within 20 minutes.
3. The question is searched two ways: by meaning (Gemini embedding + Vectorize, top 20) and by keyword (D1 full-text search, top 20).
4. Reciprocal rank fusion merges both lists, and up to 6 passages are kept as evidence.
5. Groq (`openai/gpt-oss-120b`) writes the answer using only that evidence.
6. Every citation number is checked against the supplied passages. If citations are missing or invalid, the answer is generated once more.

**When something fails:** if the embedding call fails, the Worker uses keyword search only. If no valid answer is produced, the page shows an error message instead of an unchecked answer.

## Files

| Path | Contents |
| --- | --- |
| `src/worker.mjs` | Routes, sessions, search, fusion, answer generation, citation checks |
| `src/ui.mjs`, `src/answer-format.mjs` | Web page and safe answer formatting |
| `src/quick-intent.mjs` | Fixed replies for greetings and unrelated questions |
| `db/001_verification_sessions.sql` | Session table for the question limit |
| `pages-rag/` | Small Pages project that forwards the public address to the Worker |
| `test/` | Offline tests |

## Test

You need Node.js 22. The tests use stand-ins for D1, Vectorize, Gemini and Groq, so they need no keys or internet access.

```bash
cd cloudflare-worker
npm test
```

## Deploy your own copy

Create your own D1 database, Vectorize index (768 dimensions, cosine) and Turnstile widget. Put their names and IDs, and the public Turnstile site key, in `wrangler.jsonc`.

The Worker expects these to be loaded already. The scripts that load them are not included here:

- a D1 table `chunks` with `point_id`, `chunk_id`, `text` and `payload_json`
- a D1 FTS5 table `chunks_fts`, whose `rowid` matches `point_id`
- the same passages in Vectorize, using `point_id` as the vector ID

Then create the session table, add the secrets and deploy:

```bash
npx wrangler d1 execute <your-database> --remote --file db/001_verification_sessions.sql
npx wrangler secret put GEMINI_API_KEY
npx wrangler secret put GROQ_API_KEY
npx wrangler secret put TURNSTILE_SECRET
npx wrangler deploy
```

Never commit these secrets. `GET /health` shows whether the bindings and secrets are set, but it does not test the model providers.

## Limits

- This version's retrieval has not been benchmarked. The published scores belong to the Python application.
- A valid citation shows where a statement points, not that the statement is correct.
- Turnstile and the session limit reduce abuse, but they are not a full per-user rate limit.
