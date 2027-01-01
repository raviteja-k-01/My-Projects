# Enterprise Policy RAG Assistant

**[Live demo](https://enterprise-rag-assistant-v1.pages.dev/)** · [Benchmark](docs/BENCHMARK_120.md) · [Architecture](docs/ARCHITECTURE_V1.md)

Ask a workplace-policy question in plain English and get an answer with links to the exact policy passages it came from. The assistant searches 12 policy PDFs (1,985 passages of text and tables) by meaning and by keyword, then answers only from what it finds.

The policies and the company are fictional. Do not use the answers for real HR, legal or security decisions.

## Results

Retrieval was tested on **120 questions**: 108 have an answer in the policies, and 12 deliberately do not. Scores use the 108 answerable questions.

| Metric | Hybrid search | Keyword search only (BM25) |
| --- | ---: | ---: |
| **Hit@10** (a correct passage is in the top 10) | **93.5%** (101/108) | 76.9% (83/108) |
| Hit@5 | 87.0% | 68.5% |
| Hit@1 | 59.3% | 41.7% |
| **MRR@10** (how high the first correct passage ranks) | **0.70** | 0.52 |
| Hit@10 on held-out questions, not used for tuning | 97.2% (35/36) | 80.6% (29/36) |

The 95% confidence interval for hybrid Hit@10 is 87% to 97%.

Recalculate the hybrid scores from the files in this repository, with no API keys:

```bash
python -m scripts.score_rag120
```

These scores measure whether the right passage was found, not whether the written answer was correct. They cover the Python pipeline, not the live demo. The method and the seven missed questions are in the [benchmark notes](docs/BENCHMARK_120.md).

## How it works

```text
12 policy PDFs
   -> section-aware text and table chunking (1,985 passages)
   -> Gemini embeddings (768 dimensions) + keyword index

Question
   -> vector search (top 20) + keyword search (top 20)
   -> merged with reciprocal rank fusion (RRF)
   -> best passages sent to the language model as evidence
   -> answer with citations, each checked against the supplied passages
```

If the evidence is too weak or a citation is invalid, the assistant returns a fallback message instead of inventing a source.

## Two versions

| | Python application | Live demo |
| --- | --- | --- |
| Vector search | Qdrant | Cloudflare Vectorize |
| Keyword search | BM25S | Cloudflare D1 full-text search |
| Embeddings | Gemini `gemini-embedding-2` | Gemini `gemini-embedding-2` |
| Answer generation | Gemini or Groq | Groq `openai/gpt-oss-120b` |
| API and interface | FastAPI and Streamlit | Cloudflare Workers and Pages |
| Abuse protection | Request rate limit | Cloudflare Turnstile and a question limit per session |
| Source code | `src/` | [`cloudflare-worker/`](cloudflare-worker/) |

Both use the same 1,985 passages. The Python application is the one that was benchmarked.

## Run it locally

You need Python 3.11, a Gemini API key and a Qdrant cluster.

**1. Install**

```bash
git clone https://github.com/raviteja-k-01/My-Projects.git
cd My-Projects/Generative-AI/enterprise-rag-assistant-v1
python -m venv .venv
source .venv/bin/activate    # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
```

Add `GEMINI_API_KEY`, `QDRANT_URL` and `QDRANT_API_KEY` to `.env`. To generate answers with Groq, also set `GROQ_API_KEY` and `RAG_GENERATION_PROVIDER=groq` ([provider options](docs/GROQ_FAILOVER.md)).

**2. Build the indexes**

```bash
python -m scripts.build_retrieval_artifacts    # passages and keyword index, no API calls
python -m scripts.build_dense_index --apply    # embeds the passages and uploads them to Qdrant
```

The second command uses your Gemini quota (207 embedding requests). If it stops, run it again and it continues from where it left off.

**3. Check and start**

```bash
python -m scripts.deployment_preflight --expect-chunks 1985
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
python -m streamlit run src/ui/app.py
```

Open http://localhost:8501. To use Docker instead, see [local containers](docs/LOCAL_CONTAINERS.md).

## Tests

```bash
python -m pytest -q
```

The tests need no API keys. GitHub Actions runs them, then rebuilds the passages and keyword index from the PDFs. One test fails if the published benchmark scores stop matching the evaluation files.

The live demo has 26 separate offline tests, which need Node.js 22:

```bash
cd cloudflare-worker
npm test
```

## Project structure

| Path | Contents |
| --- | --- |
| `src/ingestion/` | PDF reading, text and table chunking |
| `src/indexing/`, `src/retrieval/` | Embeddings, Qdrant and BM25S search, RRF |
| `src/rag/`, `src/generation/` | Evidence selection, answer generation, citation checks |
| `src/api/`, `src/ui/` | FastAPI service and Streamlit interface |
| `src/evaluation/`, `scripts/` | Benchmark, index building and validation tools |
| `data/raw/`, `data/evaluation/` | Policy PDFs, benchmark questions, answer key and results |
| `tests/` | Automated tests |
| `cloudflare-worker/` | Live demo: Worker, web page and its own tests |

## Limitations

- **Questions needing several facts are the main weakness.** All the needed facts reached the top 10 in only 7 of 21 such questions.
- Answer correctness has not been measured. A valid citation shows where a statement points, not that the statement is right.
- The live demo's retrieval has not been benchmarked, and it depends on API quotas.
- The policies and the test questions are synthetic, so results on real company documents may differ.
