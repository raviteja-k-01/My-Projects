# RBI Financial Regulations RAG Assistant

Answers questions about RBI financial regulations using retrieval-augmented generation (RAG).

## Features

- Hybrid retrieval (FAISS + BM25)
- BGE-M3 embeddings
- BGE reranker
- Local LLM (Qwen2.5 via Ollama)
- Streamlit UI
- Source citations

## Architecture

Documents → Chunking → BGE-M3 embeddings → FAISS and BM25 search → Reranker → Qwen LLM → Answer with sources

## Setup

Install [Ollama](https://ollama.ai), then run:

```bash
pip install -r requirements.txt
ollama pull qwen2.5:14b
streamlit run app/app.py
```

## Example questions

- What is KYC according to RBI?
- What are Basel III capital requirements?
- What is priority sector lending?
