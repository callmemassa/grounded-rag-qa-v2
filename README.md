# Grounded RAG QA — Production-Grade Question Answering over Documents

This repository contains an upgraded production-grade Retrieval-Augmented Generation (RAG) QA system designed for predictable, grounded, and observable behavior over internal documents.

The system answers questions only when sufficient evidence exists in documents, otherwise it explicitly refuses with

“I don’t know based on the provided documents.”

> This is not a demo RAG. It is a hardened pipeline with metrics, caching, guardrails, reranking, and API-level protections.

---

## What does this solve?
What does this solve?
- 🔍 Reliable question answering over internal documents (PDF / TXT / MD)
- 🚫 Hallucination control via explicit refusal and conservative decision logic
- 🧠 Clear separation of concerns:
  - retrieval
  - ranking
  - quality estimation
  - decision
  - generation
- 📊 End-to-end observability: latency, hit rates, confidence, cost
- 🧪 Deterministic behavior under bad / noisy / adversarial inputs

**Typical use cases:**
- Internal knowledge bases
- Engineering / standards documentation
- Compliance, policies, procedures
- Regulated or safety-critical domains

---

## Core principle

LLM does not search.
LLM does not decide relevance.
LLM does not guess.

**The LLM only:**
- receives vetted context
- writes a JSON answer strictly grounded in that context

Everything else is handled outside the model.

---

## High-level pipeline

- documents
- ingest → chunking → embeddings → FAISS index
- BM search + FAISS search → Hybrid Retriever (RRF Fusion) 
- LLM Reranker (top-N refinement)
- quality metrics (confidence, gap, coverage)
- decider v2 (answer / partial / refuse)
- strict JSON prompt → LLM
- answer + citations OR explicit refusal

---

## What changed in RAG QA v2

Hybrid Search (BM25 + FAISS)

We run BM25 (keyword / exact match) and FAISS (semantic search) in parallel, then merge results using Reciprocal Rank Fusion (RRF).

Why this matters:
- Reduces false-negatives for exact terms (IDs, error codes, function names)
- Preserves semantic recall
- Avoids mixing incomparable raw scores

Hybrid search consistently improves retrieval robustness on technical and noisy corpora.

---

## LLM Reranker (quality upgrade)

After hybrid retrieval, top candidates are passed through an LLM reranker.
- Operates only on retrieved snippets
- Reorders / filters candidates
- No new information introduced

Observed effect:

+15–30% precision improvement on noisy or overlapping documents.

---

## Quality metrics (v2)

Before generation, we compute explicit retrieval quality signals:
- confidence — weighted signal of evidence strength
- score gap — separation between top hits
- coverage — how many chunks support the answer
- retrieval hit rate — FAISS recall signal

All metrics are:
- logged
- returned in JSON
- used by the Decider

---

## Decider v2 (anti-hallucination core)

The Decider determines whether the system should:
- answer
- partial
- refuse

It uses:
- retrieval confidence
- score gap
- coverage
- query type (fact / how-to / lookup)
- domain consistency across hits

Effect:
- Early refusal when evidence is weak
- Conservative partial answers when coverage is incomplete
- 2–3× reduction in unsupported answers vs naive RAG

---

## Guardrails

- No context → no LLM call
- Short / garbage / off-topic queries → early refusal
- Strict JSON output validation
- Citations required for every factual claim
- Fallbacks when reranking fails

The system prefers refusal over guessing.

---

## API hardening (production-ready)

The API layer includes:
- Redis-backed response cache with TTL
Repeat questions are served without LLM calls (0 additional tokens).
- Singleflight request coalescing
Prevents duplicate LLM spend during bursts.
- Rate limiting
- per IP
- per API key
- returns 429 Retry-After
-  Hard request timeout
- returns retryable 503 on upstream failures
- Cache design
- normalized question → stable cache key
- identical questions always map to the same entry

Local development: SQLite-backed cache  
Production: Redis-backed shared cache

---

## Caching Strategy (two-layer)

The system uses a two-layer caching strategy, depending on environment and deployment mode.

### Layer 1: API-level response cache

- Redis-backed (production) or in-memory fallback
- Shared across requests and workers
- TTL-based eviction

This cache stores:
- the final serialized AskResponse
- including decision outcome (answer / partial / refuse)
- including sources, metrics, and cost

Purpose:
- avoid repeated LLM calls for identical questions
- provide predictable latency
- guarantee idempotent behavior for retries

### Layer 2: Local SQLite cache (development / fallback)

- File-based SQLite cache
- Used in local development or when Redis is disabled
- Same deterministic cache key as production

Purpose:
- enable full pipeline testing without Redis
- allow offline or single-node usage
- preserve identical behavior between dev and prod

### Cache key design

- Cache key is derived from normalized question text
- Identical semantic questions always map to the same entry
- No partial or intermediate states are cached

Design choices:
- Only final semantic outcomes are cached
- Refusals are cached as well to avoid repeated useless compute
- Cache does not store embeddings or retrieval artifacts

Result:
- cheap retries
- stable latency
- no hidden state or cache-induced hallucinations

---

## Observability & metrics

Every request exposes:
- retrieval latency
- rerank latency
- LLM latency
- total latency
- retrieval top-k
- threshold
- hit count
- max / avg score
- token usage
- USD cost
- cache hit flag

This allows:
- cost tracking
- latency SLOs
- offline evaluation
- regression detection

---

## Logging philosophy

This project intentionally keeps verbose inline logs, including step-by-step and JSON-like outputs.

The goal is full transparency of the RAG pipeline:
- retrieval
- fusion
- reranking
- quality scoring
- decision flow

These logs are designed for:
- debugging
- evaluation
- research iteration

In production, logs can be gated by log levels or replaced with structured logging without modifying pipeline logic.

---

## Evaluation

The repository includes an evaluation harness:
- predefined questions
- expected documents
- automated runs

Metrics:
- hit@k
- grounded rate
- refusal correctness
- cost

This makes retrieval and decision logic measurable, not subjective.

---

## Project structure

```text
app/
  api/
    cache_sf.py           # Redis-backed response cache + singleflight (API-level)
    middleware.py         # API hardening: rate limits, timeouts, graceful failures

  rag/
    ingest.py             # Document loading (PDF / TXT / MD)
    chunking.py           # Text cleanup and chunk slicing with overlap
    embedder.py           # Batched embedding calls with retries and cost tracking
    store_faiss.py        # FAISS index build / save / load / query
    build_bm25.py         # Offline BM25 index build (term-based retrieval)
    retriever_faiss.py    # Vector search with thresholds and detailed metrics
    retriever_bm25.py     # BM25 keyword retriever (exact terms, IDs, codes)
    retriever_hybrid.py   # Hybrid search (BM25 + FAISS) with RRF fusion
    reranker.py           # LLM-based reranker for top candidates
    quality.py            # Retrieval quality metrics (confidence, gap, coverage)
    decider.py            # v1 decision logic (answer / refuse)
    decider_v2.py         # v2 decider: confidence, score gap, domain match, query type
    prompt.py             # Strict JSON-only prompt builder with grounding rules
    generator.py          # LLM answer generation with schema validation
    cost.py               # Token → USD cost estimation
    cache.py              # Local SQLite cache (dev / fallback)
    pipeline.py           # Full RAG orchestration (retrieval → decision → generation)
    run_pipeline.py       # CLI entry point for the pipeline
    index.py              # End-to-end index build (ingest → chunk → embed → FAISS)
    types.py              # Core data models (Chunk, SearchHit, EmbeddedChunk)

  utils/
    logging.py            # Logging setup
    timing.py             # Stopwatch / latency helpers

  config.py               # Centralized env-based configuration
  schemas.py              # API request / response contracts
  main.py                 # FastAPI application entry point
```

---

## Installation

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

Create .env from example:

cp .env.example .env

Set your API key and models inside .env.

---

**Add documents**

Put your files into:

data/docs/

Supported formats:
- .pdf
- .txt
- .md

---

**Build index**

python -m app.rag.ingest

Artifacts created:
- faiss.index
- chunks.jsonl
- stats.json

---

**Ask questions (CLI)**

python -m app.rag.run_pipeline "drawing title block requirements"

---

**API usage**

Run server:

uvicorn app.main:app --port 8001

POST /ask

{
  "question": "What are title block requirements?"
}


---

## Evaluation

Run full RAG evaluation:

python -m eval.run_eval

The evaluation covers answerable and refusal cases with strict source control.

Metrics:
- hit@k — answerable cases where at least one correct document was retrieved
- grounded_rate — answerable cases where the answer is supported by sources
- refusal_quality — correctness of refusals (“I don’t know” when no sufficient context exists)
- empty_rate — answerable cases that incorrectly returned no sources
- latency — end-to-end response time
- cost — total LLM cost

Notes:
- Only answerable cases are counted for hit@k, grounded_rate, and empty_rate
- Refusal cases are evaluated separately via refusal_quality
- The decider (v2) may choose: answer, partial, or refuse based on confidence, coverage, and dominance

Example summary:
- hit@k: 1.00
- grounded_rate: 1.00
- refusal_quality: 1.00
- empty_rate: 0.00
- avg_latency_ms: 4941
- avg_cost_usd: 0.00012

---

## Why this repo matters

**This is not a chatbot demo.**

It is a reference implementation of a controlled, production-grade RAG system that:
- refuses when uncertain
- exposes internal signals
- controls cost
- survives bad inputs
- scales to real usage

If you are building RAG for real users, this is the baseline.

**PS: for deeper technical context:**
- Architecture Deep Dive
- Lessons Learned building RAG v2