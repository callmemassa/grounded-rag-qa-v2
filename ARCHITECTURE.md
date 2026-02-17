# Architecture Deep Dive — RAG QA v2

This document explains how the system actually works, why it is built this way,
and what trade-offs were made.  
Not a marketing overview — an engineering one.

---

## High-Level Overview

The system implements a **production-oriented Retrieval-Augmented Generation (RAG) pipeline**
with explicit control over:

- retrieval quality
- refusal behavior
- latency and cost
- failure modes

**Core principle:**  
No single component is trusted blindly — every step is measurable and fail-safe.

---

## Request Flow (End-to-End)

Client  
↓  
FastAPI (/ask)  
↓  
Cache (Redis / local)  
↓  
Hybrid Retrieval: BM25 (lexical) + FAISS (vector) + RRF fusion  
↓  
Reranker (optional, best-effort)  
↓  
Decision Layer (answer / partial / refuse)  
↓  
LLM Generation (only if allowed)  
↓  
Response + Metrics  

---

## API Layer

FastAPI is used as a thin orchestration layer.

Responsibilities:
- request validation
- rate limiting
- request IDs
- latency accounting
- consistent error shaping

The API itself is intentionally dumb —  
all intelligence lives below, in the pipeline.

Middleware handles:
- rate limits (IP / key based)
- request polishing
- early rejection

---

## Caching Strategy

Two layers:
1. Application-level cache (Redis or in-memory)
2. Deterministic cache key derived from normalized question text

Cache stores:
- final serialized AskResponse
- no partial states

Design choice:
- Cache only successful semantic paths
- Refusals are cached to avoid repeated useless compute

Result:
- cheap retries
- predictable latency
- no hidden state

---

## Retrieval Layer

### Why Hybrid Retrieval

Pure vector search failed in two ways:
- semantic similarity ≠ factual relevance
- high confidence hallucinations

Pure BM25 failed in others:
- brittle to phrasing
- weak on paraphrases

So v2 uses **Hybrid Retrieval**.

---

### BM25 Retriever

Purpose:
- high recall
- keyword grounding
- domain anchoring

Characteristics:
- returns many candidates
- noisy but safe
- cheap and fast

BM25 is treated as recall-first, not precision-first.

---

### FAISS Retriever

Purpose:
- semantic proximity
- paraphrase handling

Key details:
- L2-normalized vectors
- inner product ≈ cosine similarity
- explicit similarity threshold

Important:
- FAISS hits below threshold are discarded early
- vector search is never trusted alone

---

### Fusion (RRF)

Results from BM25 and FAISS are merged using Reciprocal Rank Fusion (RRF).

Why RRF:
- rank-based (scale-agnostic)
- robust to score distribution mismatch
- simple and predictable

Fusion outputs:
- merged hits
- overlap metrics
- dominance signals

These metrics are later used by the decision layer.

---

## Reranking Layer

Reranking is optional and best-effort.

Design rule:  
If reranking fails — the system must still work.

Behavior:
- reranks top-N fused hits
- time-boxed
- may return empty result

Fail-safe:
- if reranker fails or times out → fallback to fused order

This prevents:
- cascading failures
- latency spikes
- total answer loss

---

## Decision Layer (Critical)

This is the most important part of v2.

Inputs:
- retrieval metrics
- vector confidence
- coverage
- dominance ratio
- question type (fact / lookup / how-to)

Outputs:
- answer
- partial
- refuse

Rules:
- No sources → no answer
- Low confidence → refuse
- Low coverage → partial
- High dominance + confidence → answer

This layer exists explicitly to prevent:
- hallucinated confidence
- empty answers marked as success
- LLM abuse when context is weak

---

## Generation Layer

LLM is used only after decision approval.

Guarantees:
- never called on refuse
- never called on no_context
- never called blindly

Generation is:
- prompt-structured
- citation-aware
- cost-tracked

Usage and cost are always returned to the client.

---

## Observability & Metrics

Collected per request:
- retrieval latency
- rerank latency
- LLM latency
- total latency
- token usage
- cost
- cache hit flag

Evaluation metrics:
- hit@k
- grounded_rate
- refusal_quality
- empty_rate

This makes the system measurable, not faith-based.

---

## Failure Philosophy

Failures are expected.

Handled cases:
- no retrieval hits
- low confidence
- reranker timeout
- LLM failure

In all cases:
- response is well-formed
- system does not crash
- behavior is explainable

---

## Why This Architecture Works

- retrieval ≠ generation
- confidence is explicit
- refusals are first-class citizens
- every step is observable
- nothing “just trusts the model”

> This is not a demo RAG. It is a hardened pipeline with metrics, caching, guardrails, reranking, and API-level protections.


---

## What Would Be Next

Possible extensions:
- learned fusion weights
- adaptive thresholds
- offline retrieval tuning
- multi-index routing

But the current architecture is intentionally simple and debuggable.

Complexity is added only when justified by metrics.