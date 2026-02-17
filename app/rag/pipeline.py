"""
Main RAG pipeline entrypoint.

Runs retrieval (BM25 + FAISS + RRF), optional LLM rerank, quality scoring and decider routing,
then builds a strict prompt and generates an answer with citations.
Includes local SQLite caching for repeated questions.
"""

from __future__ import annotations
import uuid
from typing import Dict, Tuple

from openai import OpenAI

from app.config import settings
from app.utils.timing import Stopwatch
from app.rag.embedder import Embedder
from app.rag.retriever_faiss import FaissRetriever
from app.rag.decider_v2 import decide_v2
from app.rag.prompt import build as build_prompt
from app.rag.generator import Generator
from app.schemas import AskResponse, SourceItem, Usage
from app.rag.cost import estimate_cost_usd
from app.rag.cache import make_cache_key, SQLiteCache
from app.rag.reranker import LLMReranker
from app.rag.retriever_bm25 import BM25Retriever
from app.rag.retriever_hybrid import HybridRetriever
from app.rag.quality import compute_quality


def _snippet(text: str, n: int = 320) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= n else t[:n].rstrip() + "…"

_cache = SQLiteCache()

def answer(question: str) -> AskResponse:
    request_id = str(uuid.uuid4())
    sw = Stopwatch()

    q = (question or "").strip()
    cache_key = make_cache_key(q)
    cached = _cache.get(cache_key)
    if cached:
        res = AskResponse.model_validate_json(cached)

        res.request_id = request_id

        res.cache_hit = True
        res.retrieval_ms = 0
        res.llm_ms = 0
        res.cost_usd = 0.0
        res.rerank_ms = 0
        res.usage = None

        total_ms = sw.total_ms()
        res.total_ms = total_ms
        res.latency_ms = total_ms

        res.retrieval_top_k = None
        res.retrieval_threshold = None
        res.retrieval_hits_count = None
        res.retrieval_max_score = None
        res.retrieval_avg_score = None

        return res

    q = (question or "").strip()
    if len(q) < 3:
        return AskResponse(
            ok=True,
            answer="I don't know based on the provided documents.",
            sources=[],
            latency_ms=0,
            retrieval_ms=0,
            llm_ms=0,
            total_ms=0,
            usage=None,
            cost_usd=0.0,
            request_id=request_id,
        )

    client = OpenAI(api_key=settings.OPENAI_API_KEY)

    # --- retriever deps ---
    embedder = Embedder(
        client=client,
        model=settings.EMBEDDING_MODEL,
        batch_size=1,
        timeout_s=settings.EMBED_TIMEOUT_S,
        retries=settings.EMBED_RETRIES,
        logger=None,
        price_input_per_1m=settings.PRICE_EMBED_INPUT,
    )

    faiss = FaissRetriever(embedder=embedder)
    bm25 = BM25Retriever()

    hybrid = HybridRetriever(bm25=bm25, faiss=faiss, rrf_k=int(getattr(settings, "RRF_K", 60)))

    # --- retrieval ---
    rerank_candidates_k = int(getattr(settings, "RERANK_CANDIDATES_K", 30))
    bm_k = int(getattr(settings, "BM25_TOP_K", 30))

    hits, hmetrics, vec_metrics, bm_hits, vec_hits = hybrid.retrieve(
        q,
        bm25_top_k=bm_k,
        faiss_top_k=rerank_candidates_k,
    )
    retrieval_ms = sw.mark("retrieval_ms")

    def _fmt_hit(i, h):
        m = h.meta
        return f"[{i}] doc={m.doc_id} chunk={m.chunk_id} page={m.page} score={float(h.score):.4f}"

    print(
        "FUSION:"
        f" bm25_hits={hmetrics.bm25_hits_count}"
        f" vector_hits={hmetrics.vector_hits_count}"
        f" merged_unique={hmetrics.merged_unique_count}"
        f" overlap={hmetrics.overlap_count}"
        f" bm25_only={hmetrics.bm25_only_count}"
        f" faiss_only={hmetrics.faiss_only_count}"
    )

    # ---- GUARDRAIL #1: NO CONTEXT -> NO LLM ----
    strict = float(getattr(settings, "MIN_SCORE_STRICT", settings.MIN_SCORE))
    faiss_strict_fail = (vec_metrics.hits_count == 0) or (
            vec_metrics.max_score is not None and float(vec_metrics.max_score) < strict
    )

    # GUARDRAIL v2 (optional): allow BM25 rescue
    allow_bm25_rescue = bool(int(getattr(settings, "ALLOW_BM25_RESCUE", 0)))
    bm25_rescue_min = float(getattr(settings, "BM25_RESCUE_MIN_SCORE", 6.0))

    no_context = faiss_strict_fail

    if no_context and allow_bm25_rescue:
        if (hmetrics.bm25_max_score is not None) and (float(hmetrics.bm25_max_score) >= bm25_rescue_min):
            no_context = False
            print("GUARDRAIL: bm25_rescue=1")

    if no_context:
        total_ms = sw.total_ms()
        return AskResponse(
            ok=False,
            answer="I don't know based on the provided documents.",
            sources=[],
            latency_ms=total_ms,
            retrieval_ms=retrieval_ms,
            llm_ms=0,
            total_ms=total_ms,
            usage=None,
            cost_usd=0.0,
            request_id=request_id,
            cache_hit=False,
            error={"code": "NO_CONTEXT", "message": f"Not enough relevant context (strict={strict})."},

            retrieval_top_k=vec_metrics.top_k,
            retrieval_threshold=vec_metrics.min_score,
            retrieval_hits_count=vec_metrics.hits_count,
            retrieval_max_score=vec_metrics.max_score,
            retrieval_avg_score=vec_metrics.avg_score,
        )

    print(
        "FAISS:"
        f" top_k={vec_metrics.top_k}"
        f" threshold={vec_metrics.min_score}"
        f" hits_count={vec_metrics.hits_count}"
        f" max_score={(f'{vec_metrics.max_score:.4f}' if vec_metrics.max_score is not None else 'None')}"
        f" avg_score={(f'{vec_metrics.avg_score:.4f}' if vec_metrics.avg_score is not None else 'None')}"
    )

    print("BM25 top10:")
    for i, h in enumerate(bm_hits[:10]):
        print(" ", _fmt_hit(i, h))

    print("FAISS top10 (post-threshold):")
    for i, h in enumerate(vec_hits[:10]):
        print(" ", _fmt_hit(i, h))

    print("FUSION merged top10 (RRF order):")
    for i, h in enumerate(hits[:10]):
        print(" ", _fmt_hit(i, h))

    fused_hits_before_rerank = hits[:]

    # --- rerank (LLM) ---
    rerank_keep_n = int(getattr(settings, "RERANK_KEEP_N", 8))

    reranker = LLMReranker(
        client=client,
        model=str(getattr(settings, "RERANK_MODEL", settings.LLM_MODEL)),
        timeout_s=float(getattr(settings, "RERANK_TIMEOUT_S", settings.LLM_TIMEOUT_S)),
        retries=int(getattr(settings, "RERANK_RETRIES", 1)),
        logger=None,
    )

    rr = reranker.rerank(q, hits, keep_n=rerank_keep_n)
    rerank_ms = sw.mark("rerank_ms")
    hits = rr.hits

    print(
        "RERANK ORDER:"
        f"\n  keep_n={rerank_keep_n} model={rr.model} attempts={rr.attempts} ms={rr.latency_ms}"
    )
    if not rr.after_keep:
        print("  (empty)")
    else:
        by_id = {r["id"]: r for r in rr.before_scores}
        for pos, idx in enumerate(rr.after_keep):
            r = by_id.get(idx)
            if not r:
                print(f"  [{pos}] id={idx} (missing)")
                continue
            print(
                f"  [{pos}] id={idx} doc={r['doc_id']} chunk={r['chunk_id']} page={r.get('page')} pre_score={r['score']:.4f}"
            )

    # --- fail-safe ---
    min_after_rerank = int(getattr(settings, "RERANK_MIN_KEEP", 1))
    if len(hits) < min_after_rerank:
        hits = fused_hits_before_rerank[:rerank_keep_n]
        print("RERANK FAIL-SAFE: fallback_to_fused", {"kept": len(hits)})

    # --- choose hits for quality/decider ---
    hits_nonzero = [h for h in hits if float(h.score or 0.0) > 0.0]
    hits_for_decider = hits_nonzero if hits_nonzero else hits

    # --- quality ---
    quality = compute_quality(
        hits_used=hits_for_decider[: int(getattr(settings, "DECIDER_HITS_USED", 3))],
        vec_hits_count=vec_metrics.hits_count,
        vec_top_k=vec_metrics.top_k,
        min_score=vec_metrics.min_score,
        target_chunks=settings.QUALITY_TARGET_CHUNKS,
        gap_ref=settings.QUALITY_GAP_REF,
        w1=settings.QUALITY_W1,
        w2=settings.QUALITY_W2,
        w3=settings.QUALITY_W3,
    )

    print(
        "QUALITY:"
        f" confidence={quality.confidence}"
        f" gap={quality.score_gap}"
        f" coverage={quality.coverage}"
        f" hit_rate={quality.retrieval_hit_rate}"
        f" avg_vec={quality.avg_vec_score}"
        f" top_vec={quality.top_vec_score}"
    )

    # --- decider v2 ---
    d2 = decide_v2(
        hits=hits_for_decider,
        question=q,
        quality=quality,
    )

    print(
        "DECIDER_V2:"
        f" mode={d2.mode}"
        f" reason={d2.reason}"
        f" qtype={d2.qtype}"
        f" conf={d2.debug.get('conf')}"
        f" gap={d2.debug.get('gap')}"
        f" cov={d2.debug.get('coverage')}"
        f" dom_ratio={d2.debug.get('domain_ratio')}"
        f" dom_top={d2.debug.get('domain_top')}"
    )

    decision_payload = {
        "mode": d2.mode,
        "reason": d2.reason,
        "query_type": d2.qtype,
        "debug": d2.debug,
    }

    if d2.mode == "refuse":
        total_ms = sw.total_ms()
        return AskResponse(
            ok=False,
            answer="I don't know based on the provided documents.",
            sources=[],
            latency_ms=total_ms,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
            llm_ms=0,
            total_ms=total_ms,
            usage=None,
            cost_usd=0.0,
            request_id=request_id,
            cache_hit=False,
            error={"code": "DECIDER_REFUSE", "message": d2.reason},
            decision=decision_payload,
            quality={
                "confidence": quality.confidence,
                "score_gap": quality.score_gap,
                "coverage": quality.coverage,
                "retrieval_hit_rate": quality.retrieval_hit_rate,
            },
            retrieval_top_k=vec_metrics.top_k,
            retrieval_threshold=vec_metrics.min_score,
            retrieval_hits_count=vec_metrics.hits_count,
            retrieval_max_score=vec_metrics.max_score,
            retrieval_avg_score=vec_metrics.avg_score,
        )

    hits_used = d2.hits_used

    # --- prompt ---
    messages = build_prompt(q, hits_used, mode=("partial" if d2.mode == "partial" else "answer"))

    gen = Generator(
        client=client,
        model=settings.LLM_MODEL,
        temperature=settings.LLM_TEMPERATURE,
        max_output_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
        timeout_s=settings.LLM_TIMEOUT_S,
        retries=settings.LLM_RETRIES,
    )

    # --- LLM ---
    try:
        gen_res = gen.generate(messages)
    except Exception:
        total_ms = sw.total_ms()
        return AskResponse(
            ok=True,
            answer="I don't know based on the provided documents.",
            sources=[],
            latency_ms=total_ms,
            retrieval_ms=retrieval_ms,
            llm_ms=sw.mark("llm_ms") if "llm_ms" not in sw.marks else sw.marks["llm_ms"],
            total_ms=total_ms,
            usage=None,
            cost_usd=0.0,
            request_id=request_id,
        )

    llm_ms = sw.mark("llm_ms")

    # --- map hits by (doc_id, chunk_id, page) ---
    hit_map: Dict[Tuple[str, int, int | None], SourceItem] = {}
    for h in hits_used:
        m = h.meta
        key = (m.doc_id, int(m.chunk_id), (int(m.page) if m.page is not None else None))
        hit_map[key] = SourceItem(
            doc_id=m.doc_id,
            source=m.path or m.doc_id,
            chunk_id=m.chunk_id,
            page=m.page,
            score=float(h.score),
            snippet=_snippet(h.text),
        )

    sources: list[SourceItem] = []

    # Prefer citations from LLM (if any)
    for c in gen_res.data.citations:
        key = (c.doc_id, int(c.chunk_id), (int(c.page) if c.page is not None else None))
        if key in hit_map:
            sources.append(hit_map[key])
        else:
            key2 = (c.doc_id, int(c.chunk_id), None)
            if key2 in hit_map:
                sources.append(hit_map[key2])

    # If no citations, fallback to top N hits
    if not sources:
        top_n = int(getattr(settings, "TOP_N", min(3, int(settings.TOP_K))))
        for h in hits_used[:top_n]:
            m = h.meta
            sources.append(
                SourceItem(
                    doc_id=m.doc_id,
                    source=m.path or m.doc_id,
                    chunk_id=m.chunk_id,
                    page=m.page,
                    score=float(h.score),
                    snippet=_snippet(h.text),
                )
            )

    total_ms = sw.total_ms()
    usage = Usage(**gen_res.usage) if gen_res.usage else None
    cost_usd = estimate_cost_usd(gen_res.usage)

    res = AskResponse(
        ok=True,
        answer=gen_res.data.answer,
        sources=sources,
        latency_ms=total_ms,
        retrieval_ms=retrieval_ms,
        rerank_ms=rerank_ms,
        llm_ms=llm_ms,
        total_ms=total_ms,
        usage=usage,
        cost_usd=cost_usd,
        request_id=request_id,
        decision=decision_payload,

        retrieval_top_k=vec_metrics.top_k,
        retrieval_threshold=vec_metrics.min_score,
        retrieval_hits_count=vec_metrics.hits_count,
        retrieval_max_score=vec_metrics.max_score,
        retrieval_avg_score=vec_metrics.avg_score,

        quality={
            "confidence": quality.confidence,
            "score_gap": quality.score_gap,
            "coverage": quality.coverage,
            "retrieval_hit_rate": quality.retrieval_hit_rate,
        }

    )

    REFUSAL_TEXT = "I don't know based on the provided documents."
    if res.answer.strip() != REFUSAL_TEXT and len(res.sources) > 0:
        payload = res.model_copy(update={"request_id":"cached", "cache_hit": False}).model_dump_json(ensure_ascii=False)
        _cache.set(cache_key, payload)


    return res