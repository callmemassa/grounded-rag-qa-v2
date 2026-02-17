"""
Hybrid retriever combining BM25 and FAISS.

Runs keyword (BM25) and vector (FAISS) retrieval in parallel, then merges and
deduplicates results by (doc_id, chunk_id, page). Final ranking is produced
using Reciprocal Rank Fusion (RRF), which is robust to score scale differences.

Raw scores are not compared across retrievers; ranking is based only on fused
ranks. Returned SearchHit.score is kept for debugging purposes.
"""

from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

from app.rag.types import SearchHit
from app.rag.retriever_bm25 import BM25Hit


@dataclass
class HybridMetrics:
    total_latency_ms: int
    bm25_hits_count: int
    bm25_max_score: float | None
    vector_hits_count: int
    merged_unique_count: int
    overlap_count: int
    bm25_only_count: int
    faiss_only_count: int


def _hit_key_from_meta(doc_id: str, chunk_id: int, page: Optional[int]) -> Tuple[str, int, Optional[int]]:
    return (str(doc_id), int(chunk_id), int(page) if page is not None else None)


def _hit_key(h: Any) -> Tuple[str, int, Optional[int]]:
    m = h.meta
    page = int(m.page) if m.page is not None else None
    return (str(m.doc_id), int(m.chunk_id), page)


class HybridRetriever:
    """
    Orchestrator: BM25 + FAISS
    Merge + dedup by (doc_id, chunk_id, page)
    Ranking: RRF (Reciprocal Rank Fusion) — production standard.
    IMPORTANT:
      - We DO NOT compare raw BM25 scores with FAISS scores.
      - We rank purely by fused ranks.
      - SearchHit.score is kept as DEBUG only (faiss score if exists else 0.0).
    """

    def __init__(self, *, bm25, faiss, rrf_k: int = 60):
        self.bm25 = bm25
        self.faiss = faiss
        self.rrf_k = int(rrf_k)

    def retrieve(
        self,
        query: str,
        *,
        bm25_top_k: int = 30,
        faiss_top_k: int = 30,
    ) -> tuple[list[SearchHit], HybridMetrics, object]:
        t0 = time.perf_counter()

        bm_hits: List[BM25Hit]
        bm_hits, bm_m = self.bm25.retrieve(query, top_k=bm25_top_k)

        vec_hits: List[SearchHit]
        vec_hits, vec_m = self.faiss.retrieve(query, top_k=faiss_top_k)

        # key -> rank (1-based)
        bm_rank: Dict[Tuple[str, int, Optional[int]], int] = {}
        vec_rank: Dict[Tuple[str, int, Optional[int]], int] = {}

        # key -> object (for text/meta)
        bm_obj: Dict[Tuple[str, int, Optional[int]], BM25Hit] = {}
        vec_obj: Dict[Tuple[str, int, Optional[int]], SearchHit] = {}

        for i, h in enumerate(bm_hits):
            k = _hit_key(h)
            bm_rank[k] = i + 1
            bm_obj[k] = h

        for i, h in enumerate(vec_hits):
            k = _hit_key(h)
            vec_rank[k] = i + 1
            vec_obj[k] = h

        bm_keys = set(bm_rank.keys())
        vec_keys = set(vec_rank.keys())
        overlap = bm_keys & vec_keys
        bm_only = bm_keys - vec_keys
        faiss_only = vec_keys - bm_keys

        merged_keys = list(bm_keys | vec_keys)

        def rrf_score(k: Tuple[str, int, Optional[int]]) -> float:
            s = 0.0
            rb = bm_rank.get(k)
            rv = vec_rank.get(k)
            if rb is not None:
                s += 1.0 / (self.rrf_k + rb)
            if rv is not None:
                s += 1.0 / (self.rrf_k + rv)
            return s

        merged_keys.sort(key=rrf_score, reverse=True)

        merged_hits: List[SearchHit] = []
        for k in merged_keys:
            if k in vec_obj:
                v = vec_obj[k]
                merged_hits.append(SearchHit(score=float(v.score), text=v.text, meta=v.meta))
            else:
                b = bm_obj[k]
                merged_hits.append(SearchHit(score=0.0, text=b.text, meta=b.meta))

        total_ms = int((time.perf_counter() - t0) * 1000)
        hmetrics = HybridMetrics(
            total_latency_ms=total_ms,
            bm25_hits_count=len(bm_hits),
            bm25_max_score=getattr(bm_m, "max_score", None),
            vector_hits_count=len(vec_hits),
            merged_unique_count=len(merged_hits),
            overlap_count=len(overlap),
            bm25_only_count=len(bm_only),
            faiss_only_count=len(faiss_only),
        )

        return merged_hits, hmetrics, vec_m, bm_hits, vec_hits