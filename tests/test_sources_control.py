from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from app.rag import pipeline as pipeline_mod
from app.rag.types import SearchHit, ChunkMeta


@dataclass
class FakeRetrieveMetrics:
    top_k: int = 5
    min_score: float = 0.4
    hits_count: int = 1
    max_score: Optional[float] = 0.9
    avg_score: Optional[float] = 0.9


def _hit(doc_id: str, score: float = 0.9, chunk_id: int = 0, page: int = 1) -> SearchHit:
    meta = ChunkMeta(
        doc_id=doc_id,
        source="pdf",
        chunk_id=chunk_id,
        start_char=0,
        end_char=100,
        page=page,
        path="data/docs/mock.pdf",
    )
    return SearchHit(score=score, text="some relevant text", meta=meta)


def test_sources_present_for_known_question(monkeypatch):
    # 1) mock Retriever.retrieve -> hit
    def fake_retrieve(self, query: str, *, bm25_top_k=30, faiss_top_k=30):
        hits = []
        hmetrics = type("HM", (), {
            "bm25_hits_count": 0,
            "bm25_max_score": None,
            "vector_hits_count": 0,
            "merged_unique_count": 0,
            "overlap_count": 0,
            "bm25_only_count": 0,
            "faiss_only_count": 0,
        })()
        vec_metrics = type("VM", (), {
            "top_k": faiss_top_k,
            "min_score": 0.4,
            "hits_count": 0,
            "max_score": None,
            "avg_score": None,
        })()
        return hits, hmetrics, vec_metrics, [], []

    monkeypatch.setattr(pipeline_mod.HybridRetriever, "retrieve", fake_retrieve, raising=True)

    # 2) mock Generator.generate -> avoid OpenAI
    class FakeGenRes:
        class Data:
            answer = "mocked answer"
            citations = []
        data = Data()
        usage = None

    def fake_generate(self, messages):
        return FakeGenRes()

    monkeypatch.setattr(pipeline_mod.Generator, "generate", fake_generate, raising=True)

    res = pipeline_mod.answer("Which fonts must be used for drawing text?")

    assert res.ok is True
    assert res.answer
    assert isinstance(res.sources, list)
    assert len(res.sources) > 0
    assert any(s.doc_id == "DOC-001 CAD Standarts" for s in res.sources)


def test_refuse_for_unknown_question(monkeypatch):
    # Retriever: nothing
    def fake_retrieve(self, query: str, *, bm25_top_k=30, faiss_top_k=30):
        hits = []
        hmetrics = type("HM", (), {
            "bm25_hits_count": 0,
            "bm25_max_score": None,
            "vector_hits_count": 0,
            "merged_unique_count": 0,
            "overlap_count": 0,
            "bm25_only_count": 0,
            "faiss_only_count": 0,
        })()
        vec_metrics = type("VM", (), {
            "top_k": faiss_top_k,
            "min_score": 0.4,
            "hits_count": 0,
            "max_score": None,
            "avg_score": None,
        })()
        return hits, hmetrics, vec_metrics, [], []

    monkeypatch.setattr(pipeline_mod.HybridRetriever, "retrieve", fake_retrieve, raising=True)

    def boom_generate(self, messages):
        raise AssertionError("LLM must NOT be called for NO_CONTEXT")

    monkeypatch.setattr(pipeline_mod.Generator, "generate", boom_generate, raising=True)

    res = pipeline_mod.answer("how to cook ramen?")

    assert res.ok is False
    assert res.sources == []
    assert res.error is not None
    assert res.error.code == "NO_CONTEXT"
    assert res.llm_ms == 0
    assert res.usage is None
    assert float(res.cost_usd) == 0.0