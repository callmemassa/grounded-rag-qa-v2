"""
BM25 retriever for term-heavy queries (IDs, error codes, function names, paths).

Loads chunks.jsonl, builds a simple in-memory BM25 index, and scores every chunk on demand.
Returns top-k matches with BM25 scores (these scores are NOT comparable to vector MIN_SCORE).
"""

from __future__ import annotations
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

from app.rag.types import SearchHit, ChunkMeta


ART_DIR = Path("data/artifacts/index")
CHUNKS_JSONL = ART_DIR / "chunks.jsonl"


_WORD_RE = re.compile(r"[A-Za-z0-9_~/\-.]+")


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _WORD_RE.findall(text or "")]


def _load_chunks_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


@dataclass
class BM25Metrics:
    search_latency_ms: int
    total_latency_ms: int
    top_k: int
    hits_count: int
    max_score: float | None

@dataclass
class BM25Hit:
    score: float
    text: str
    meta: ChunkMeta


class BM25Retriever:
    def __init__(
        self,
        *,
        chunks_path: Path = CHUNKS_JSONL,
        k1: float = 1.2,
        b: float = 0.75,
    ):
        self.chunks_path = chunks_path
        self.k1 = float(k1)
        self.b = float(b)

        if not self.chunks_path.exists():
            raise RuntimeError(f"Missing chunks.jsonl: {self.chunks_path}")

        self._rows = _load_chunks_jsonl(self.chunks_path)
        if not self._rows:
            raise RuntimeError("chunks.jsonl is empty")

        # build index
        self._doc_len: List[int] = []
        self._tf: List[Dict[str, int]] = []
        self._df: Dict[str, int] = {}

        total_len = 0
        for row in self._rows:
            text = row.get("text", "") or ""
            toks = _tokenize(text)

            tf: Dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1

            self._tf.append(tf)
            dl = len(toks)
            self._doc_len.append(dl)
            total_len += dl

            for t in tf.keys():
                self._df[t] = self._df.get(t, 0) + 1

        self._N = len(self._rows)
        self._avgdl = (total_len / self._N) if self._N else 1.0

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        # BM25 idf (Okapi)
        return math.log(1.0 + (self._N - df + 0.5) / (df + 0.5))

    def retrieve(self, query: str, *, top_k: int = 30) -> tuple[list[BM25Hit], BM25Metrics]:
        q = (query or "").strip()
        if not q:
            raise ValueError("Empty query")
        if len(q) < 3:
            raise ValueError("Query too short (< 3 chars)")

        k = int(top_k)
        if k <= 0:
            raise ValueError("top_k must be > 0")

        t0 = time.perf_counter()
        srch_t0 = time.perf_counter()

        q_terms = _tokenize(q)
        if not q_terms:
            metrics = BM25Metrics(
                search_latency_ms=int((time.perf_counter() - srch_t0) * 1000),
                total_latency_ms=int((time.perf_counter() - t0) * 1000),
                top_k=k,
                hits_count=0,
            )
            return [], metrics

        # score each doc
        scored: List[Tuple[int, float]] = []
        for idx, tf in enumerate(self._tf):
            dl = self._doc_len[idx] or 0
            if dl == 0:
                continue

            score = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if f <= 0:
                    continue
                idf = self._idf(term)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                score += idf * (f * (self.k1 + 1.0)) / denom

            if score > 0.0:
                scored.append((idx, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        scored = scored[:k]

        search_latency_ms = int((time.perf_counter() - srch_t0) * 1000)

        hits: List[SearchHit] = []
        for idx, score in scored:
            row = self._rows[idx]
            text = row.get("text", "") or ""
            meta_dict = row.get("meta", {}) or {}
            meta = ChunkMeta(**meta_dict)
            hits.append(BM25Hit(score=float(score), text=text, meta=meta))

        total_latency_ms = int((time.perf_counter() - t0) * 1000)
        max_score = scored[0][1] if scored else None
        metrics = BM25Metrics(
            search_latency_ms=search_latency_ms,
            total_latency_ms=total_latency_ms,
            top_k=k,
            hits_count=len(hits),
            max_score=float(max_score) if max_score is not None else None
        )
        return hits, metrics