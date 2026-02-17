"""
Quality scoring for retrieved context.

Computes lightweight confidence and coverage metrics from vector scores
and hit distribution. Used by the decider to choose between answer,
partial answer, or refusal without invoking the LLM.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Sequence

from app.rag.types import SearchHit


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


@dataclass(frozen=True)
class QualityMetrics:
    confidence: float
    score_gap: float
    coverage: float
    retrieval_hit_rate: float

    avg_vec_score: Optional[float] = None
    top_vec_score: Optional[float] = None


def compute_quality(
    *,
    hits_used: Sequence[SearchHit],
    vec_hits_count: int,
    vec_top_k: int,
    min_score: float,
    target_chunks: int = 3,
    gap_ref: float = 0.15,
    w1: float = 0.55,
    w2: float = 0.30,
    w3: float = 0.15,
) -> QualityMetrics:
    # retrieval hit rate (FAISS only, post-threshold)
    hit_rate = (float(vec_hits_count) / float(vec_top_k)) if vec_top_k > 0 else 0.0
    hit_rate = _clamp(hit_rate, 0.0, 1.0)

    if not hits_used:
        return QualityMetrics(
            confidence=0.0,
            score_gap=0.0,
            coverage=0.0,
            retrieval_hit_rate=hit_rate,
            avg_vec_score=None,
            top_vec_score=None,
        )

    scores = [float(h.score) for h in hits_used if h.score is not None]
    if not scores:
        return QualityMetrics(
            confidence=0.0,
            score_gap=0.0,
            coverage=0.0,
            retrieval_hit_rate=hit_rate,
            avg_vec_score=None,
            top_vec_score=None,
        )

    scores_sorted = sorted(scores, reverse=True)
    top1 = scores_sorted[0]
    top2 = scores_sorted[1] if len(scores_sorted) > 1 else top1
    gap = max(0.0, top1 - top2)

    avg_score = sum(scores) / len(scores)

    # normalize avg score into 0..1 relative to min_score
    # (assumes FAISS scores roughly in 0..1)
    denom = max(1e-9, 1.0 - float(min_score))
    avg_norm = _clamp((avg_score - float(min_score)) / denom)

    gap_norm = _clamp(gap / max(1e-9, float(gap_ref)))
    coverage = _clamp(len(hits_used) / max(1, int(target_chunks)))

    confidence = (w1 * avg_norm) + (w2 * gap_norm) + (w3 * coverage)
    confidence = _clamp(confidence)

    return QualityMetrics(
        confidence=round(confidence, 4),
        score_gap=round(gap, 4),
        coverage=round(coverage, 4),
        retrieval_hit_rate=round(hit_rate, 4),
        avg_vec_score=round(avg_score, 4),
        top_vec_score=round(top1, 4),
    )