"""
Decision logic for answer gating.

Combines retrieval quality signals, domain consistency and query type
to decide whether to answer, answer partially, or refuse.
Designed to prevent low-confidence or off-domain responses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, List
import re

from app.config import settings
from app.rag.types import SearchHit


@dataclass
class DecisionV2:
    mode: str
    reason: str
    qtype: str
    hits_used: list
    debug: dict


def classify_query_type(q: str) -> str:
    s = (q or "").strip().lower()

    # lookup: "where / which section / page / list / table / show"
    if re.search(r"\b(where|which\s+section|section|page|table|list|show|find)\b", s):
        return "lookup"

    # how-to: "how / steps / configure / set / create"
    if re.search(r"\b(how(\s+to)?|steps?|configure|set\s+up|setup|create|apply)\b", s):
        return "howto"

    return "fact"


def _domain_stats(hits: List[SearchHit]) -> Tuple[Optional[str], float]:
    if not hits:
        return None, 0.0

    counts = {}
    for h in hits[: min(len(hits), 8)]:
        doc = getattr(h.meta, "doc_id", None) or "unknown"
        counts[doc] = counts.get(doc, 0) + 1

    top_doc = max(counts.items(), key=lambda kv: kv[1])[0]
    ratio = counts[top_doc] / max(1, sum(counts.values()))
    return top_doc, float(ratio)


def decide_v2(
    *,
    question: str,
    hits: List[SearchHit],
    quality: Optional[object],
) -> DecisionV2:
    qtype = classify_query_type(question)

    if not hits:
        return DecisionV2(
            mode="refuse",
            reason="no_hits",
            qtype=qtype,
            hits_used=[],
            debug={"domain_top": None, "domain_ratio": 0.0},
        )

    top_doc, dom_ratio = _domain_stats(hits)

    dom_min = float(getattr(settings, "DECIDER_DOMAIN_MIN_RATIO", 0.60))

    conf = float(getattr(quality, "confidence", 0.0) if quality else 0.0)
    gap = float(getattr(quality, "score_gap", 0.0) if quality else 0.0)
    cov = float(getattr(quality, "coverage", 0.0) if quality else 0.0)

    refuse_conf = float(getattr(settings, "DECIDER_REFUSE_CONF", getattr(settings, "MIN_CONFIDENCE", 0.25)))

    partial_conf = float(getattr(settings, "DECIDER_PARTIAL_CONF", 0.35))
    howto_cov_min = float(getattr(settings, "DECIDER_HOWTO_MIN_COVERAGE", 0.67))

    strong_top = float(getattr(settings, "DECIDER_STRONG_TOP", 0.52))
    strong_gap = float(getattr(settings, "DECIDER_STRONG_GAP", 0.06))
    top_vec = float(getattr(quality, "top_vec_score", 0.0) if quality else 0.0)

    debug = {
        "conf": conf,
        "gap": gap,
        "coverage": cov,
        "top_vec": top_vec,
        "domain_top": top_doc,
        "domain_ratio": dom_ratio,
        "qtype": qtype,
    }

    if dom_ratio < dom_min and qtype != "lookup":
        return DecisionV2(
            mode="refuse",
            reason="domain_mismatch",
            qtype=qtype,
            hits_used=[],
            debug=debug,
        )

    if (top_vec >= strong_top) and (gap >= strong_gap):
        return DecisionV2(
            mode="answer",
            reason="ok",
            qtype=qtype,
            hits_used=hits,
            debug=debug,
        )

    if conf < refuse_conf:
        return DecisionV2(
            mode="refuse",
            reason="low_confidence",
            qtype=qtype,
            hits_used=[],
            debug=debug,
        )

    if qtype == "howto" and cov < howto_cov_min:
        return DecisionV2(
            mode="partial",
            reason="low_coverage",
            qtype=qtype,
            hits_used=hits,
            debug=debug,
        )

    if conf < partial_conf:
        return DecisionV2(
            mode="partial",
            reason="medium_confidence",
            qtype=qtype,
            hits_used=hits,
            debug=debug,
        )

    return DecisionV2(
        mode="answer",
        reason="ok",
        qtype=qtype,
        hits_used=hits,
        debug=debug,
    )