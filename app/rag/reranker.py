"""
LLM-based reranker for retrieval hits.

Takes a list of SearchHit candidates, asks the model to choose the best ones,
and returns a reordered subset (best -> worst). Output is constrained to JSON
to keep the step deterministic-ish and easy to debug.
Includes pre/post selection info for logging and evaluation.
"""

from __future__ import annotations
import json
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, ValidationError
from openai import OpenAI

from app.rag.types import SearchHit



# Output schema
class RerankOut(BaseModel):
    keep: List[int] = Field(default_factory=list)


@dataclass(frozen=True)
class RerankResult:
    hits: List[SearchHit]
    latency_ms: int
    model: str
    attempts: int
    before_scores: List[Dict[str, Any]]
    after_keep: List[int]


def _snippet(text: str, n: int = 260) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= n else t[:n].rstrip() + "…"


class LLMReranker:
    def __init__(
        self,
        *,
        client: OpenAI,
        model: str,
        timeout_s: float = 30.0,
        retries: int = 1,
        logger=None,
    ):
        self.client = client
        self.model = model
        self.timeout_s = float(timeout_s)
        self.retries = max(0, int(retries))
        self.log = logger

    def _extract_text(self, resp: Any) -> str:
        txt = getattr(resp, "output_text", None)
        if txt:
            return str(txt).strip()
        return str(resp).strip()

    def rerank(
        self,
        question: str,
        hits: List[SearchHit],
        *,
        keep_n: int,
    ) -> RerankResult:
        t0 = time.perf_counter()

        # prepare candidates (compact)
        candidates = []
        before_scores: List[Dict[str, Any]] = []
        for i, h in enumerate(hits):
            m = h.meta
            before_scores.append(
                {
                    "id": i,
                    "doc_id": m.doc_id,
                    "chunk_id": int(m.chunk_id),
                    "page": m.page,
                    "score": float(h.score),
                }
            )
            candidates.append(
                {
                    "id": i,
                    "doc_id": m.doc_id,
                    "chunk_id": int(m.chunk_id),
                    "page": m.page,
                    "snippet": _snippet(h.text),
                }
            )

        sys = (
            "You are a strict relevance reranker.\n"
            "You ONLY reorder/choose from the provided candidates.\n"
            "Task: pick the candidates that directly answer the QUESTION.\n"
            "Return ONLY JSON: {\"keep\": [ids...]}\n"
            "- ids must be integers from the candidate list\n"
            "- keep must be ordered best->worst\n"
            "- keep length must be <= KEEP_N\n"
            "- If nothing is relevant, return {\"keep\": []}\n"
            "No markdown. No extra keys."
        )

        user = {
            "question": question,
            "KEEP_N": int(keep_n),
            "candidates": candidates,
        }

        last_err: Optional[Exception] = None
        attempts = 0

        for attempt in range(1, self.retries + 2):
            attempts = attempt
            try:
                resp = self.client.responses.create(
                    model=self.model,
                    input=[
                        {"role": "system", "content": sys},
                        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
                    ],
                    temperature=0.0,
                    max_output_tokens=200,
                    timeout=self.timeout_s,
                )

                raw = self._extract_text(resp)
                obj = json.loads(raw)
                out = RerankOut.model_validate(obj)

                keep: List[int] = []
                seen: set[int] = set()

                for idx in out.keep:
                    if not isinstance(idx, int):
                        continue
                    if idx < 0 or idx >= len(hits):
                        continue
                    if idx in seen:
                        continue

                    sc = float(hits[idx].score or 0.0)
                    if sc <= 0.0:
                        continue

                    seen.add(idx)
                    keep.append(idx)
                    if len(keep) >= keep_n:
                        break

                reranked_hits = [hits[i] for i in keep]
                latency_ms = int((time.perf_counter() - t0) * 1000)

                return RerankResult(
                    hits=reranked_hits,
                    latency_ms=latency_ms,
                    model=self.model,
                    attempts=attempts,
                    before_scores=before_scores,
                    after_keep=keep,
                )

            except (json.JSONDecodeError, ValidationError) as e:
                last_err = e
                if attempt <= self.retries:
                    time.sleep(0.3 * attempt)
                    continue
                break
            except Exception as e:
                last_err = e
                if attempt <= self.retries:
                    time.sleep(0.4 * attempt)
                    continue
                break

        raise RuntimeError(f"Reranker failed after retries: {last_err}") from last_err

