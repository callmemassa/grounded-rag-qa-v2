"""
Pydantic models for the public API.

Defines request/response schemas, source attribution, usage accounting,
and error payloads returned by the RAG service.
"""

from __future__ import annotations
from typing import Optional, List, Dict, Any

from pydantic import BaseModel, Field



class AskRequest(BaseModel):
    question: str = Field(min_length=1)


class SourceItem(BaseModel):
    doc_id: str
    source: str
    chunk_id: int
    score: float
    page: Optional[int] = None
    snippet: str


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class AskResponse(BaseModel):
    ok: bool = True
    answer: str
    sources: List[SourceItem] = Field(default_factory=list)
    latency_ms: int = 0
    usage: Optional[Usage] = None
    cost_usd: float = 0.0
    request_id: Optional[str] = None
    retrieval_ms: int = 0
    rerank_ms: int = 0
    llm_ms: int = 0
    total_ms: int = 0
    cache_hit: bool = False
    error: Optional[ErrorInfo] = None
    quality: Optional[Dict[str, Any]] = None
    decision: Optional[Dict[str, Any]] = None

    retrieval_top_k: int | None = None
    retrieval_threshold: float | None = None
    retrieval_hits_count: int | None = None
    retrieval_max_score: float | None = None
    retrieval_avg_score: float | None = None

class ErrorInfo(BaseModel):
    code: str
    message: str

SourceItem.model_rebuild()
Usage.model_rebuild()
AskResponse.model_rebuild()