"""
FastAPI entrypoint for the RAG QA service.

Wires HTTP endpoints, middleware, caching, and request lifecycle
around the core RAG pipeline. Handles validation, rate limiting,
timeouts, logging, and graceful degradation of optional dependencies.
"""

from __future__ import annotations
import time
import uuid
import asyncio
import logging
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from redis.asyncio import Redis

from app.schemas import AskRequest, AskResponse
from app.utils.logging import setup_logging
from app.rag.pipeline import answer as rag_answer
from app.api.middleware import ApiPolishMiddleware, RateLimitCfg
from app.config import settings
from app.api.cache_sf import get_or_compute_json


log = setup_logging()
logging.getLogger().setLevel(logging.INFO)
logging.getLogger("api.polish").setLevel(logging.INFO)
logging.getLogger("cache.sf").setLevel(logging.INFO)

app = FastAPI(title="RAG QA Service", version="2.0")

redis: Optional[Redis] = None
if bool(settings.REDIS_ENABLED):
    redis = Redis.from_url(settings.REDIS_URL, decode_responses=True)

rl = RateLimitCfg(
    enabled=bool(settings.RATE_LIMIT_ENABLED),
    window_s=settings.RATE_LIMIT_WINDOW_S,
    burst=settings.RATE_LIMIT_BURST,
    ip_rps=settings.RATE_LIMIT_PER_IP_RPS,
    key_rps=settings.RATE_LIMIT_PER_KEY_RPS,
    retry_after_s=settings.RETRY_AFTER_S,
)

app.add_middleware(ApiPolishMiddleware, redis=redis, rl=rl)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_, __: RequestValidationError):

    return JSONResponse(
        status_code=422,
        content={
            "ok": False,
            "request_id": str(uuid.uuid4()),
            "answer": "",
            "sources": [],
            "latency_ms": 0,
            "usage": None,
            "cost_usd": 0.0,
        },
    )


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    request_id = str(uuid.uuid4())
    t0 = time.perf_counter()

    q = (req.question or "").strip()
    if not q:
        return JSONResponse(
            status_code=422,
            content=AskResponse(
                ok=False,
                request_id=request_id,
                answer="",
                sources=[],
                latency_ms=0,
                usage=None,
                cost_usd=0.0,
            ).model_dump(),
        )

    log.info("REQ /ask | request_id=%s | q_len=%s", request_id, len(q))

    async def compute():
        res = await asyncio.to_thread(lambda: rag_answer(q))
        return res.model_dump()

    try:
        obj = await get_or_compute_json(redis=redis, question=q, compute=compute)

        latency_ms = int((time.perf_counter() - t0) * 1000)
        obj["request_id"] = request_id
        obj["latency_ms"] = latency_ms

        tokens = None
        usage = obj.get("usage")
        if isinstance(usage, dict):
            tokens = usage.get("total_tokens")

        log.info(
            "RES /ask | request_id=%s | status=%s | latency_ms=%s | sources=%s | tokens=%s | cost_usd=%.6f | cache_hit=%s",
            request_id,
            "ok" if obj.get("ok") else "fail",
            latency_ms,
            len(obj.get("sources") or []),
            tokens,
            float(obj.get("cost_usd") or 0.0),
            bool(obj.get("cache_hit")),
        )

        return JSONResponse(status_code=200, content=obj)

    except Exception as e:
        latency_ms = int((time.perf_counter() - t0) * 1000)
        log.exception(
            "RES /ask | request_id=%s | status=error | latency_ms=%s | err=%s",
            request_id,
            latency_ms,
            f"{type(e).__name__}: {e}",
        )

        return JSONResponse(
            status_code=500,
            content=AskResponse(
                ok=False,
                request_id=request_id,
                answer="",
                sources=[],
                latency_ms=latency_ms,
                usage=None,
                cost_usd=0.0,
            ).model_dump(),
        )


@app.get("/")
def root():
    return {"ok": True}