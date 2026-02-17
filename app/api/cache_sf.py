"""
Redis-backed singleflight cache for RAG responses.

Provides get-or-compute semantics with:
- deterministic cache keys (query + index + prompt versions)
- singleflight locking to prevent thundering herd
- graceful degradation when Redis is optional or temporarily unavailable
- strict mode support when Redis is required

Designed for production RAG pipelines to reduce duplicate LLM calls,
control cost, and keep latency predictable under concurrent load.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from typing import Any, Callable, Optional

from redis.asyncio import Redis

from app.config import settings


log = logging.getLogger("cache.sf")
log.setLevel(logging.INFO)


def _norm_q(q: str) -> str:
    return " ".join((q or "").strip().lower().split())

def _hash_key(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def _cache_key(question: str) -> str:
    base = f"q={_norm_q(question)}|idx={settings.INDEX_VERSION}|prompt={settings.PROMPT_VERSION}"
    return f"{settings.CACHE_PREFIX}:resp:{_hash_key(base)}"

def _lock_key(cache_key: str) -> str:
    return f"{cache_key}:lock"


async def get_or_compute_json(
    *,
    redis: Optional[Redis],
    question: str,
    compute: Callable[[], Any],
) -> dict:
    # Redis off -> just count
    redis_enabled = bool(int(getattr(settings, "REDIS_ENABLED", 1) or 0))

    if (not redis_enabled) or (redis is None):
        log.info("CACHE bypass | redis_enabled=%s redis_present=%s", redis_enabled, redis is not None)
        obj = await compute()
        if isinstance(obj, dict):
            obj["cache_hit"] = False
        return obj

    redis_required = bool(getattr(settings, "REDIS_REQUIRED", 0))

    cache_key = _cache_key(question)
    lock_key = _lock_key(cache_key)

    try:
        cached = await redis.get(cache_key)
        if cached:
            log.info("CACHE hit")
            obj = json.loads(cached)
            if isinstance(obj, dict):
                obj["cache_hit"] = True

                obj["usage"] = None
                obj["cost_usd"] = 0.0

                obj["retrieval_ms"] = 0
                obj["rerank_ms"] = 0
                obj["llm_ms"] = 0
                obj["total_ms"] = 0
            return obj
        else:
            log.info("CACHE miss")

    except Exception as e:
        log.warning("Cache get failed | required=%s | err=%r", redis_required, e)
        if redis_required:
            raise
        obj = await compute()
        if isinstance(obj, dict):
            obj["cache_hit"] = False
        return obj

    # singleflight lock
    try:
        got_lock = await redis.set(lock_key, "1", nx=True, ex=30)
    except Exception as e:
        log.warning("REDIS DOWN in lock set | required=%s | err=%r", redis_required, e)
        if redis_required:
            raise
        obj = await compute()
        if isinstance(obj, dict):
            obj["cache_hit"] = False
        return obj

    if got_lock:
        try:
            obj = await compute()
            payload = json.dumps(obj, ensure_ascii=False)
            await redis.set(cache_key, payload, ex=int(settings.CACHE_TTL_S))
            if isinstance(obj, dict):
                obj["cache_hit"] = False
            return obj
        except Exception as e:
            log.warning("REDIS DOWN in cache set | required=%s | err=%r", redis_required, e)
            if redis_required:
                raise
            obj = await compute()
            if isinstance(obj, dict):
                obj["cache_hit"] = False
            return obj
        finally:
            try:
                await redis.delete(lock_key)
            except Exception:
                pass

    # no lock   -> inflight or backoff
    # no redis  -> degrade
    try:
        for _ in range(30):
            await asyncio.sleep(0.1)
            cached = await redis.get(cache_key)
            if cached:
                log.info("CACHE hit")
                obj = json.loads(cached)

                if isinstance(obj, dict):
                    obj["cache_hit"] = True

                    obj["usage"] = None
                    obj["cost_usd"] = 0.0

                    obj["retrieval_ms"] = 0
                    obj["rerank_ms"] = 0
                    obj["llm_ms"] = 0
                    obj["total_ms"] = 0
                return obj

    except Exception as e:
        log.warning("REDIS DOWN in inflight wait | required=%s | err=%r", redis_required, e)
        if redis_required:
            raise

    # fallback
    obj = await compute()
    if isinstance(obj, dict):
        obj["cache_hit"] = False
    return obj


async def _safe_set_cache(redis: Redis, cache_key: str, obj: dict[str, Any]) -> None:
    ttl = int(settings.CACHE_TTL_S)
    payload = json.dumps(obj, ensure_ascii=False)

    # safeguard
    if len(payload.encode("utf-8")) > int(settings.CACHE_MAX_BYTES):
        return

    await redis.set(cache_key, payload, ex=ttl)