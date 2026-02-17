"""
API middleware: rate limiting + hard request timeout.

- Limits requests per IP and per API key using Redis counters (fixed time window).
- If Redis is optional and goes down, the service keeps working without rate limits.
- If Redis is required, Redis failures surface as 503.
- Wraps the whole request in a hard timeout to avoid stuck/slow upstream work.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
import logging
from dataclasses import dataclass
from typing import Callable, Optional

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from redis.asyncio import Redis

from app.config import settings


log = logging.getLogger("api.polish")
log.setLevel(logging.INFO)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _norm_q(q: str) -> str:
    return " ".join((q or "").strip().lower().split())


def _hash_key(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _cache_key(question: str) -> str:
    base = f"q={_norm_q(question)}|idx={settings.INDEX_VERSION}|prompt={settings.PROMPT_VERSION}"
    return f"{settings.CACHE_PREFIX}:resp:{_hash_key(base)}"


def _lock_key(cache_key: str) -> str:
    return f"{cache_key}:lock"


def _inflight_key(cache_key: str) -> str:
    return f"{cache_key}:inflight"


@dataclass
class RateLimitCfg:
    enabled: bool
    window_s: int
    burst: int
    ip_rps: float
    key_rps: float
    retry_after_s: int


class ApiPolishMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, redis: Optional[Redis], rl: RateLimitCfg):
        super().__init__(app)
        self.redis = redis
        self.rl = rl
        self.redis_ok = True
        self.redis_enabled = bool(getattr(settings, "REDIS_ENABLED", 1))
        self.redis_required = bool(getattr(settings, "REDIS_REQUIRED", 0))

        log.info(
            "API_POLISH init | redis_enabled=%s redis_required=%s rate_limit=%s",
            self.redis_enabled,
            self.redis_required,
            self.rl.enabled,
        )

    async def dispatch(self, request: Request, call_next: Callable):
        path = request.url.path
        if path in ("/docs", "/openapi.json", "/redoc", "/health", "/"):
            return await call_next(request)

        # Rate limit
        if self.rl.enabled and self.redis_enabled:
            ok, retry_after = await self._rate_limit(request)
            if not ok:
                if self.redis_required and not self.redis_ok:
                    return JSONResponse(status_code=503,
                                        content={"error": {"code": "REDIS_DOWN", "message": "Redis required"}})
                return JSONResponse(
                    status_code=429,
                    headers={"Retry-After": str(retry_after)},
                    content={
                        "error": {
                            "code": "RATE_LIMIT",
                            "message": "Too many requests",
                            "retry_after_s": int(retry_after),
                        }
                    },
                )

        # Hard timeout around whole request processing
        try:
            return await asyncio.wait_for(call_next(request), timeout=settings.API_HARD_TIMEOUT_S)
        except asyncio.TimeoutError:
            return JSONResponse(
                status_code=503,
                content={"error": {"code": "TIMEOUT", "message": "Request timed out", "retryable": True}},
            )
        except Exception:
            return JSONResponse(
                status_code=503,
                content={"error": {"code": "UPSTREAM_UNAVAILABLE", "message": "Service unavailable", "retryable": True}},
            )

    async def _rate_limit(self, request: Request) -> tuple[bool, int]:

        if (not self.redis_enabled) or (self.redis is None) or (not self.redis_ok):
            return True, self.rl.retry_after_s

        ip = request.client.host if request.client else "unknown"
        api_key = request.headers.get("x-api-key", "") or ""

        window = self.rl.window_s
        now_bucket = int(time.time() // window)

        async def check(scope: str, ident: str, rps: float) -> bool | None:
            if rps <= 0:
                return True

            limit = int(rps * window) + self.rl.burst
            k = f"{settings.CACHE_PREFIX}:rl:{scope}:{ident}:{now_bucket}"

            try:
                pipe = self.redis.pipeline()
                pipe.incr(k)
                pipe.expire(k, window + 1)
                n, _ = await pipe.execute()

            except Exception as e:
                if self.redis_ok:
                    log.warning("REDIS DOWN | required=%s | err=%r", self.redis_required, e)
                    self.redis_ok = False
                if self.redis_required:
                    return None
                return True

            return n <= limit

        ip_ok = await check("ip", ip, self.rl.ip_rps)
        if ip_ok is None:
            return False, self.rl.retry_after_s
        if not ip_ok:
            return False, self.rl.retry_after_s

        if api_key:
            key_ok = await check("key", api_key, self.rl.key_rps)
            if not key_ok:
                return False, self.rl.retry_after_s

        return True, self.rl.retry_after_s