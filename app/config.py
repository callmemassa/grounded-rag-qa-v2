"""
Central configuration and runtime settings.

Loads environment variables and exposes typed, process-wide settings
used by indexing, retrieval, reranking, generation, caching, and API layers.
Fails fast on missing required credentials.
"""

from __future__ import annotations
import os
from dotenv import load_dotenv


load_dotenv()

def _req(name: str) -> str:
    v = os.getenv(name)
    if not v:
        raise RuntimeError(f"{name} is not set")
    return v


class Settings:

    # --- Auth ---
    OPENAI_API_KEY: str = _req("OPENAI_API_KEY")

    # --- Retrieval ---
    TOP_K: int = int(os.getenv("TOP_K", "5"))
    MIN_SCORE: float = float(os.getenv("MIN_SCORE", "0.40"))

    # --- Chunking ---
    CHUNK_SIZE_CHARS: int = int(os.getenv("CHUNK_SIZE_CHARS", "1000"))
    OVERLAP_CHARS: int = int(os.getenv("OVERLAP_CHARS", "160"))

    # --- Embeddings ---
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    EMBED_BATCH_SIZE: int = int(os.getenv("EMBED_BATCH_SIZE", "64"))
    EMBED_TIMEOUT_S: float = float(os.getenv("EMBED_TIMEOUT_S", "60"))
    EMBED_RETRIES: int = int(os.getenv("EMBED_RETRIES", "2"))
    PRICE_EMBED_INPUT: float = float(os.getenv("PRICE_EMBED_INPUT", "0"))

    # --- LLM generation (RAG answer) ---
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    LLM_MAX_OUTPUT_TOKENS: int = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "400"))
    LLM_TIMEOUT_S: float = float(os.getenv("LLM_TIMEOUT_S", "30"))
    LLM_RETRIES: int = int(os.getenv("LLM_RETRIES", "2"))

    # --- Pricing ---
    PRICE_LLM_INPUT: float = float(os.getenv("PRICE_LLM_INPUT", "0"))
    PRICE_LLM_OUTPUT: float = float(os.getenv("PRICE_LLM_OUTPUT", "0"))
    PROMPT_VERSION: str = os.getenv("PROMPT_VERSION", "v1")

    # --- Decider v2 ---
    DECIDER_DOMAIN_MIN_RATIO: float = float(os.getenv("DECIDER_DOMAIN_MIN_RATIO", "0.60"))
    DECIDER_REFUSE_CONF: float = float(os.getenv("DECIDER_REFUSE_CONF", "0.25"))
    DECIDER_PARTIAL_CONF: float = float(os.getenv("DECIDER_PARTIAL_CONF", "0.35"))
    DECIDER_HOWTO_MIN_COVERAGE: float = float(os.getenv("DECIDER_HOWTO_MIN_COVERAGE", "0.67"))
    DECIDER_STRONG_TOP: float = float(os.getenv("DECIDER_STRONG_TOP", "0.52"))
    DECIDER_STRONG_GAP: float = float(os.getenv("DECIDER_STRONG_GAP", "0.06"))

    # --- Prompt ---
    SYSTEM_PROMPT: str = os.getenv(
        "SYSTEM_PROMPT",
        "You answer using ONLY the provided context. If context is insufficient, say you don't know."
    )

    # --- Cache ---
    CACHE_ENABLED: int = int(os.getenv("CACHE_ENABLED", "1"))
    CACHE_TTL_S: int = int(os.getenv("CACHE_TTL_S", "3600"))
    CACHE_PREFIX: str = os.getenv("CACHE_PREFIX", "rag:v1")
    CACHE_MAX_BYTES: int = int(os.getenv("CACHE_MAX_BYTES", "2000000"))
    INDEX_VERSION: str = os.getenv("INDEX_VERSION", "dev")

    # --- Redis ---
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    REDIS_ENABLED: int = int(os.getenv("REDIS_ENABLED", "1"))
    REDIS_REQUIRED: int = int(os.getenv("REDIS_REQUIRED", "0"))

    # --- Guardrail ---
    MIN_SCORE_STRICT: float = float(os.getenv("MIN_SCORE_STRICT", "0.0"))

    # --- Rerank ---
    RERANK_CANDIDATES_K: int = int(os.getenv("RERANK_CANDIDATES_K", "30"))
    RERANK_KEEP_N: int = int(os.getenv("RERANK_KEEP_N", "5"))
    RERANK_MIN_KEEP: int = int(os.getenv("RERANK_MIN_KEEP", "1"))
    RERANK_MODEL: str = os.getenv("RERANK_MODEL", "gpt-4o-mini")
    RERANK_TIMEOUT_S: float = float(os.getenv("RERANK_TIMEOUT_S", "30"))
    RERANK_RETRIES: int = int(os.getenv("RERANK_RETRIES", "1"))

    # --- Quality metrics v2 ---
    QUALITY_TARGET_CHUNKS: int = int(os.getenv("QUALITY_TARGET_CHUNKS", "3"))
    QUALITY_GAP_REF: float = float(os.getenv("QUALITY_GAP_REF", "0.15"))
    QUALITY_W1: float = float(os.getenv("QUALITY_W1", "0.55"))
    QUALITY_W2: float = float(os.getenv("QUALITY_W2", "0.30"))
    QUALITY_W3: float = float(os.getenv("QUALITY_W3", "0.15"))
    MIN_CONFIDENCE: float = float(os.getenv("MIN_CONFIDENCE", "0.25"))

    # --- SingleFlight ---
    SINGLEFLIGHT_ENABLED: int = int(os.getenv("SINGLEFLIGHT_ENABLED", "1"))
    SINGLEFLIGHT_LOCK_TTL_S: int = int(os.getenv("SINGLEFLIGHT_LOCK_TTL_S", "30"))
    SINGLEFLIGHT_WAIT_TIMEOUT_S: int = int(os.getenv("SINGLEFLIGHT_WAIT_TIMEOUT_S", "25"))
    SINGLEFLIGHT_POLL_MS: int = int(os.getenv("SINGLEFLIGHT_POLL_MS", "120"))

    # --- Timeout ---
    API_HARD_TIMEOUT_S: float = float(os.getenv("API_HARD_TIMEOUT_S", "12"))

    # --- Rate Limit ---
    RATE_LIMIT_ENABLED: int = int(os.getenv("RATE_LIMIT_ENABLED", "1"))
    RATE_LIMIT_PER_IP_RPS: float = float(os.getenv("RATE_LIMIT_PER_IP_RPS", "5"))
    RATE_LIMIT_PER_KEY_RPS: float = float(os.getenv("RATE_LIMIT_PER_KEY_RPS", "10"))
    RATE_LIMIT_BURST: int = int(os.getenv("RATE_LIMIT_BURST", "20"))
    RATE_LIMIT_WINDOW_S: int = int(os.getenv("RATE_LIMIT_WINDOW_S", "60"))

    # --- Retry ---
    RETRY_AFTER_S: int = int(os.getenv("RETRY_AFTER_S", "2"))



settings = Settings()