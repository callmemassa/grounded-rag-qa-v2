"""
Local response cache for the RAG pipeline.

Builds a stable cache key from the normalized question + index fingerprint +
prompt/versioned settings, then stores full JSON responses in SQLite (WAL).
Used for quick dev/prod warm-cache without Redis.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from app.config import settings

ART_DIR = Path("data/artifacts/index")
STATS_JSON = ART_DIR / "stats.json"


def normalize_question(q: str) -> str:
    q = (q or "").strip().strip('"').strip("'")
    q = q.lower()
    q = re.sub(r"\s+", " ", q)
    return q


def _safe_read_text(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8")
    except Exception:
        return ""


def get_index_version() -> str:
    if STATS_JSON.exists():
        try:
            obj = json.loads(_safe_read_text(STATS_JSON) or "{}")
            parts = {
                "documents": obj.get("documents"),
                "chunks": obj.get("chunks"),
                "embed_model": obj.get("embed_model"),
                "faiss_index_path": obj.get("faiss_index_path"),
            }
            raw = json.dumps(parts, sort_keys=True, ensure_ascii=False)
            return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        except Exception:
            pass

    faiss_path = ART_DIR / "faiss.index"
    if faiss_path.exists():
        st = faiss_path.stat()
        raw = f"{st.st_size}:{int(st.st_mtime)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]

    return "no_index"


def get_pipeline_version() -> str:
    v = getattr(settings, "PROMPT_VERSION", None) or os.getenv("PROMPT_VERSION") or "v1"
    return str(v)


def make_cache_key(question: str) -> str:
    nq = normalize_question(question)

    fingerprint = {
        "q": nq,
        "index": get_index_version(),
        "pipe": get_pipeline_version(),
        "top_k": int(getattr(settings, "TOP_K", 5)),
        "min_score": float(getattr(settings, "MIN_SCORE", 0.0)),
        "llm_model": str(getattr(settings, "LLM_MODEL", "")),
        "llm_temp": float(getattr(settings, "LLM_TEMPERATURE", 0.0)),
        "llm_max_out": int(getattr(settings, "LLM_MAX_OUTPUT_TOKENS", 0)),
        "embed_model": str(getattr(settings, "EMBEDDING_MODEL", "")),
    }

    raw = json.dumps(fingerprint, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class CacheRow:
    key: str
    answer_json: str
    created_at: int


class SQLiteCache:
    def __init__(self, db_path: Path = Path("data/artifacts/cache/cache.sqlite")):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # One connection for process; ok for local dev + uvicorn single process.
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    answer_json TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                )
                """
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_cache_created_at ON cache(created_at);")
            self._conn.commit()

    def get(self, key: str) -> Optional[str]:
        ttl = int(getattr(settings, "CACHE_TTL_S", 0) or 0)
        with self._lock:
            if ttl > 0:
                cutoff = int(time.time()) - ttl
                cur = self._conn.execute(
                    "SELECT answer_json FROM cache WHERE key = ? AND created_at >= ? LIMIT 1",
                    (key, cutoff),
                )
            else:
                cur = self._conn.execute("SELECT answer_json FROM cache WHERE key = ? LIMIT 1", (key,))
            row = cur.fetchone()
            return row[0] if row else None

    def set(self, key: str, value_json: str) -> None:
        now = int(time.time())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO cache(key, answer_json, created_at)
                VALUES(?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    answer_json=excluded.answer_json,
                    created_at=excluded.created_at
                """,
                (key, value_json, now),
            )
            self._conn.commit()