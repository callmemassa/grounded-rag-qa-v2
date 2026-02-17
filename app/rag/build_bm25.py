"""
Offline BM25 index builder.

Reads chunked documents from chunks.jsonl and computes BM25 statistics:
term frequencies, document frequencies, IDF values and document lengths.
The result is written to bm25.json and later used by the BM25 retriever
at query time (no recomputation on requests).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

ART_DIR = Path("data/artifacts/index")
CHUNKS_JSONL = ART_DIR / "chunks.jsonl"
BM25_JSON = ART_DIR / "bm25.json"

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")

def tokenize(text: str) -> list[str]:
    t = (text or "").lower()
    return TOKEN_RE.findall(t)

def main() -> int:
    rows = []
    with CHUNKS_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    # doc freqs
    N = len(rows)
    df: dict[str, int] = defaultdict(int)
    doc_len: list[int] = []
    tfs: list[dict[str, int]] = []

    for r in rows:
        tokens = tokenize(r.get("text", ""))
        doc_len.append(len(tokens))
        tf = Counter(tokens)
        tfs.append(dict(tf))

        seen = set(tf.keys())
        for tok in seen:
            df[tok] += 1

    avgdl = (sum(doc_len) / N) if N else 0.0

    # compute idf (BM25-style)
    idf: dict[str, float] = {}
    for tok, dfi in df.items():
        # classic BM25 idf
        idf[tok] = math.log(1 + (N - dfi + 0.5) / (dfi + 0.5))

    payload = {
        "N": N,
        "avgdl": avgdl,
        "doc_len": doc_len,
        "idf": idf,
        "tfs": tfs,  # list aligned with chunks.jsonl row index
        "token_re": TOKEN_RE.pattern,
    }

    BM25_JSON.parent.mkdir(parents=True, exist_ok=True)
    BM25_JSON.write_text(json.dumps(payload), encoding="utf-8")
    print(f"OK: wrote {BM25_JSON} (N={N}, avgdl={avgdl:.2f})")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())