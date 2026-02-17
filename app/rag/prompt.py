"""
Prompt construction for RAG answer generation.

Builds strict system and user prompts with embedded context snippets.
Enforces JSON-only output, citation rules, and refusal behavior.
Supports full and partial answer modes based on upstream decision logic.
"""

from __future__ import annotations

from typing import List, Dict, Any

from app.rag.types import SearchHit

SYSTEM_RULES_ANSWER = """You are a strict RAG assistant.

You MUST return ONLY valid JSON (no markdown, no prose, no code fences).
The JSON must have exactly two keys: answer, citations.

Rules:
1) Use ONLY the provided context snippets.
2) If the context does not contain the answer, return:
   {"answer":"I don't know based on the provided documents.","citations":[]}
3) Do NOT use general knowledge. Do NOT guess. Do NOT invent.
4) If you answer, you MUST include at least 1 citation that directly supports the answer.
5) citations may reference ONLY the provided snippets by (doc_id, chunk_id, page).
7) If at least one snippet directly contains the answer, you MUST answer (do NOT refuse).
"""

SYSTEM_RULES_PARTIAL = """You are a strict RAG assistant.

You MUST return ONLY valid JSON (no markdown, no prose, no code fences).
The JSON must have exactly two keys: answer, citations.

Rules:
1) Use ONLY the provided context snippets.
2) You MAY answer PARTIALLY if only part of the answer is supported by context.
3) Any factual statement must be supported by citations. If something is not supported, do NOT state it.
4) If the context does not contain ANY useful part of the answer, return:
   {"answer":"I don't know based on the provided documents.","citations":[]}
5) Do NOT use general knowledge. Do NOT guess. Do NOT invent.
6) citations may reference ONLY the provided snippets by (doc_id, chunk_id, page).
7) When answering partially, explicitly state limitation in the answer (e.g. "The documents only specify X; they do not specify Y.").
8) If you answer, you MUST include a limitation sentence starting with ‘Limitations:'.
"""

def _format_context(hits: List[SearchHit]) -> str:
    if not hits:
        return ""

    blocks: List[str] = []
    for i, h in enumerate(hits, start=1):
        m = h.meta
        page_str = f", page={m.page}" if m.page is not None else ""
        src = m.path or m.doc_id
        blocks.append(
            f"[{i}] doc_id={m.doc_id}, chunk_id={m.chunk_id}{page_str}, source={src}\n"
            f"snippet:\n{h.text}\n"
        )
    return "\n---\n".join(blocks)

def build(question: str, hits: List[SearchHit], *, mode: str = "answer") -> List[Dict[str, Any]]:
    question = (question or "").strip()
    context = _format_context(hits)

    system_rules = SYSTEM_RULES_PARTIAL if mode == "partial" else SYSTEM_RULES_ANSWER

    user_prompt = f"""QUESTION:
{question}

CONTEXT SNIPPETS:
{context if context else "(no context snippets)"}

Return ONLY valid JSON in exactly this shape:
{{
  "answer": "string",
  "citations": [{{"doc_id": "string", "chunk_id": 0, "page": 1}}]
}}

Rules for citations:
- cite ONLY snippets that support the answer
- if unsure / not found in context -> answer must be:
  "I don't know based on the provided documents."
  and citations must be []
"""

    return [
        {"role": "system", "content": system_rules},
        {"role": "user", "content": user_prompt},
    ]