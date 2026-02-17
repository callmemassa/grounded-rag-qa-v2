from __future__ import annotations
import argparse
import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from openai import OpenAI

from app.config import settings
from app.rag.embedder import Embedder
from app.rag.retriever_faiss import Retriever


CASES_PATH_DEFAULT = Path("eval/cases.jsonl")


@dataclass
class Case:
    id: str
    question: str
    expectation: str
    expected_doc_id: Optional[str]
    must_include: List[str]
    keywords: List[str]


def load_cases(path: Path) -> List[Case]:
    cases: List[Case] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            obj = json.loads(line)
            cid = str(obj.get("id") or f"case_{line_no}")
            q = str(obj.get("question") or "").strip()
            exp = str(obj.get("expectation") or "").strip()

            if not q:
                raise ValueError(f"Empty question in {path}:{line_no}")
            if exp not in {"should_answer", "should_refuse"}:
                raise ValueError(f"Bad expectation in {path}:{line_no}: {exp}")

            expected_doc_id = obj.get("expected_doc_id")
            if expected_doc_id is not None:
                expected_doc_id = str(expected_doc_id).strip() or None

            must = obj.get("must_include") or []
            kws = obj.get("keywords") or []

            if not isinstance(must, list):
                raise ValueError(f"must_include must be list in {path}:{line_no}")
            if not isinstance(kws, list):
                raise ValueError(f"keywords must be list in {path}:{line_no}")

            cases.append(
                Case(
                    id=cid,
                    question=q,
                    expectation=exp,
                    expected_doc_id=expected_doc_id,
                    must_include=[str(x) for x in must],
                    keywords=[str(x) for x in kws],
                )
            )

    return cases


def _percentile(values: Sequence[int], p: float) -> Optional[float]:
    if not values:
        return None
    if p <= 0:
        return float(min(values))
    if p >= 100:
        return float(max(values))
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return float(s[f])
    return float(s[f] + (s[c] - s[f]) * (k - f))


def _expected_doc_id(case: Case) -> Optional[str]:
    if case.expectation != "should_answer":
        return None
    if case.expected_doc_id:
        return case.expected_doc_id
    if case.must_include:
        return case.must_include[0]
    return None


def _hit_doc_ids(hits: Any) -> List[str]:
    out: List[str] = []
    for h in (hits or []):
        meta = getattr(h, "meta", None)
        doc_id = getattr(meta, "doc_id", None) if meta else None
        if doc_id:
            out.append(str(doc_id))
    return out


def _fmt(v: Optional[float], nd: int = 4) -> str:
    if v is None:
        return "None"
    return f"{v:.{nd}f}"


def main() -> int:
    p = argparse.ArgumentParser(description="Retrieval eval (no LLM): hit@k / empty_rate / score stats")
    p.add_argument("--cases", type=str, default=str(CASES_PATH_DEFAULT))
    p.add_argument(
        "--ks",
        type=str,
        default="3,5,10",
        help="Comma-separated K values to evaluate (prod-like). Example: 5,10,20",
    )
    p.add_argument("--min_score", type=float, default=None, help="Override MIN_SCORE from env")
    p.add_argument("--print_failures_only", action="store_true")
    args = p.parse_args()

    cases_path = Path(args.cases)
    if not cases_path.exists():
        raise RuntimeError(f"Missing cases file: {cases_path}")

    cases = load_cases(cases_path)

    ks = []
    for x in args.ks.split(","):
        x = x.strip()
        if not x:
            continue
        ks.append(int(x))
    if not ks:
        raise ValueError("No ks provided")
    ks = sorted(set(ks))

    # init deps once
    client = OpenAI(api_key=settings.OPENAI_API_KEY)

    embedder = Embedder(
        client=client,
        model=settings.EMBEDDING_MODEL,
        batch_size=1,
        timeout_s=settings.EMBED_TIMEOUT_S,
        retries=settings.EMBED_RETRIES,
        logger=None,
        price_input_per_1m=settings.PRICE_EMBED_INPUT,
    )

    # Retriever has its own top_k, but we override per call
    retriever = Retriever(
        client=client,
        embedder=embedder,
        min_score=(args.min_score if args.min_score is not None else float(settings.MIN_SCORE)),
        top_k=max(ks),
    )

    # per-K counters
    total_answer = sum(1 for c in cases if c.expectation == "should_answer")
    total_refuse = sum(1 for c in cases if c.expectation == "should_refuse")

    # metrics per K
    hit_ok: Dict[int, int] = {k: 0 for k in ks}
    empty_cnt: Dict[int, int] = {k: 0 for k in ks}
    max_scores: Dict[int, List[float]] = {k: [] for k in ks}
    avg_scores: Dict[int, List[float]] = {k: [] for k in ks}
    lat_ms: Dict[int, List[int]] = {k: [] for k in ks}

    print("\nRETRIEVAL EVAL (no LLM)")
    print("----------------------")
    print(f"cases: {len(cases)} | should_answer: {total_answer} | should_refuse: {total_refuse}")
    print(f"threshold(MIN_SCORE): {args.min_score if args.min_score is not None else settings.MIN_SCORE}")
    print(f"ks: {ks}\n")


    for c in cases:
        exp_doc = _expected_doc_id(c)

        per_k_rows: List[str] = []

        for k in ks:
            try:
                hits, m = retriever.retrieve(c.question, top_k=k)
            except Exception as e:
                # Infra error: print and skip this k
                row = f"K={k} ERROR {type(e).__name__}: {e}"
                per_k_rows.append(row)
                continue

            lat_ms[k].append(int(getattr(m, "total_latency_ms", 0) or 0))

            # stats
            if getattr(m, "max_score", None) is not None:
                max_scores[k].append(float(m.max_score))
            if getattr(m, "avg_score", None) is not None:
                avg_scores[k].append(float(m.avg_score))

            # empty
            if len(hits) == 0:
                empty_cnt[k] += 1

            # hit@k for answer-cases only
            hit = True
            if c.expectation == "should_answer":
                if not exp_doc:
                    hit = True
                else:
                    docs = _hit_doc_ids(hits)
                    hit = (exp_doc in docs)
                if hit:
                    hit_ok[k] += 1

            # per-case line
            if c.expectation == "should_answer":
                note = "-"
                if exp_doc:
                    if len(hits) == 0:
                        note = "no_hits"
                    elif not hit:
                        note = "missed_expected"
                per_k_rows.append(
                    f"K={k} hits={len(hits)} max={_fmt(getattr(m,'max_score',None))} avg={_fmt(getattr(m,'avg_score',None))} hit={hit} | {note}"
                )
            else:
                per_k_rows.append(
                    f"K={k} hits={len(hits)} max={_fmt(getattr(m,'max_score',None))} avg={_fmt(getattr(m,'avg_score',None))}"
                )

        # print policy
        if args.print_failures_only and c.expectation == "should_answer":
            # fail if ANY K misses expected (strict) OR if empty at max K
            max_k = max(ks)
            show = True
            # if exp_doc exists, require hit at max_k
            if exp_doc:
                try:
                    hits_max, _mmax = retriever.retrieve(c.question, top_k=max_k)
                    docs_max = _hit_doc_ids(hits_max)
                    show = (len(hits_max) == 0) or (exp_doc not in docs_max)
                except Exception:
                    show = True
            else:
                # if no expected, only show if empty at max_k
                try:
                    hits_max, _mmax = retriever.retrieve(c.question, top_k=max_k)
                    show = (len(hits_max) == 0)
                except Exception:
                    show = True

            if not show:
                continue

        print(f"[{c.id}] exp={c.expectation} | q={c.question}")
        for row in per_k_rows:
            print("  " + row)
        if c.expectation == "should_answer" and exp_doc:
            print(f"  expected_doc_id: {exp_doc}")
        print()

    # --- summary ---
    def rate(x: int, d: int) -> float:
        return (x / d) if d > 0 else 0.0

    print("\nSUMMARY")
    print("-------")
    for k in ks:
        denom = total_answer if total_answer > 0 else 1
        hit = hit_ok[k]
        hit_rate = rate(hit, denom)

        empty_rate = rate(empty_cnt[k], len(cases))  # diagnostic over all cases
        # stats
        max_avg = statistics.mean(max_scores[k]) if max_scores[k] else None
        avg_avg = statistics.mean(avg_scores[k]) if avg_scores[k] else None

        p50 = _percentile(lat_ms[k], 50) if lat_ms[k] else None
        p95 = _percentile(lat_ms[k], 95) if lat_ms[k] else None

        print(
            f"K={k} | hit@k: {hit}/{total_answer} = {hit_rate:.2f} | "
            f"empty_rate(all): {empty_cnt[k]}/{len(cases)} = {empty_rate:.2f} | "
            f"mean(max_score): {_fmt(max_avg)} | mean(avg_score): {_fmt(avg_avg)} | "
            f"latency_ms p50={_fmt(p50,1)} p95={_fmt(p95,1)}"
        )

    print("\nOK\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())