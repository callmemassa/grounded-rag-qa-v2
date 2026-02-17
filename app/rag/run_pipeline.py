"""
CLI entry point for running the RAG pipeline.

Parses a question from command line arguments, executes the full retrieval and
generation pipeline, and prints the resulting response as JSON.
Intended for local testing, debugging, and manual inspection of pipeline output.
"""

from __future__ import annotations
import argparse
import json

from app.rag.pipeline import answer


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RAG pipeline")
    parser.add_argument("question", type=str, help="Question to ask")
    args = parser.parse_args()

    res = answer(args.question)

    print(json.dumps(res.model_dump(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())