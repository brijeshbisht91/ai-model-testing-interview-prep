#!/usr/bin/env python3
"""Run a query through retrieval + stub generation (no API key required)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ollama_client import ollama_chat, rag_ollama_messages
from src.rag_pipeline import format_context, stub_llm_answer
from src.rag_store import RagVectorStore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, default=Path("artifacts/index"))
    ap.add_argument("--query", type=str, required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument(
        "--min-score",
        type=float,
        default=0.0,
        help="Drop weak retrievals (higher values reduce irrelevant context for unrelated questions).",
    )
    ap.add_argument(
        "--ollama",
        action="store_true",
        help="Call a local Ollama server for generation (requires `ollama serve` and a pulled model).",
    )
    ap.add_argument(
        "--ollama-model",
        type=str,
        default="llama3.2",
        help="Ollama model tag (must match `ollama list`, e.g. llama3.2 or llama3.2:latest).",
    )
    ap.add_argument(
        "--ollama-url",
        type=str,
        default="http://127.0.0.1:11434",
        help="Ollama API base URL (default: local server).",
    )
    args = ap.parse_args()

    store = RagVectorStore.load(args.index)
    hits = [h for h in store.search(args.query, k=args.k) if h.score >= args.min_score]
    ctx = format_context(hits)
    print("=== RETRIEVAL ===")
    if not hits:
        print("(no hits)")
    else:
        for h in hits:
            preview = h.chunk.text.replace("\n", " ")[:160]
            print(f"- {h.chunk.doc_id} #{h.chunk.chunk_id} score={h.score:.3f}: {preview}...")

    if args.ollama:
        print("\n=== GENERATION (Ollama) ===")
        if not ctx.strip():
            print(stub_llm_answer(args.query, ctx))
        else:
            msgs = rag_ollama_messages(args.query, ctx)
            print(ollama_chat(msgs, model=args.ollama_model, base_url=args.ollama_url))
    else:
        print("\n=== GENERATION (stub) ===")
        print(stub_llm_answer(args.query, ctx))


if __name__ == "__main__":
    main()
