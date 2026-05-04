#!/usr/bin/env python3
"""Build a FAISS index from files in data/documents (PDF/TXT/MD)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.chunking import chunk_text
from src.documents import load_documents_from_dir
from src.rag_store import RagVectorStore


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--docs", type=Path, default=Path("data/documents"))
    p.add_argument("--out", type=Path, default=Path("artifacts/index"))
    p.add_argument("--chunk-size", type=int, default=800)
    p.add_argument("--chunk-overlap", type=int, default=120)
    args = p.parse_args()

    docs = load_documents_from_dir(args.docs)
    if not docs:
        raise SystemExit(f"No documents found in {args.docs} (add .pdf, .txt, or .md)")

    all_chunks = []
    for name, text in docs.items():
        if not text:
            continue
        all_chunks.extend(chunk_text(text, doc_id=name, size=args.chunk_size, overlap=args.chunk_overlap))

    store = RagVectorStore()
    store.add_chunks(all_chunks)
    store.save(args.out)
    print(f"Indexed {len(docs)} docs -> {len(all_chunks)} chunks")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
