"""Build a small RAG index from PDFs + optional stub generation."""

from __future__ import annotations

from pathlib import Path

from .chunking import Chunk, chunk_text
from .documents import load_documents_from_dir
from .rag_store import RagVectorStore, RetrievedChunk


def build_index_from_doc_dir(doc_dir: Path, chunk_size: int = 800, chunk_overlap: int = 120) -> RagVectorStore:
    docs = load_documents_from_dir(doc_dir)
    store = RagVectorStore()
    all_chunks: list[Chunk] = []
    for filename, text in docs.items():
        if not text:
            continue
        all_chunks.extend(chunk_text(text, doc_id=filename, size=chunk_size, overlap=chunk_overlap))
    store.add_chunks(all_chunks)
    return store


def format_context(hits: list[RetrievedChunk], max_chars: int = 4000) -> str:
    parts: list[str] = []
    used = 0
    for h in hits:
        header = f"[{h.chunk.doc_id} #{h.chunk.chunk_id} | score={h.score:.3f}]\n"
        block = header + h.chunk.text
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
    return "\n\n---\n\n".join(parts)


def stub_llm_answer(query: str, context: str) -> str:
    """No API key required: demonstrates the *testing* surface area for RAG."""
    if not context.strip():
        return "I don't know — no relevant context was retrieved."
    return (
        "STUB GENERATION (replace with real LLM):\n"
        f"- Query: {query}\n"
        "- The answer should be grounded ONLY in the context below.\n"
        "- In interviews: you validate faithfulness (supported by context) vs hallucination.\n\n"
        f"CONTEXT:\n{context}"
    )
