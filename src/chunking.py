"""Simple character-based chunking (good enough for interview demos)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: int
    text: str


def chunk_text(text: str, doc_id: str, size: int = 100, overlap: int = 120) -> list[Chunk]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Invalid chunk size/overlap")
    text = text.strip()
    if not text:
        return []

    chunks: list[Chunk] = []
    start = 0
    cid = 0
    while start < len(text):
        end = min(len(text), start + size)
        piece = text[start:end].strip()
        if piece:
            chunks.append(Chunk(doc_id=doc_id, chunk_id=cid, text=piece))
            cid += 1
        if end == len(text):
            break
        start = end - overlap
    return chunks
