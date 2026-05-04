from src.chunking import Chunk
from src.rag_pipeline import format_context, stub_llm_answer
from src.rag_store import RetrievedChunk


def test_stub_llm_unknown_without_context() -> None:
    out = stub_llm_answer("unrelated", "")
    assert "don't know" in out.lower()


def test_format_context_respects_max_chars() -> None:
    hits = [
        RetrievedChunk(score=0.9, chunk=Chunk(doc_id="a.txt", chunk_id=0, text="z" * 120)),
        RetrievedChunk(score=0.8, chunk=Chunk(doc_id="b.txt", chunk_id=1, text="y" * 120)),
    ]
    ctx = format_context(hits, max_chars=220)
    assert 0 < len(ctx) <= 260
    assert "b.txt" not in ctx  # second hit should not fit under the tight cap
