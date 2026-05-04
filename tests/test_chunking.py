from src.chunking import chunk_text


def test_chunking_splits_and_overlaps() -> None:
    text = "x" * 2000
    chunks = chunk_text(text, doc_id="doc.txt", size=500, overlap=50)
    assert len(chunks) >= 3
    assert all(c.doc_id == "doc.txt" for c in chunks)
    assert chunks[0].chunk_id == 0


def test_empty_text_returns_no_chunks() -> None:
    assert chunk_text("   ", doc_id="doc.txt") == []
