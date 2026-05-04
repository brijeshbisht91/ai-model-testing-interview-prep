import os
from pathlib import Path

import pytest

from src.chunking import chunk_text
from src.documents import load_documents_from_dir
from src.rag_store import RagVectorStore


@pytest.mark.slow
@pytest.mark.skipif(os.getenv("RUN_SLOW") != "1", reason="Set RUN_SLOW=1 to run embedding+FAISS integration test")
def test_retrieval_prefers_fd_doc_for_fd_question() -> None:
    root = Path(__file__).resolve().parents[1]
    docs = load_documents_from_dir(root / "data" / "documents")
    chunks = []
    for name, text in docs.items():
        chunks.extend(chunk_text(text, doc_id=name, size=800, overlap=120))

    store = RagVectorStore()                
    store.add_chunks(chunks)
    hits = store.search("What is a fixed deposit?", k=3)
    assert hits
    top_names = [h.chunk.doc_id for h in hits]
    assert "01_fixed_deposit_india.txt" in top_names[:2]
