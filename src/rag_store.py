"""Vector retrieval for the RAG demo (TF‑IDF + cosine similarity).

For interviews, the important testing ideas are the same as embedding + FAISS:
chunking, retrieval precision/recall, context formatting, and faithfulness checks.
"""

from __future__ import annotations

import pickle
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .chunking import Chunk


@dataclass
class RetrievedChunk:
    score: float
    chunk: Chunk


class RagVectorStore:
    def __init__(self, max_features: int = 6000) -> None:
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words="english",
            ngram_range=(1, 2),
        )
        self._matrix: csr_matrix | None = None
        self.chunks: list[Chunk] = []

    def add_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        if self._matrix is not None:
            raise ValueError("This demo RAG store is built in a single pass (re-create to rebuild).")
        texts = [c.text for c in chunks]
        self._matrix = self.vectorizer.fit_transform(texts)
        self.chunks = list(chunks)

    def search(self, query: str, k: int = 4) -> list[RetrievedChunk]:
        if self._matrix is None or not self.chunks:
            return []
        q = self.vectorizer.transform([query])
        sims = cosine_similarity(q, self._matrix)[0]
        k = min(k, len(self.chunks))
        idx = np.argsort(-sims)[:k]
        out: list[RetrievedChunk] = []
        for i in idx.tolist():
            out.append(RetrievedChunk(score=float(sims[i]), chunk=self.chunks[int(i)]))
        return out

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "max_features": self.max_features,
            "vectorizer": self.vectorizer,
            "matrix": self._matrix,
            "chunks": [asdict(c) for c in self.chunks],
        }
        with (directory / "tfidf_store.pkl").open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, directory: Path) -> "RagVectorStore":
        with (directory / "tfidf_store.pkl").open("rb") as f:
            payload = pickle.load(f)
        store = cls(max_features=int(payload["max_features"]))
        store.vectorizer = payload["vectorizer"]
        store._matrix = payload["matrix"]
        store.chunks = [Chunk(**c) for c in payload["chunks"]]
        return store
