"""A small in-memory vector store with cosine similarity search."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VectorRecord:
    """A stored chunk and its embedding."""

    chunk_text: str
    source: str
    embedding: np.ndarray


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk and cosine similarity score."""

    chunk_text: str
    source: str
    score: float


class VectorStore:
    """Store vectors in memory and return cosine-similarity matches."""

    def __init__(self) -> None:
        self._records: list[VectorRecord] = []

    @property
    def count(self) -> int:
        return len(self._records)

    def add(self, chunk_text: str, source: str, embedding: np.ndarray) -> None:
        """Add one chunk and validate its embedding dimension."""

        vector = np.asarray(embedding, dtype=np.float64)
        if vector.ndim != 1 or vector.size == 0:
            msg = "embedding must be a non-empty one-dimensional vector"
            raise ValueError(msg)
        if self._records and vector.shape != self._records[0].embedding.shape:
            msg = "all embeddings must have the same dimension"
            raise ValueError(msg)
        self._records.append(VectorRecord(chunk_text, source, vector))

    def add_many(
        self,
        chunks: list[str],
        source: str,
        embeddings: np.ndarray,
    ) -> None:
        """Add multiple chunks from one source."""

        matrix = np.asarray(embeddings, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            msg = "embeddings must contain one row per chunk"
            raise ValueError(msg)
        for chunk, embedding in zip(chunks, matrix, strict=True):
            self.add(chunk, source, embedding)

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[SearchResult]:
        """Return top_k chunks ranked by cosine similarity."""

        if top_k <= 0:
            msg = "top_k must be greater than zero"
            raise ValueError(msg)
        if not self._records:
            return []

        query = np.asarray(query_embedding, dtype=np.float64)
        if query.ndim != 1 or query.size == 0:
            msg = "query embedding must be a non-empty one-dimensional vector"
            raise ValueError(msg)
        if query.shape != self._records[0].embedding.shape:
            msg = "query embedding dimension does not match stored vectors"
            raise ValueError(msg)

        query_norm = np.linalg.norm(query)
        scored: list[SearchResult] = []
        for record in self._records:
            record_norm = np.linalg.norm(record.embedding)
            if query_norm == 0.0 or record_norm == 0.0:
                score = 0.0
            else:
                score = float(
                    np.dot(query, record.embedding) / (query_norm * record_norm)
                )
            scored.append(SearchResult(record.chunk_text, record.source, score))

        scored.sort(key=lambda result: result.score, reverse=True)
        return scored[:top_k]

