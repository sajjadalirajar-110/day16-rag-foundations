"""A small in-memory vector store with cosine similarity search."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class VectorRecord:
    """A stored chunk and its embedding."""

    chunk_text: str
    source: str
    chunk_index: int
    embedding: np.ndarray


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk and cosine similarity score."""

    chunk_text: str
    source: str
    chunk_index: int
    score: float


class VectorStore:
    """Store vectors in memory and return cosine-similarity matches."""

    def __init__(self) -> None:
        self._records: list[VectorRecord] = []

    @property
    def count(self) -> int:
        return len(self._records)

    def add(
        self,
        chunk_text: str,
        source: str,
        embedding: np.ndarray,
        chunk_index: int = 0,
    ) -> None:
        """Add one chunk and validate its embedding dimension."""

        vector = np.asarray(embedding, dtype=np.float64)
        if vector.ndim != 1 or vector.size == 0:
            msg = "embedding must be a non-empty one-dimensional vector"
            raise ValueError(msg)
        if self._records and vector.shape != self._records[0].embedding.shape:
            msg = "all embeddings must have the same dimension"
            raise ValueError(msg)
        if chunk_index < 0:
            msg = "chunk_index cannot be negative"
            raise ValueError(msg)
        self._records.append(
            VectorRecord(chunk_text, source, chunk_index, vector)
        )

    def add_many(
        self,
        chunks: list[str],
        source: str,
        embeddings: np.ndarray,
        chunk_indices: list[int] | None = None,
    ) -> None:
        """Add multiple chunks from one source."""

        matrix = np.asarray(embeddings, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            msg = "embeddings must contain one row per chunk"
            raise ValueError(msg)
        indices = (
            list(range(len(chunks)))
            if chunk_indices is None
            else chunk_indices
        )
        if len(indices) != len(chunks):
            msg = "chunk_indices must contain one index per chunk"
            raise ValueError(msg)
        for chunk, embedding, chunk_index in zip(
            chunks, matrix, indices, strict=True
        ):
            self.add(chunk, source, embedding, chunk_index)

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
            scored.append(
                SearchResult(
                    record.chunk_text,
                    record.source,
                    record.chunk_index,
                    score,
                )
            )

        scored.sort(key=lambda result: result.score, reverse=True)
        return scored[:top_k]

    def source_stats(self, source: str) -> dict[str, int | str]:
        """Return basic chunk and approximate-length metadata for a source."""

        records = [record for record in self._records if record.source == source]
        if not records:
            msg = f"source document is not indexed: {source}"
            raise ValueError(msg)
        return {
            "source": source,
            "chunk_count": len(records),
            "approximate_length_words": sum(
                len(record.chunk_text.split()) for record in records
            ),
            "approximate_length_chars": sum(
                len(record.chunk_text) for record in records
            ),
        }

    def save(self, path: str | Path) -> None:
        """Persist embedded chunks and metadata to a JSON index."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "records": [
                {
                    "chunk_text": record.chunk_text,
                    "source": record.source,
                    "chunk_index": record.chunk_index,
                    "embedding": record.embedding.tolist(),
                }
                for record in self._records
            ],
        }
        destination.write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> VectorStore:
        """Load a JSON index and validate its records."""

        source = Path(path)
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            msg = f"invalid JSON index: {source}"
            raise ValueError(msg) from exc

        if payload.get("version") != 1 or not isinstance(
            payload.get("records"), list
        ):
            msg = f"unsupported or invalid index: {source}"
            raise ValueError(msg)

        store = cls()
        for record in payload["records"]:
            try:
                store.add(
                    record["chunk_text"],
                    record["source"],
                    np.asarray(record["embedding"], dtype=np.float64),
                    record["chunk_index"],
                )
            except (KeyError, TypeError, ValueError) as exc:
                msg = f"invalid record in index: {source}"
                raise ValueError(msg) from exc
        return store

