"""Embedding client interface and offline/optional implementations."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from typing import Protocol
from urllib.request import Request, urlopen

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from src.config import (
    DEFAULT_EMBEDDING_BASE_URL,
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_EMBEDDING_MODEL,
)


class EmbeddingClient(Protocol):
    """Minimal embedding interface used by the RAG pipeline."""

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return one vector per input text."""


class OfflineEmbeddingClient:
    """Deterministic hashed bag-of-words embeddings for offline use."""

    def __init__(self, dimension: int = DEFAULT_EMBEDDING_DIMENSION) -> None:
        if dimension <= 0:
            msg = "dimension must be greater than zero"
            raise ValueError(msg)
        self.dimension = dimension
        self._vectorizer = HashingVectorizer(
            n_features=dimension,
            alternate_sign=False,
            norm="l2",
            lowercase=True,
        )

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Create deterministic vectors with a consistent shape."""

        text_list = list(texts)
        if not text_list:
            return np.empty((0, self.dimension), dtype=np.float64)
        matrix = self._vectorizer.transform(text_list)
        return matrix.toarray().astype(np.float64)


class OpenAICompatibleEmbeddingClient:
    """Optional API client for an OpenAI-compatible embeddings endpoint."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = DEFAULT_EMBEDDING_BASE_URL,
        model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        resolved_key = api_key or os.getenv("EMBEDDING_API_KEY")
        if not resolved_key:
            msg = "EMBEDDING_API_KEY is required for API embeddings"
            raise ValueError(msg)
        self.api_key = resolved_key
        self.base_url = base_url.rstrip("/")
        self.model = model

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Call an OpenAI-compatible embeddings endpoint."""

        text_list = list(texts)
        if not text_list:
            return np.empty((0, 0), dtype=np.float64)

        payload = json.dumps({"model": self.model, "input": text_list}).encode()
        request = Request(
            f"{self.base_url}/embeddings",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))

        rows = sorted(body["data"], key=lambda row: row["index"])
        vectors = [row["embedding"] for row in rows]
        if len(vectors) != len(text_list):
            msg = "embedding endpoint returned an unexpected number of vectors"
            raise ValueError(msg)
        matrix = np.asarray(vectors, dtype=np.float64)
        if matrix.ndim != 2:
            msg = "embedding endpoint returned invalid vectors"
            raise ValueError(msg)
        return matrix

