"""RAG retrieval, grounded prompt construction, and answer generation."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Protocol
from urllib.request import Request, urlopen

from src.config import (
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
)
from src.embeddings import EmbeddingClient
from src.vector_store import SearchResult, VectorStore


class LLMClient(Protocol):
    """Minimal LLM interface used by the RAG pipeline."""

    def generate(self, prompt: str) -> str:
        """Generate a response from a grounded prompt."""


@dataclass(frozen=True)
class RAGResponse:
    """An answer and the context used to produce it."""

    answer: str
    retrieved: list[SearchResult]


class FakeLLMClient:
    """Offline fake that cites the context supplied in the prompt."""

    def generate(self, prompt: str) -> str:
        match = re.search(r"Context:\n(.*?)\n\nQuestion:", prompt, re.DOTALL)
        if not match:
            return "I don't have enough context to answer."
        context = match.group(1).strip()
        sources = re.findall(r"\[Source: ([^\]]+)\]", context)
        citations = ", ".join(dict.fromkeys(sources))
        return (
            f"Grounded answer based on the provided context: {context}\n"
            f"Citations: {citations}"
        )


class OpenAICompatibleLLMClient:
    """Optional API client for an OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = DEFAULT_LLM_BASE_URL,
        model: str = DEFAULT_LLM_MODEL,
    ) -> None:
        resolved_key = api_key or os.getenv("LLM_API_KEY")
        if not resolved_key:
            msg = "LLM_API_KEY is required for API generation"
            raise ValueError(msg)
        self.api_key = resolved_key
        self.base_url = base_url.rstrip("/")
        self.model = model

    def generate(self, prompt: str) -> str:
        """Call an OpenAI-compatible chat completions endpoint."""

        payload = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            }
        ).encode()
        request = Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"]


class RAGPipeline:
    """Retrieve context, build a grounded prompt, and generate an answer."""

    def __init__(
        self,
        embedding_client: EmbeddingClient,
        vector_store: VectorStore,
        llm_client: LLMClient,
        top_k: int = 3,
        min_similarity: float = 0.1,
    ) -> None:
        if top_k <= 0:
            msg = "top_k must be greater than zero"
            raise ValueError(msg)
        if min_similarity < -1.0 or min_similarity > 1.0:
            msg = "min_similarity must be between -1 and 1"
            raise ValueError(msg)
        self.embedding_client = embedding_client
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.top_k = top_k
        self.min_similarity = min_similarity

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
    ) -> list[SearchResult]:
        """Embed a query and return sufficiently similar chunks."""

        if not query.strip():
            return []
        resolved_top_k = self.top_k if top_k is None else top_k
        if resolved_top_k <= 0:
            msg = "top_k must be greater than zero"
            raise ValueError(msg)
        query_embedding = self.embedding_client.embed([query])
        if query_embedding.ndim != 2 or query_embedding.shape[0] != 1:
            msg = "embedding client must return one vector for one query"
            raise ValueError(msg)
        matches = self.vector_store.search(query_embedding[0], resolved_top_k)
        return [
            match for match in matches if match.score >= self.min_similarity
        ]

    def build_prompt(
        self,
        query: str,
        retrieved: list[SearchResult],
    ) -> str:
        """Build a prompt containing only retrieved context."""

        if not retrieved:
            msg = "cannot build a prompt without retrieved context"
            raise ValueError(msg)
        context = "\n\n".join(
            f"[Source: {match.source}]\n{match.chunk_text}"
            for match in retrieved
        )
        return (
            "Answer the question using only the context below. "
            "Do not use outside knowledge. Cite every source filename used "
            "in your answer as [Source: filename]. If the context does not "
            "contain the answer, say so.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n"
            "Answer:"
        )

    def answer(self, query: str) -> RAGResponse:
        """Retrieve context and ask the LLM to answer from it."""

        retrieved = self.retrieve(query)
        if not retrieved:
            return RAGResponse(
                "The documents do not contain enough information to answer "
                "that; I don't have enough relevant context.",
                [],
            )
        prompt = self.build_prompt(query, retrieved)
        return RAGResponse(self.llm_client.generate(prompt), retrieved)

