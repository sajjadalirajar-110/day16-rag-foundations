"""Offline CLI demo for the RAG foundations project."""

from __future__ import annotations

import logging
import sys

from src.chunking import chunk_text
from src.config import Settings
from src.documents import load_documents
from src.embeddings import OfflineEmbeddingClient
from src.rag import FakeLLMClient, RAGPipeline
from src.vector_store import VectorStore

LOGGER = logging.getLogger(__name__)


def run() -> int:
    """Build an offline index and answer one sample query."""

    settings = Settings.from_env()
    embedder = OfflineEmbeddingClient()
    store = VectorStore()

    for document in load_documents():
        chunks = chunk_text(
            document.text,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        embeddings = embedder.embed(chunks)
        store.add_many(chunks, document.source, embeddings)

    rag = RAGPipeline(
        embedding_client=embedder,
        vector_store=store,
        llm_client=FakeLLMClient(),
        top_k=settings.top_k,
    )
    query = "How long do I have to request a refund?"
    response = rag.answer(query)

    print(f"Query: {query}")
    print("\nRetrieved chunks:")
    for match in response.retrieved:
        print(f"- {match.source} (score={match.score:.3f})")
        print(f"  {match.chunk_text}")

    print("\nGrounded answer:")
    print(response.answer)
    LOGGER.info("RAG demo completed with %d retrieved chunks", len(response.retrieved))
    return 0


def main() -> int:
    """Configure logging and handle top-level failures."""

    logging.basicConfig(
        filename="app.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        return run()
    except Exception as exc:
        LOGGER.exception("RAG demo failed")
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

