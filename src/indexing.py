"""Build and persist a metadata-aware vector index."""

from __future__ import annotations

from pathlib import Path

from src.chunking import chunk_document
from src.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DOCUMENTS_DIR,
    DEFAULT_INDEX_PATH,
)
from src.documents import load_documents
from src.embeddings import EmbeddingClient, OfflineEmbeddingClient
from src.vector_store import VectorStore


def build_index(
    documents_dir: str | Path = DEFAULT_DOCUMENTS_DIR,
    index_path: str | Path = DEFAULT_INDEX_PATH,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedding_client: EmbeddingClient | None = None,
) -> VectorStore:
    """Load documents, chunk them, embed them, and save a JSON index."""

    embedder = embedding_client or OfflineEmbeddingClient()
    store = VectorStore()
    for document in load_documents(documents_dir):
        chunks = chunk_document(
            document,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        embeddings = embedder.embed([chunk.text for chunk in chunks])
        store.add_many(
            [chunk.text for chunk in chunks],
            document.source,
            embeddings,
            [chunk.chunk_index for chunk in chunks],
        )
    store.save(index_path)
    return store
