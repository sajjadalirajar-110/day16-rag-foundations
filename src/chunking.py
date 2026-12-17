"""Deterministic word-based text chunking."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from src.documents import Document


@dataclass(frozen=True)
class Chunk:
    """A text chunk with stable source metadata."""

    text: str
    source: str
    chunk_index: int


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks without empty chunks."""

    if chunk_size <= 0:
        msg = "chunk_size must be greater than zero"
        raise ValueError(msg)
    if chunk_overlap < 0:
        msg = "chunk_overlap cannot be negative"
        raise ValueError(msg)
    if chunk_overlap >= chunk_size:
        msg = "chunk_overlap must be smaller than chunk_size"
        raise ValueError(msg)

    words = text.split()
    if not words:
        return []

    step = chunk_size - chunk_overlap
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        if start > 0 and end - start <= chunk_overlap:
            break
        chunk = " ".join(words[start:end])
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        start += step
    return chunks


def chunk_document(
    document: Document,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Chunk one document and attach source and chunk-index metadata."""

    return [
        Chunk(text=text, source=document.source, chunk_index=index)
        for index, text in enumerate(
            chunk_text(
                document.text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    ]

