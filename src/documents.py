"""Sample documents and a small local document loader."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel


class Document(BaseModel):
    """A local text document with a source label."""

    source: str
    text: str


def load_documents(documents_dir: str | Path = "documents") -> list[Document]:
    """Load UTF-8 .txt and .md files in deterministic filename order."""

    directory = Path(documents_dir)
    if not directory.exists():
        msg = f"documents directory does not exist: {directory}"
        raise FileNotFoundError(msg)
    if not directory.is_dir():
        msg = f"documents path is not a directory: {directory}"
        raise NotADirectoryError(msg)

    paths = sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in {".txt", ".md"}
        ),
        key=lambda path: path.name.lower(),
    )
    if not paths:
        msg = f"no .txt or .md documents found in {directory}"
        raise ValueError(msg)

    documents: list[Document] = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        if text.strip():
            documents.append(Document(source=path.name, text=text))
    if not documents:
        msg = f"no non-empty .txt or .md documents found in {directory}"
        raise ValueError(msg)
    return documents

