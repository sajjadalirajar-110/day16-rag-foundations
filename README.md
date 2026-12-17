# RAG Foundations

A beginner-friendly, offline-testable introduction to retrieval-augmented
generation (RAG). The project demonstrates:

1. **Chunking** - split documents into overlapping word chunks.
2. **Embedding** - turn text into deterministic hashed vectors.
3. **Retrieve** - rank chunks using cosine similarity.
4. **Ground** - build a prompt containing only retrieved context.
5. **Answer** - call an LLM interface; the demo uses a fake offline LLM.

The offline embedder uses `sklearn.feature_extraction.text.HashingVectorizer`.
It is deterministic and needs no API key, but it is a lightweight hash-based
bag-of-words model rather than a semantic transformer.

## Project layout

- `src/config.py` - constants and environment-backed settings.
- `src/documents.py` - three embedded sample policy/FAQ documents.
- `src/chunking.py` - deterministic overlapping chunker.
- `src/embeddings.py` - embedding interface, offline embedder, and optional
  OpenAI-compatible implementation.
- `src/vector_store.py` - in-memory cosine-similarity search.
- `src/rag.py` - retrieval, grounded prompt construction, fake/API LLM clients.
- `main.py` - offline CLI demo.
- `tests/test_rag.py` - focused offline tests.

## Setup and offline verification

From the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m ruff check .
python -m pytest -v
python main.py
```

The test suite and demo do not require API keys or network access.

## Configuration

Environment variables are optional:

- `CHUNK_SIZE` - words per chunk (default `12`).
- `CHUNK_OVERLAP` - overlapping words (default `3`).
- `TOP_K` - maximum chunks returned (default `3`).
- `EMBEDDING_API_KEY` - only for the optional API embedding client.
- `LLM_API_KEY` - only for the optional API LLM client.

The optional API clients are not used by tests or `main.py`.

## Why retrieval quality depends on chunking and embeddings

Chunking controls how much information is in each searchable unit. Chunks that
are too large can mix unrelated ideas; chunks that are too small may omit the
context needed for an answer. Overlap helps preserve information at boundaries.

Embeddings determine which chunks are considered similar to a query. A strong
semantic embedding model can match paraphrases, while the offline hash embedder
mostly matches shared words. The demo therefore performs well on text with
overlapping vocabulary and is intentionally not a production retrieval system.

## Limitations

- The vector store is in-memory and is rebuilt each run.
- The offline embedder is deterministic but not semantically rich.
- The fake LLM echoes grounded context rather than generating a real answer.
- No reranking, metadata filtering, persistence, or evaluation suite is
  included.
