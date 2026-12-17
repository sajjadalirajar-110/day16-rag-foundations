# Offline Document Q&A (RAG Foundations)

A practical, offline-testable RAG application that ingests local policy
documents, builds a persistent vector index, retrieves relevant chunks, and
answers questions with source citations.

## Setup

Use Python 3.11 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The application uses only local files and a deterministic offline hash
embedder. No API key or network request is required.

## Document ingestion

Place UTF-8 `.txt` and `.md` files in `documents/`. Files are loaded in
deterministic filename order. The included sample set contains four realistic
school and company policy documents:

- `school_attendance.md`
- `school_academic_integrity.txt`
- `company_remote_work.md`
- `company_data_security.txt`

PDF ingestion is intentionally not enabled because a reliable PDF parser would
add dependencies and complexity. PDF support is a future extension; `.txt` and
`.md` remain fully supported with minimal dependencies.

## Chunking and metadata

`src/chunking.py` uses a deterministic word-based chunker with configurable
chunk size and overlap. Every chunk carries:

- `source`: the source filename
- `chunk_index`: its stable position within that source document

The defaults are 12 words per chunk with 3 words of overlap. These values can
be changed with `CHUNK_SIZE` and `CHUNK_OVERLAP`.

## Index persistence

Build or rebuild the local index with:

```powershell
python main.py build-index
```

This loads `documents/`, embeds every chunk, and writes
`data/index.json`. The file contains embedded vectors plus source filename and
chunk index metadata. `data/index.json` is gitignored so generated index data
does not enter source control.

The default index path is `data/index.json`. It can be changed with
`INDEX_PATH`. `DOCUMENTS_DIR` changes the source directory.

## Ask a question

```powershell
python main.py ask "How many unexcused absences trigger a parent meeting?"
python main.py ask "How many days can employees work remotely?" --top-k 3
python main.py ask "What is the remote work policy?" --threshold 0.15
```

The CLI prints retrieved source filenames, chunk indexes, and cosine similarity
scores, followed by the grounded answer. If the index is missing, `ask`
automatically builds it.

The minimum similarity threshold is configurable through `MIN_SIMILARITY`
(default `0.1`) or `--threshold`. When no retrieved chunk meets the threshold,
the app safely says that the documents do not contain enough information
instead of guessing.

## Grounding and citations

The grounded prompt includes only retrieved chunks. It instructs the model to:

- use only those chunks,
- avoid outside knowledge,
- cite source filenames as `[Source: filename]`,
- say when the context is insufficient.

The demo uses `FakeLLMClient`, an offline mock that returns the supplied
context and filename citations. It does not require an API key. The optional
API embedding and LLM clients remain available for future real-provider
integration but are not used by the CLI or tests.

## Offline retrieval evaluation

Run the evaluation module:

```powershell
python -m src.retrieval_eval
```

It evaluates a small set of `(query, expected_source_file)` pairs and reports
retrieval hit rate@k. The default `TOP_K` is 3. If the index is missing, the
evaluator builds it automatically. The same evaluation is available through:

```powershell
python main.py evaluate
```

## Verification

Run the deterministic offline checks:

```powershell
python -m ruff check .
python -m pytest -v
python main.py build-index
python -m src.retrieval_eval
```

The test suite covers document loading, source/chunk metadata, index
save/load roundtrips, known-query retrieval, threshold fallback, and filename
citations from the fake LLM.

## Configuration

Environment variables:

- `CHUNK_SIZE` - words per chunk (default `12`)
- `CHUNK_OVERLAP` - overlapping words (default `3`)
- `TOP_K` - maximum retrieved chunks (default `3`)
- `MIN_SIMILARITY` - cosine threshold (default `0.1`)
- `DOCUMENTS_DIR` - document folder (default `documents`)
- `INDEX_PATH` - persisted index file (default `data/index.json`)

The optional `EMBEDDING_API_KEY` and `LLM_API_KEY` are only for future API
client use.

## Project layout

- `src/documents.py` - deterministic `.txt`/`.md` loader
- `src/chunking.py` - chunking and source/chunk-index metadata
- `src/embeddings.py` - deterministic offline hash embedder
- `src/vector_store.py` - cosine retrieval and JSON persistence
- `src/indexing.py` - document-to-index build flow
- `src/rag.py` - retrieval, grounded prompt, fallback, and fake LLM
- `src/retrieval_eval.py` - offline hit-rate evaluation
- `main.py` - `build-index`, `ask`, and `evaluate` subcommands
- `tests/test_rag.py` - fast deterministic offline tests

## Limitations

- The offline embedder is a deterministic hash bag-of-words model, not a
  semantic transformer. It performs well for shared vocabulary but may miss
  paraphrases.
- The fake LLM echoes grounded context and does not generate novel prose.
- Retrieval is exact cosine search over a local in-memory store after loading
  the JSON index; there is no reranking or metadata filtering.
- PDF support is deferred to a future extension.
