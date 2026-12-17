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

## Architecture flow

Document ingestion -> chunking -> embeddings -> vector store -> retrieval ->
grounded RAG answer -> tool calling -> workflow approval.

The local document loader creates chunk metadata, the offline embedder
produces deterministic vectors, and the vector store performs cosine retrieval.
The RAG pipeline builds a grounded prompt from retrieved chunks. The agent can
call explicit registered tools, while the workflow layer pauses before
approval-gated actions and persists state for later resume.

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

## Tool Calling & Agent Loop

Run the deterministic, offline tool-calling agent with:

```powershell
python main.py agent "What is the attendance policy?"
```

The agent prints the tool calls made and a final cited answer. It uses
`src/tools.py` to register local tools and Pydantic argument schemas:

- `search_documents(query, top_k=3)` searches the existing RAG retriever.
- `get_document_summary(source)` returns chunk count and approximate length.
- `export_report(title, body)` is a dummy read-only report tool that requires
  explicit approval.

Arguments are validated against the registered Pydantic schema before any
tool executes. Unknown tool names, invalid arguments, approval denial, and
tool failures produce safe errors instead of crashing. The agent loop is
bounded to three tool iterations by default, preventing runaway tool calls.

The approval guard is explicit: pass `--approve` to the CLI only when an
approval-gated tool is intentionally requested. Tool arguments and results
are logged with secret-like fields redacted and values truncated. Tool names,
schemas, and handlers remain explicit in the registry; the agent never
executes arbitrary code or shell commands. Tool output is treated as
untrusted context, and the fake LLM only uses retrieved chunks to construct
its final cited answer.

## Workflow State & Human Approval

The workflow layer adds a resumable, local state machine around the RAG tools:

```powershell
python main.py workflow start "What is the attendance policy?"
python main.py workflow pending
python main.py workflow approve <workflow-id>
python main.py workflow resume <workflow-id>
```

`workflow start` plans `search_documents`, an optional approval-gated
`export_report`, and `summarize`. A default workflow pauses in
`pending_approval`; `--no-export` skips the consequential step and starts in
`approved`. Explicitly approving changes the state to `approved`, while
`workflow reject <workflow-id>` changes it to `failed`. A resumed approved
workflow executes each planned step, saves progress after every step, and
changes to `completed` only when all steps succeed.

The approval guard prevents any consequential tool call before a human
explicitly approves. Safe-to-retry tool failures are attempted twice before
the workflow becomes terminal `failed` with a clear error and no fabricated
final answer. Rejected workflows also fail safely without executing tools.
State is saved to `data/workflows/<workflow-id>.json`, which is gitignored,
and `workflow resume` reloads that file so execution can continue after a
process restart. Workflow audit logs record lifecycle transitions without
query text, tool results, or secrets.

Use `workflow pending` to list workflows waiting for approval. Use
`workflow resume` to execute an approved saved workflow or inspect a persisted
failed/pending state; the command reports its status and error.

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

## Exact command reference

Run the test suite and lint checks:

```powershell
python -m ruff check .
python -m pytest -v
```

Run retrieval evaluation:

```powershell
python -m src.retrieval_eval
```

Run the CLI demos:

```powershell
python main.py ask "How many unexcused absences trigger a parent meeting?"
python main.py agent "What is the attendance policy?"
python main.py workflow start "What is the attendance policy?"
python main.py workflow pending
python main.py workflow approve <workflow-id>
python main.py workflow resume <workflow-id>
```

Replace `<workflow-id>` with the ID printed by `workflow start`.

## Configuration

Environment variables:

- `CHUNK_SIZE` - words per chunk (default `12`)
- `CHUNK_OVERLAP` - overlapping words (default `3`)
- `TOP_K` - maximum retrieved chunks (default `3`)
- `MIN_SIMILARITY` - cosine threshold (default `0.1`)
- `DOCUMENTS_DIR` - document folder (default `documents`)
- `INDEX_PATH` - persisted index file (default `data/index.json`)
- `WORKFLOW_DIR` - workflow state directory (default `data/workflows`)

The optional `EMBEDDING_API_KEY` and `LLM_API_KEY` are only for future API
client use.

## Project layout

- `src/documents.py` - deterministic `.txt`/`.md` loader
- `src/chunking.py` - chunking and source/chunk-index metadata
- `src/embeddings.py` - deterministic offline hash embedder
- `src/vector_store.py` - cosine retrieval and JSON persistence
- `src/indexing.py` - document-to-index build flow
- `src/rag.py` - retrieval, grounded prompt, fallback, and fake LLM
- `src/tools.py` - Pydantic schemas, explicit tool registry, validation, and
  approval policies
- `src/agent.py` - bounded deterministic agent loop and sanitized logging
- `src/workflow.py` - persistable workflow state, approval, retry, and resume
- `src/retrieval_eval.py` - offline hit-rate evaluation
- `main.py` - RAG, agent, evaluation, and workflow subcommands
- `tests/test_rag.py` - fast deterministic offline RAG tests
- `tests/test_agent.py` - deterministic tool and agent-loop tests
- `tests/test_workflow.py` - workflow persistence, approval, failure, and resume tests

## Limitations & Next Steps

- The offline embedder is a deterministic hash bag-of-words model, not a
  semantic transformer. It performs well for shared vocabulary but may miss
  paraphrases.
- Tests use a mocked/fake LLM, so they verify deterministic application behavior
  but do not assess live model quality or provider variability.
- Retrieval is exact cosine search over a local in-memory store after loading
  the JSON index; there is no reranking, metadata filtering, or managed vector
  database.
- The current evaluation dataset is intentionally small. Before production,
  add larger and more diverse evaluation datasets, quality thresholds, and
  regression checks across realistic queries and document sets.
- PDF support is deferred to a future extension.
