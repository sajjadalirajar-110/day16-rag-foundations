"""Offline retrieval evaluation for the sample document set."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.config import Settings
from src.embeddings import OfflineEmbeddingClient
from src.indexing import build_index
from src.vector_store import VectorStore

EVAL_CASES = (
    (
        "How many unexcused absences trigger a parent meeting?",
        "school_attendance.md",
    ),
    (
        "What is the late work deadline for a major project?",
        "school_academic_integrity.txt",
    ),
    ("How many days can employees work remotely?", "company_remote_work.md"),
    (
        "How quickly must a suspected data breach be reported?",
        "company_data_security.txt",
    ),
)


@dataclass(frozen=True)
class EvaluationResult:
    """Hit-rate metrics for one retrieval evaluation run."""

    hits: int
    total: int
    hit_rate_at_k: float


def evaluate(
    store: VectorStore,
    embedder: OfflineEmbeddingClient,
    cases: tuple[tuple[str, str], ...] = EVAL_CASES,
    top_k: int = 3,
) -> EvaluationResult:
    """Compute retrieval hit rate@k for expected source files."""

    hits = 0
    for query, expected_source in cases:
        query_embedding = embedder.embed([query])[0]
        results = store.search(query_embedding, top_k)
        if any(result.source == expected_source for result in results):
            hits += 1
    total = len(cases)
    hit_rate = hits / total if total else 0.0
    return EvaluationResult(hits, total, hit_rate)


def run_evaluation(settings: Settings | None = None) -> EvaluationResult:
    """Load or build the local index and evaluate retrieval."""

    resolved = settings or Settings.from_env()
    index_path = Path(resolved.index_path)
    if not index_path.exists():
        build_index(
            documents_dir=resolved.documents_dir,
            index_path=index_path,
            chunk_size=resolved.chunk_size,
            chunk_overlap=resolved.chunk_overlap,
        )
    store = VectorStore.load(index_path)
    return evaluate(
        store,
        OfflineEmbeddingClient(),
        top_k=resolved.top_k,
    )


def print_evaluation(result: EvaluationResult) -> None:
    """Print a concise offline evaluation report."""

    print(
        f"Retrieval hit rate@k: {result.hit_rate_at_k:.1%} "
        f"({result.hits}/{result.total})"
    )


def main() -> int:
    """Run the offline retrieval evaluation."""

    print_evaluation(run_evaluation())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
