"""Offline document Q&A CLI."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from src.agent import Agent
from src.config import Settings
from src.embeddings import OfflineEmbeddingClient
from src.indexing import build_index
from src.rag import FakeLLMClient, RAGPipeline
from src.retrieval_eval import print_evaluation, run_evaluation
from src.tools import ToolRegistry
from src.vector_store import VectorStore

LOGGER = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline document Q&A with deterministic retrieval."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("build-index", help="Build/rebuild the local index.")

    ask_parser = subparsers.add_parser("ask", help="Ask a question.")
    ask_parser.add_argument("question", nargs="+", help="Question text.")
    ask_parser.add_argument("--top-k", type=int, help="Maximum chunks.")
    ask_parser.add_argument(
        "--threshold",
        type=float,
        help="Minimum cosine similarity.",
    )

    agent_parser = subparsers.add_parser(
        "agent",
        help="Run the offline tool-calling agent.",
    )
    agent_parser.add_argument("question", nargs="+", help="Question text.")
    agent_parser.add_argument(
        "--approve",
        action="store_true",
        help="Explicitly approve approval-gated tools.",
    )

    subparsers.add_parser(
        "evaluate",
        help="Run offline retrieval hit-rate evaluation.",
    )
    return parser


def _load_or_build_index(settings: Settings) -> VectorStore:
    index_path = Path(settings.index_path)
    if index_path.exists():
        return VectorStore.load(index_path)
    build_index(
        documents_dir=settings.documents_dir,
        index_path=index_path,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    return VectorStore.load(index_path)


def _run_build(settings: Settings) -> int:
    store = build_index(
        documents_dir=settings.documents_dir,
        index_path=settings.index_path,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    print(f"Built index with {store.count} chunks: {settings.index_path}")
    return 0


def _run_ask(settings: Settings, args: argparse.Namespace) -> int:
    top_k = args.top_k if args.top_k is not None else settings.top_k
    threshold = (
        args.threshold
        if args.threshold is not None
        else settings.min_similarity
    )
    query = " ".join(args.question)
    embedder = OfflineEmbeddingClient()
    rag = RAGPipeline(
        embedding_client=embedder,
        vector_store=_load_or_build_index(settings),
        llm_client=FakeLLMClient(),
        top_k=top_k,
        min_similarity=threshold,
    )
    response = rag.answer(query)

    print(f"Query: {query}")
    print("\nRetrieved sources:")
    for match in response.retrieved:
        print(
            f"- {match.source} (chunk={match.chunk_index}, "
            f"score={match.score:.3f})"
        )
    print("\nGrounded answer:")
    print(response.answer)
    LOGGER.info(
        "RAG answer completed with %d retrieved chunks",
        len(response.retrieved),
    )
    return 0


def _run_agent(settings: Settings, args: argparse.Namespace) -> int:
    query = " ".join(args.question)
    embedder = OfflineEmbeddingClient()
    rag = RAGPipeline(
        embedding_client=embedder,
        vector_store=_load_or_build_index(settings),
        llm_client=FakeLLMClient(),
        top_k=settings.top_k,
        min_similarity=settings.min_similarity,
    )
    response = Agent(ToolRegistry(rag)).run(
        query,
        approval_granted=args.approve,
    )

    print(f"Query: {query}")
    print("\nTool calls made:")
    if not response.tool_calls:
        print("- None")
    for call in response.tool_calls:
        arguments = json.dumps(call.arguments, sort_keys=True)
        print(f"- {call.name}({arguments})")
        if call.error:
            print(f"  Error: {call.error}")
    print("\nFinal cited answer:")
    print(response.answer)
    LOGGER.info(
        "Agent answer completed with %d tool iterations",
        response.iterations,
    )
    return 0


def run(argv: Sequence[str] | None = None) -> int:
    """Parse commands and run the requested RAG action."""

    args = _parser().parse_args(argv)
    settings = Settings.from_env()
    if args.command == "build-index":
        return _run_build(settings)
    if args.command == "ask":
        return _run_ask(settings, args)
    if args.command == "agent":
        return _run_agent(settings, args)
    if args.command == "evaluate":
        print_evaluation(run_evaluation(settings))
        return 0
    raise ValueError(f"unsupported command: {args.command}")


def main(argv: Sequence[str] | None = None) -> int:
    """Configure logging and handle top-level failures."""

    logging.basicConfig(
        filename="app.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        return run(argv)
    except Exception as exc:
        LOGGER.exception("RAG demo failed")
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

