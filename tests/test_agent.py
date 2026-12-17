from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel

from src.agent import Agent, AgentDecision, FakeAgentLLM, ToolCall
from src.embeddings import OfflineEmbeddingClient
from src.rag import FakeLLMClient, RAGPipeline
from src.tools import (
    ApprovalRequiredError,
    SearchDocumentsArgs,
    ToolDefinition,
    ToolRegistry,
    ToolValidationError,
    UnknownToolError,
)
from src.vector_store import VectorStore


def _make_registry() -> ToolRegistry:
    embedder = OfflineEmbeddingClient()
    store = VectorStore()
    chunks = [
        "Five unexcused absences trigger a parent meeting.",
        "Ten unexcused absences may lead to an attendance review.",
    ]
    store.add_many(
        chunks,
        "school_attendance.md",
        embedder.embed(chunks),
    )
    retriever = RAGPipeline(
        embedding_client=embedder,
        vector_store=store,
        llm_client=FakeLLMClient(),
        top_k=3,
        min_similarity=0.0,
    )
    return ToolRegistry(retriever)


def test_tool_validation_rejects_unknown_and_invalid_arguments() -> None:
    registry = _make_registry()

    with pytest.raises(UnknownToolError, match="Unknown tool"):
        registry.execute("unknown_tool", {})
    with pytest.raises(ToolValidationError, match="Invalid arguments"):
        registry.execute(
            "search_documents",
            {"query": "attendance", "top_k": 0},
        )


def test_agent_executes_tool_feeds_result_and_returns_citations() -> None:
    registry = _make_registry()

    class RecordingLLM(FakeAgentLLM):
        finalized_observations: list[ToolCall] | None = None

        def finalize(
            self,
            query: str,
            observations: list[ToolCall],
        ) -> str:
            self.finalized_observations = observations
            return super().finalize(query, observations)

    llm = RecordingLLM()
    response = Agent(registry, llm=llm).run("attendance policy")

    assert response.tool_calls[0].name == "search_documents"
    assert response.tool_calls[0].result is not None
    assert llm.finalized_observations is response.tool_calls
    assert "[Source: school_attendance.md]" in response.answer


def test_max_iteration_guard_stops_runaway_loop() -> None:
    registry = _make_registry()

    class RunawayLLM:
        def decide(
            self,
            query: str,
            observations: list[ToolCall],
        ) -> AgentDecision:
            del observations
            return AgentDecision(
                kind="tool",
                tool_name="search_documents",
                arguments={"query": query, "top_k": 1},
            )

        def finalize(
            self,
            query: str,
            observations: list[ToolCall],
        ) -> str:
            raise AssertionError("finalize should not run after the iteration cap")

    response = Agent(registry, llm=RunawayLLM(), max_iterations=2).run(
        "attendance"
    )

    assert len(response.tool_calls) == 2
    assert response.iterations == 2
    assert "maximum tool iteration" in response.answer


def test_approval_required_tool_needs_explicit_approval() -> None:
    registry = _make_registry()

    class ApprovalLLM:
        def decide(
            self,
            query: str,
            observations: list[ToolCall],
        ) -> AgentDecision:
            del query
            if observations:
                return AgentDecision(kind="finish")
            return AgentDecision(
                kind="tool",
                tool_name="export_report",
                arguments={"title": "Attendance", "body": "Policy summary"},
            )

        def finalize(
            self,
            query: str,
            observations: list[ToolCall],
        ) -> str:
            del query, observations
            return "Report ready."

    denied = Agent(registry, llm=ApprovalLLM()).run("export report")
    approved = Agent(registry, llm=ApprovalLLM()).run(
        "export report",
        approval_granted=True,
    )

    assert denied.tool_calls[0].result is None
    assert denied.tool_calls[0].error is not None
    assert "approval" in denied.tool_calls[0].error
    assert approved.tool_calls[0].result is not None
    assert approved.answer == "Report ready."


def test_tool_failure_is_handled_safely() -> None:
    registry = _make_registry()

    def failing_handler(
        retriever: RAGPipeline,
        arguments: BaseModel,
    ) -> dict[str, Any]:
        del retriever, arguments
        raise RuntimeError("sensitive internal failure")

    failing_registry = ToolRegistry(
        registry.retriever,
        definitions={
            "fail": ToolDefinition(
                description="A test tool that fails.",
                schema=SearchDocumentsArgs,
                handler=failing_handler,
            )
        },
    )

    class FailingLLM:
        def decide(
            self,
            query: str,
            observations: list[ToolCall],
        ) -> AgentDecision:
            del observations
            return AgentDecision(
                kind="tool",
                tool_name="fail",
                arguments={"query": query},
            )

        def finalize(
            self,
            query: str,
            observations: list[ToolCall],
        ) -> str:
            raise AssertionError("finalize should not run after a tool failure")

    response = Agent(failing_registry, llm=FailingLLM()).run("attendance")

    assert "could not be executed safely" in response.answer
    assert response.tool_calls[0].error is not None
    assert "sensitive internal failure" not in response.tool_calls[0].error


def test_document_summary_returns_indexed_source_stats() -> None:
    registry = _make_registry()

    result = registry.execute(
        "get_document_summary",
        {"source": "school_attendance.md"},
    )

    assert result["source"] == "school_attendance.md"
    assert result["chunk_count"] == 2
    assert result["approximate_length_words"] > 0


def test_approval_error_is_available_for_direct_registry_calls() -> None:
    registry = _make_registry()

    with pytest.raises(ApprovalRequiredError, match="approval"):
        registry.execute(
            "export_report",
            {"title": "Attendance", "body": "Policy summary"},
        )
