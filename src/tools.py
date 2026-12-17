"""Validated local tools for the offline RAG agent."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.rag import RAGPipeline

logger = logging.getLogger(__name__)


class SearchDocumentsArgs(BaseModel):
    """Arguments for searching indexed document chunks."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=3, gt=0, le=10)


class GetDocumentSummaryArgs(BaseModel):
    """Arguments for summarizing one indexed source document."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1, max_length=255)


class ExportReportArgs(BaseModel):
    """Arguments for the approval-gated dummy report export."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=5000)


class ToolError(Exception):
    """Base class for safe tool errors."""


class UnknownToolError(ToolError):
    """Raised when a requested tool is not registered."""


class ToolValidationError(ToolError):
    """Raised when tool arguments fail Pydantic validation."""


class ApprovalRequiredError(ToolError):
    """Raised when an approval-gated tool lacks explicit approval."""


class ToolExecutionError(ToolError):
    """Raised when a registered tool fails during execution."""


ToolHandler = Callable[[RAGPipeline, BaseModel], dict[str, Any]]


@dataclass(frozen=True)
class ToolDefinition:
    """A registered tool, its schema, and its approval policy."""

    description: str
    schema: type[BaseModel]
    handler: ToolHandler
    requires_approval: bool = False


def _search_documents(
    retriever: RAGPipeline,
    arguments: BaseModel,
) -> dict[str, Any]:
    args = arguments.model_dump()
    matches = retriever.retrieve(args["query"], top_k=args["top_k"])
    return {
        "matches": [
            {
                "source": match.source,
                "chunk_index": match.chunk_index,
                "score": match.score,
                "chunk_text": match.chunk_text,
            }
            for match in matches
        ]
    }


def _get_document_summary(
    retriever: RAGPipeline,
    arguments: BaseModel,
) -> dict[str, Any]:
    args = arguments.model_dump()
    return retriever.vector_store.source_stats(args["source"])


def _export_report(
    retriever: RAGPipeline,
    arguments: BaseModel,
) -> dict[str, Any]:
    del retriever
    args = arguments.model_dump()
    return {
        "title": args["title"],
        "report": f"{args['title']}\n\n{args['body']}",
    }


TOOL_REGISTRY: dict[str, ToolDefinition] = {
    "search_documents": ToolDefinition(
        description=(
            "Search indexed document chunks by query and return the top "
            "matching sources, scores, and chunk text."
        ),
        schema=SearchDocumentsArgs,
        handler=_search_documents,
    ),
    "get_document_summary": ToolDefinition(
        description=(
            "Return chunk count and approximate length for one indexed "
            "source document."
        ),
        schema=GetDocumentSummaryArgs,
        handler=_get_document_summary,
    ),
    "export_report": ToolDefinition(
        description=(
            "Create a dummy read-only report payload. Requires explicit "
            "human approval."
        ),
        schema=ExportReportArgs,
        handler=_export_report,
        requires_approval=True,
    ),
}


class ToolRegistry:
    """Validate and execute tools from the explicit registry."""

    def __init__(
        self,
        retriever: RAGPipeline,
        definitions: Mapping[str, ToolDefinition] | None = None,
    ) -> None:
        self.retriever = retriever
        self.definitions = dict(definitions or TOOL_REGISTRY)

    def list_tools(self) -> str:
        """Return tool names and descriptions for an LLM prompt."""

        return "\n".join(
            f"- {name}: {definition.description}"
            for name, definition in self.definitions.items()
        )

    def execute(
        self,
        name: str,
        arguments: Mapping[str, Any] | BaseModel,
        *,
        approval_granted: bool = False,
    ) -> dict[str, Any]:
        """Validate arguments, enforce approval, and execute one tool."""

        definition = self.definitions.get(name)
        if definition is None:
            raise UnknownToolError(f"Unknown tool: {name}")

        try:
            validated = definition.schema.model_validate(arguments)
        except (ValidationError, TypeError, ValueError) as exc:
            raise ToolValidationError(
                f"Invalid arguments for tool '{name}'."
            ) from exc

        if definition.requires_approval and not approval_granted:
            raise ApprovalRequiredError(
                f"Tool '{name}' requires explicit approval."
            )

        try:
            result = definition.handler(self.retriever, validated)
        except Exception as exc:
            logger.error("Tool execution failed: name=%s", name)
            raise ToolExecutionError(
                f"Tool '{name}' failed during execution."
            ) from exc

        if not isinstance(result, dict):
            logger.error("Tool returned invalid output: name=%s", name)
            raise ToolExecutionError(
                f"Tool '{name}' returned invalid output."
            )
        return result
