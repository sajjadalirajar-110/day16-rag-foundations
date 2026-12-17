"""A minimal deterministic tool-calling agent loop."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from src.tools import ToolError, ToolRegistry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentDecision:
    """One deterministic decision made by the mock LLM."""

    kind: Literal["tool", "finish", "answer"]
    tool_name: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    answer: str | None = None


@dataclass(frozen=True)
class ToolCall:
    """A tool call and its result or safe error."""

    name: str
    arguments: dict[str, Any]
    result: dict[str, Any] | None = None
    error: str | None = None


@dataclass(frozen=True)
class AgentResponse:
    """The final answer and the tool calls made."""

    answer: str
    tool_calls: list[ToolCall]
    iterations: int


class AgentLLM(Protocol):
    """Minimal mock interface for tool selection and finalization."""

    def decide(
        self,
        query: str,
        observations: list[ToolCall],
    ) -> AgentDecision: ...

    def finalize(
        self,
        query: str,
        observations: list[ToolCall],
    ) -> str: ...


class FakeAgentLLM:
    """Offline deterministic mock that searches once then cites results."""

    def decide(
        self,
        query: str,
        observations: list[ToolCall],
    ) -> AgentDecision:
        if observations:
            return AgentDecision(kind="finish")
        return AgentDecision(
            kind="tool",
            tool_name="search_documents",
            arguments={"query": query, "top_k": 3},
        )

    def finalize(
        self,
        query: str,
        observations: list[ToolCall],
    ) -> str:
        del query
        matches: list[dict[str, Any]] = []
        for observation in observations:
            if observation.name != "search_documents" or observation.result is None:
                continue
            result_matches = observation.result.get("matches")
            if isinstance(result_matches, list):
                matches.extend(
                    match
                    for match in result_matches
                    if isinstance(match, dict)
                )

        if not matches:
            return (
                "The documents do not contain enough information to answer "
                "that safely."
            )

        top_source = matches[0].get("source")
        if top_source:
            matches = [
                match
                for match in matches
                if match.get("source") == top_source
            ]
        context = "\n".join(
            str(match.get("chunk_text", "")) for match in matches
        )
        sources = list(
            dict.fromkeys(
                str(match.get("source", ""))
                for match in matches
                if match.get("source")
            )
        )
        citations = ", ".join(f"[Source: {source}]" for source in sources)
        return (
            "Grounded answer based on retrieved context:\n"
            f"{context}\n"
            f"Citations: {citations}"
        )


class Agent:
    """Run a bounded deterministic tool-calling loop."""

    def __init__(
        self,
        tool_registry: ToolRegistry,
        llm: AgentLLM | None = None,
        max_iterations: int = 3,
    ) -> None:
        if max_iterations <= 0:
            raise ValueError("max_iterations must be greater than zero")
        self.tool_registry = tool_registry
        self.llm = llm or FakeAgentLLM()
        self.max_iterations = max_iterations

    def run(
        self,
        query: str,
        *,
        approval_granted: bool = False,
    ) -> AgentResponse:
        """Run at most max_iterations tool decisions."""

        observations: list[ToolCall] = []
        for iteration in range(1, self.max_iterations + 1):
            decision = self.llm.decide(query, observations)
            if decision.kind == "answer":
                return AgentResponse(
                    decision.answer or "No direct answer was provided.",
                    observations,
                    iteration,
                )
            if decision.kind == "finish":
                return AgentResponse(
                    self.llm.finalize(query, observations),
                    observations,
                    iteration,
                )

            arguments = dict(decision.arguments)
            tool_call = ToolCall(
                name=decision.tool_name or "",
                arguments=arguments,
            )
            logger.info(
                "Agent tool call: name=%s arguments=%s",
                tool_call.name,
                _sanitize_for_log(arguments),
            )
            try:
                result = self.tool_registry.execute(
                    tool_call.name,
                    arguments,
                    approval_granted=approval_granted,
                )
            except ToolError as exc:
                error = str(exc)
                logger.error(
                    "Agent tool failed: name=%s error=%s",
                    tool_call.name,
                    error,
                )
                observations.append(
                    ToolCall(
                        name=tool_call.name,
                        arguments=arguments,
                        error=error,
                    )
                )
                return AgentResponse(
                    "The requested tool could not be executed safely.",
                    observations,
                    iteration,
                )

            logger.info(
                "Agent tool result: name=%s result=%s",
                tool_call.name,
                _sanitize_for_log(result),
            )
            observations.append(
                ToolCall(
                    name=tool_call.name,
                    arguments=arguments,
                    result=result,
                )
            )

        return AgentResponse(
            "The agent stopped because its maximum tool iteration cap was "
            "reached.",
            observations,
            self.max_iterations,
        )


def _sanitize_for_log(value: Any, depth: int = 0) -> Any:
    """Redact common secret fields and truncate logged values."""

    if depth > 4:
        return "<truncated>"
    if isinstance(value, dict):
        return {
            key: (
                "<redacted>"
                if _is_secret_key(str(key))
                else _sanitize_for_log(item, depth + 1)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_for_log(item, depth + 1) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_for_log(item, depth + 1) for item in value)
    if isinstance(value, str):
        sanitized = re.sub(
            r"(?i)(bearer\s+)[A-Za-z0-9._~-]+",
            r"\1<redacted>",
            value,
        )
        sanitized = re.sub(
            r"(?i)(api[_-]?key|token|password|secret)(\s*[=:]\s*)"
            r"[^\s,;]+",
            r"\1\2<redacted>",
            sanitized,
        )
        return sanitized[:500]
    return value


def _is_secret_key(key: str) -> bool:
    normalized = key.lower().replace("-", "_")
    return any(
        marker in normalized
        for marker in {
            "api_key",
            "authorization",
            "credential",
            "password",
            "secret",
            "token",
        }
    )
