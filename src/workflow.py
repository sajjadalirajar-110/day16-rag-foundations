"""Persistable human-approved workflow state and execution."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from src.tools import ToolError, ToolExecutionError

logger = logging.getLogger(__name__)
DEFAULT_WORKFLOW_DIR = Path("data/workflows")
WORKFLOW_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


class WorkflowStatus(StrEnum):
    """Allowed workflow lifecycle states."""

    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    COMPLETED = "completed"
    FAILED = "failed"


class WorkflowStep(BaseModel):
    """A planned workflow step."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100)
    arguments: dict[str, Any] = Field(default_factory=dict)
    requires_approval: bool = False


class WorkflowState(BaseModel):
    """Serializable workflow state stored on local disk."""

    model_config = ConfigDict(extra="forbid")

    workflow_id: str = Field(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    query: str = Field(min_length=1, max_length=2000)
    status: WorkflowStatus
    planned_steps: list[WorkflowStep] = Field(default_factory=list)
    executed_steps: list[str] = Field(default_factory=list)
    tool_results: dict[str, dict[str, Any]] = Field(default_factory=dict)
    final_answer: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible workflow data."""

        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> WorkflowState:
        """Validate workflow data from a dictionary."""

        return cls.model_validate(payload)

    def to_json(self) -> str:
        """Return indented JSON for this workflow."""

        return self.model_dump_json(indent=2)

    @classmethod
    def from_json(cls, payload: str) -> WorkflowState:
        """Validate workflow data from JSON text."""

        return cls.model_validate_json(payload)

    def save(self, storage_dir: str | Path = DEFAULT_WORKFLOW_DIR) -> Path:
        """Atomically save this workflow to a JSON file."""

        destination = workflow_path(self.workflow_id, storage_dir)
        temporary = destination.with_suffix(".tmp")
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(self.to_json() + "\n", encoding="utf-8")
            os.replace(temporary, destination)
        except OSError as exc:
            raise WorkflowStorageError(
                f"Workflow '{self.workflow_id}' could not be saved."
            ) from exc
        return destination

    @classmethod
    def load(
        cls,
        workflow_id: str,
        storage_dir: str | Path = DEFAULT_WORKFLOW_DIR,
    ) -> WorkflowState:
        """Load and validate one workflow state from disk."""

        source = workflow_path(workflow_id, storage_dir)
        try:
            return cls.from_json(source.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise WorkflowNotFoundError(
                f"Workflow '{workflow_id}' was not found."
            ) from exc
        except (OSError, ValueError) as exc:
            raise WorkflowStorageError(
                f"Workflow '{workflow_id}' could not be loaded."
            ) from exc


class WorkflowError(Exception):
    """Base class for workflow errors."""


class WorkflowNotFoundError(WorkflowError):
    """Raised when a workflow state file does not exist."""


class WorkflowStorageError(WorkflowError):
    """Raised when workflow state cannot be read or written."""


class WorkflowTransitionError(WorkflowError):
    """Raised when a lifecycle transition is not allowed."""


class TransientWorkflowToolError(ToolError):
    """A tool error that is safe to retry."""


class ToolExecutor(Protocol):
    """Minimal interface needed from a tool registry."""

    def execute(
        self,
        name: str,
        arguments: Mapping[str, Any],
        *,
        approval_granted: bool = False,
    ) -> dict[str, Any]: ...


Summarizer = Callable[
    [str, dict[str, dict[str, Any]]],
    str,
]


class WorkflowManager:
    """Plan, approve, execute, and persist a workflow."""

    def __init__(
        self,
        tool_registry: ToolExecutor | None = None,
        *,
        storage_dir: str | Path = DEFAULT_WORKFLOW_DIR,
        summarizer: Summarizer | None = None,
        max_attempts: int = 2,
    ) -> None:
        if max_attempts <= 0:
            raise ValueError("max_attempts must be greater than zero")
        self.tool_registry = tool_registry
        self.storage_dir = Path(storage_dir)
        self.summarizer = summarizer or _summarize_search_results
        self.max_attempts = max_attempts

    def start_workflow(
        self,
        query: str,
        *,
        workflow_id: str | None = None,
        include_export: bool = True,
    ) -> WorkflowState:
        """Plan a workflow and pause for approval when export is included."""

        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("query must not be empty")
        resolved_id = workflow_id or uuid4().hex
        planned_steps = [
            WorkflowStep(
                name="search_documents",
                arguments={"query": normalized_query, "top_k": 3},
            ),
        ]
        if include_export:
            planned_steps.append(
                WorkflowStep(
                    name="export_report",
                    arguments={
                        "title": "Workflow report",
                        "body": f"Report for query: {normalized_query}",
                    },
                    requires_approval=True,
                )
            )
        planned_steps.append(
            WorkflowStep(
                name="summarize",
                arguments={"query": normalized_query},
            )
        )

        status = (
            WorkflowStatus.PENDING_APPROVAL
            if include_export
            else WorkflowStatus.APPROVED
        )
        state = WorkflowState(
            workflow_id=resolved_id,
            query=normalized_query,
            status=status,
            planned_steps=planned_steps,
        )
        state.save(self.storage_dir)
        _audit(state.workflow_id, "planned")
        _audit(
            state.workflow_id,
            "pending_approval" if include_export else "approved",
        )
        return state

    def approve_workflow(
        self,
        workflow_id: str,
        approved: bool,
    ) -> WorkflowState:
        """Approve or reject a workflow waiting for human approval."""

        state = WorkflowState.load(workflow_id, self.storage_dir)
        if state.status != WorkflowStatus.PENDING_APPROVAL:
            raise WorkflowTransitionError(
                f"Workflow '{workflow_id}' is not waiting for approval."
            )

        if approved:
            state.status = WorkflowStatus.APPROVED
            state.error = None
            state.save(self.storage_dir)
            _audit(workflow_id, "approved")
            return state

        state.status = WorkflowStatus.FAILED
        state.error = "Workflow rejected by human approval."
        state.final_answer = None
        state.save(self.storage_dir)
        _audit(workflow_id, "failed")
        return state

    def resume_workflow(self, workflow_id: str) -> WorkflowState:
        """Resume an approved workflow from its saved state."""

        state = WorkflowState.load(workflow_id, self.storage_dir)
        if state.status == WorkflowStatus.PENDING_APPROVAL:
            return state
        if state.status in {
            WorkflowStatus.COMPLETED,
            WorkflowStatus.FAILED,
        }:
            return state
        if state.status != WorkflowStatus.APPROVED:
            raise WorkflowTransitionError(
                f"Workflow '{workflow_id}' has an unsupported status."
            )
        if self.tool_registry is None:
            raise WorkflowError(
                "A tool registry is required to resume an approved workflow."
            )

        for step in state.planned_steps:
            if step.name in state.executed_steps:
                continue
            try:
                self._execute_step(state, step)
            except ToolError as exc:
                self._fail(state, step.name, str(exc))
                return state
            except WorkflowError as exc:
                self._fail(state, step.name, str(exc))
                return state
            except Exception:
                logger.error(
                    "Workflow step failed unexpectedly: workflow_id=%s step=%s",
                    state.workflow_id,
                    step.name,
                )
                self._fail(
                    state,
                    step.name,
                    f"Tool '{step.name}' failed unexpectedly.",
                )
                return state

            state.executed_steps.append(step.name)
            state.save(self.storage_dir)

        state.status = WorkflowStatus.COMPLETED
        state.error = None
        state.save(self.storage_dir)
        _audit(state.workflow_id, "executed")
        return state

    def list_pending_workflows(self) -> list[WorkflowState]:
        """Return pending workflows in deterministic workflow-id order."""

        pending: list[WorkflowState] = []
        if not self.storage_dir.exists():
            return pending
        for source in sorted(self.storage_dir.glob("*.json")):
            try:
                state = WorkflowState.from_json(
                    source.read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                logger.error(
                    "Workflow state file could not be read: file=%s",
                    source.name,
                )
                continue
            if state.status == WorkflowStatus.PENDING_APPROVAL:
                pending.append(state)
        return pending

    def _execute_step(
        self,
        state: WorkflowState,
        step: WorkflowStep,
    ) -> None:
        if step.name == "summarize":
            state.final_answer = self.summarizer(
                state.query,
                state.tool_results,
            )
            state.tool_results[step.name] = {"answer": state.final_answer}
            return

        if step.name not in {"search_documents", "export_report"}:
            raise WorkflowTransitionError(
                f"Unknown planned workflow step: {step.name}"
            )
        if self.tool_registry is None:
            raise WorkflowError("A tool registry is required for workflow tools.")

        last_error: ToolError | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                result = self.tool_registry.execute(
                    step.name,
                    step.arguments,
                    approval_granted=step.requires_approval,
                )
                state.tool_results[step.name] = result
                return
            except (ToolExecutionError, TransientWorkflowToolError) as exc:
                last_error = exc
                if attempt == self.max_attempts:
                    break
            except ToolError:
                raise

        if last_error is None:
            raise WorkflowError(
                f"Tool '{step.name}' failed without a clear error."
            )
        raise ToolExecutionError(
            f"Tool '{step.name}' failed after {self.max_attempts} attempts."
        ) from last_error

    def _fail(
        self,
        state: WorkflowState,
        step_name: str,
        error: str,
    ) -> None:
        state.status = WorkflowStatus.FAILED
        state.error = error
        state.final_answer = None
        state.tool_results[step_name] = {"error": error}
        state.save(self.storage_dir)
        _audit(state.workflow_id, "failed")


def workflow_path(
    workflow_id: str,
    storage_dir: str | Path = DEFAULT_WORKFLOW_DIR,
) -> Path:
    """Resolve a safe workflow JSON path."""

    if not WORKFLOW_ID_PATTERN.fullmatch(workflow_id):
        raise WorkflowStorageError("Invalid workflow ID.")
    return Path(storage_dir) / f"{workflow_id}.json"


def start_workflow(
    query: str,
    *,
    workflow_id: str | None = None,
    include_export: bool = True,
    storage_dir: str | Path = DEFAULT_WORKFLOW_DIR,
) -> WorkflowState:
    """Start a workflow using the default state directory."""

    return WorkflowManager(storage_dir=storage_dir).start_workflow(
        query,
        workflow_id=workflow_id,
        include_export=include_export,
    )


def approve_workflow(
    workflow_id: str,
    approved: bool,
    *,
    storage_dir: str | Path = DEFAULT_WORKFLOW_DIR,
) -> WorkflowState:
    """Approve or reject a saved workflow."""

    return WorkflowManager(storage_dir=storage_dir).approve_workflow(
        workflow_id,
        approved,
    )


def resume_workflow(
    workflow_id: str,
    *,
    tool_registry: ToolExecutor,
    storage_dir: str | Path = DEFAULT_WORKFLOW_DIR,
    summarizer: Summarizer | None = None,
    max_attempts: int = 2,
) -> WorkflowState:
    """Resume an approved workflow from saved state."""

    manager = WorkflowManager(
        tool_registry,
        storage_dir=storage_dir,
        summarizer=summarizer,
        max_attempts=max_attempts,
    )
    return manager.resume_workflow(workflow_id)


def list_pending_workflows(
    *,
    storage_dir: str | Path = DEFAULT_WORKFLOW_DIR,
) -> list[WorkflowState]:
    """List pending workflows using the default state directory."""

    return WorkflowManager(storage_dir=storage_dir).list_pending_workflows()


def load_workflow(
    workflow_id: str,
    *,
    storage_dir: str | Path = DEFAULT_WORKFLOW_DIR,
) -> WorkflowState:
    """Load one workflow state."""

    return WorkflowState.load(workflow_id, storage_dir)


def _summarize_search_results(
    query: str,
    tool_results: dict[str, dict[str, Any]],
) -> str:
    del query
    search_result = tool_results.get("search_documents", {})
    raw_matches = search_result.get("matches")
    matches = (
        [match for match in raw_matches if isinstance(match, dict)]
        if isinstance(raw_matches, list)
        else []
    )
    if not matches:
        return (
            "The documents do not contain enough information to answer "
            "that safely."
        )

    top_source = matches[0].get("source")
    if top_source:
        matches = [
            match for match in matches if match.get("source") == top_source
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


def _audit(workflow_id: str, transition: str) -> None:
    """Log a workflow transition without query or result values."""

    logger.info(
        "Workflow transition: workflow_id=%s transition=%s",
        workflow_id,
        transition,
    )
