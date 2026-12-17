from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import main
from src.tools import ToolExecutionError
from src.workflow import (
    WorkflowManager,
    WorkflowState,
    WorkflowStatus,
    approve_workflow,
    list_pending_workflows,
    load_workflow,
    resume_workflow,
    start_workflow,
)


class RecordingRegistry:
    def __init__(
        self,
        *,
        fail_search: bool = False,
    ) -> None:
        self.calls: list[tuple[str, dict[str, Any], bool]] = []
        self.fail_search = fail_search

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        approval_granted: bool = False,
    ) -> dict[str, Any]:
        self.calls.append((name, arguments, approval_granted))
        if name == "search_documents":
            if self.fail_search:
                raise ToolExecutionError("Search failed.")
            return {
                "matches": [
                    {
                        "source": "attendance.md",
                        "chunk_index": 0,
                        "score": 0.9,
                        "chunk_text": "Five absences trigger a meeting.",
                    }
                ]
            }
        if name == "export_report":
            return {"title": "Workflow report", "report": "report body"}
        raise AssertionError(f"unexpected tool: {name}")


def test_workflow_state_persists_and_reloads(tmp_path: Path) -> None:
    state = WorkflowState(
        workflow_id="workflow-1",
        query="attendance",
        status=WorkflowStatus.PENDING_APPROVAL,
        planned_steps=[],
    )

    path = state.save(tmp_path)
    loaded = WorkflowState.load("workflow-1", tmp_path)

    assert path == tmp_path / "workflow-1.json"
    assert loaded == state


def test_consequential_step_waits_for_approval(tmp_path: Path) -> None:
    registry = RecordingRegistry()
    manager = WorkflowManager(registry, storage_dir=tmp_path)
    state = manager.start_workflow("attendance")

    resumed = manager.resume_workflow(state.workflow_id)

    assert resumed.status == WorkflowStatus.PENDING_APPROVAL
    assert registry.calls == []
    assert resumed.executed_steps == []


def test_approval_allows_workflow_to_complete(tmp_path: Path) -> None:
    registry = RecordingRegistry()
    manager = WorkflowManager(registry, storage_dir=tmp_path)
    state = manager.start_workflow("attendance")

    approved = manager.approve_workflow(state.workflow_id, approved=True)
    completed = manager.resume_workflow(state.workflow_id)

    assert approved.status == WorkflowStatus.APPROVED
    assert completed.status == WorkflowStatus.COMPLETED
    assert completed.executed_steps == [
        "search_documents",
        "export_report",
        "summarize",
    ]
    assert completed.final_answer is not None
    assert "Five absences trigger a meeting." in completed.final_answer
    assert registry.calls[-1][0] == "export_report"
    assert registry.calls[-1][2] is True


def test_rejected_approval_fails_without_execution(tmp_path: Path) -> None:
    registry = RecordingRegistry()
    manager = WorkflowManager(registry, storage_dir=tmp_path)
    state = manager.start_workflow("attendance")

    rejected = manager.approve_workflow(state.workflow_id, approved=False)
    resumed = manager.resume_workflow(state.workflow_id)

    assert rejected.status == WorkflowStatus.FAILED
    assert rejected.error == "Workflow rejected by human approval."
    assert resumed.final_answer is None
    assert registry.calls == []


def test_transient_tool_failure_retries_then_marks_failed(tmp_path: Path) -> None:
    registry = RecordingRegistry(fail_search=True)
    manager = WorkflowManager(
        registry,
        storage_dir=tmp_path,
        max_attempts=2,
    )
    state = manager.start_workflow("attendance", include_export=False)

    failed = manager.resume_workflow(state.workflow_id)

    assert failed.status == WorkflowStatus.FAILED
    assert failed.final_answer is None
    assert "failed after 2 attempts" in (failed.error or "")
    assert len(registry.calls) == 2


def test_cli_resume_path_uses_saved_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "attendance.md").write_text(
        "Five unexcused absences trigger a parent meeting.",
        encoding="utf-8",
    )
    workflow_dir = tmp_path / "workflows"
    monkeypatch.setenv("DOCUMENTS_DIR", str(documents))
    monkeypatch.setenv("INDEX_PATH", str(tmp_path / "index.json"))
    monkeypatch.setenv("WORKFLOW_DIR", str(workflow_dir))

    assert main.run(["workflow", "start", "unexcused", "absences"]) == 0
    started = capsys.readouterr().out
    workflow_id = next(
        line.split(": ", 1)[1]
        for line in started.splitlines()
        if line.startswith("Workflow ID:")
    )

    assert main.run(["workflow", "approve", workflow_id]) == 0
    assert main.run(["workflow", "resume", workflow_id]) == 0
    output = capsys.readouterr().out

    assert "Status: completed" in output
    assert "Final answer:" in output
    assert "attendance.md" in output
    assert load_workflow(workflow_id, storage_dir=workflow_dir).status == (
        WorkflowStatus.COMPLETED
    )


def test_module_helpers_start_list_approve_and_resume(tmp_path: Path) -> None:
    state = start_workflow(
        "attendance",
        workflow_id="helper-workflow",
        storage_dir=tmp_path,
    )
    assert [item.workflow_id for item in list_pending_workflows(
        storage_dir=tmp_path
    )] == ["helper-workflow"]

    approved = approve_workflow(
        state.workflow_id,
        True,
        storage_dir=tmp_path,
    )
    completed = resume_workflow(
        state.workflow_id,
        tool_registry=RecordingRegistry(),
        storage_dir=tmp_path,
    )

    assert approved.status == WorkflowStatus.APPROVED
    assert completed.status == WorkflowStatus.COMPLETED
