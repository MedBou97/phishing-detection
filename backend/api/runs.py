"""Single-worker access to the CLI workflow and its saved artifacts."""

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from uuid import uuid4

from fastapi import HTTPException

from backend.models.prototype_model import load_provider
from backend.workflow.runner import Workflow
from backend.workflow.stages import write_json

RUN_ID = re.compile(r"workflow-[0-9a-f]{12}")
TERMINAL = {"completed", "declined", "failed", "interrupted"}
logger = logging.getLogger(__name__)


class RunService:
    def __init__(self, source: Path, root: Path, provider_factory=None):
        self.source = source
        self.root = root
        self.provider_factory = provider_factory or (
            lambda: load_provider(requests_per_minute=12)
        )
        self.provider = None
        # Serialize runs so agent phases share one provider and its request pacing.
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="workflow")
        self.lock = Lock()
        self.active: set[str] = set()
        self.runs: dict[str, Workflow] = {}

    def path(self, run_id: str) -> Path:
        if not RUN_ID.fullmatch(run_id):
            raise HTTPException(404, "Run not found.")
        return self.root / run_id

    def snapshot(self, run_id: str) -> dict:
        path = self.path(run_id)
        with self.lock:
            active = run_id in self.active
            available = run_id in self.runs
            try:
                state = json.loads((path / "workflow.json").read_text(encoding="utf-8"))
            except FileNotFoundError:
                if active:
                    return {"run_id": run_id, "status": "queued", "busy": True}
                raise HTTPException(404, "Run not found.") from None
        # A saved snapshot can outlive the in-memory workflow that produced it.
        if not available and not active and state["status"] not in TERMINAL:
            state["status"] = "interrupted"
        return {"run_id": run_id, "busy": active, **state}

    def list_runs(self) -> list[dict]:
        folders = [
            path
            for path in self.root.glob("workflow-*")
            if RUN_ID.fullmatch(path.name) and (path / "workflow.json").is_file()
        ]
        folders.sort(
            key=lambda path: (path / "workflow.json").stat().st_mtime, reverse=True
        )
        persisted = [self.snapshot(path.name) for path in folders]
        with self.lock:
            queued = self.active.difference(path.name for path in folders)
        return [self.snapshot(run_id) for run_id in sorted(queued)] + persisted

    def start(self, request: str, parent_run: str | None, detect_outliers: bool | None = None) -> str:
        with self.lock:
            parent = None
            if parent_run is not None:
                self.path(parent_run)
                parent = self.runs.get(parent_run)
                if (
                    parent is None
                    or parent.status != "completed"
                    or parent_run in self.active
                ):
                    raise HTTPException(
                        409, "Follow-ups require a completed run in this API session."
                    )
            run_id = f"workflow-{uuid4().hex[:12]}"
            self.queue(run_id, lambda: self.plan(run_id, request, parent, detect_outliers))
        return run_id

    def plan(self, run_id: str, request: str, parent: Workflow | None, detect_outliers: bool | None) -> None:
        if self.provider is None:
            self.provider = self.provider_factory()
        workflow = Workflow(self.provider, self.source, self.path(run_id), parent, detect_outliers=detect_outliers)
        with self.lock:
            self.runs[run_id] = workflow
        workflow.propose(request)

    def decide(self, run_id: str, kind: str, approved: bool) -> None:
        path = self.path(run_id)
        expected = (
            "awaiting_plan_approval" if kind == "plan" else "awaiting_outlier_approval"
        )
        with self.lock:
            if run_id in self.active:
                raise HTTPException(409, "The run has an operation in progress.")
            workflow = self.runs.get(run_id)
            if workflow is None and not (path / "workflow.json").is_file():
                raise HTTPException(404, "Run not found.")
            if workflow is None or workflow.status != expected:
                raise HTTPException(409, f"No pending {kind} approval.")
            # Reserve the run under the same lock used to validate the approval.
            self.queue(run_id, lambda: self.apply_decision(workflow, kind, approved))

    @staticmethod
    def apply_decision(workflow: Workflow, kind: str, approved: bool) -> None:
        if kind == "plan":
            workflow.decide_plan(approved)
        else:
            workflow.decide_outliers(approved)
        if workflow.status == "running":
            workflow.run_until_pause()

    def queue(self, run_id: str, action) -> None:
        """Reserve a run and submit its operation while holding the service lock."""
        self.active.add(run_id)
        self.worker.submit(self.perform, run_id, action)

    def perform(self, run_id: str, action) -> None:
        try:
            action()
        except Exception:
            logger.exception("Workflow operation failed for %s", run_id)
            with self.lock:
                workflow = self.runs.get(run_id)
            if workflow:
                workflow.status = "failed"
                workflow.summary = (
                    "The workflow operation failed. See server and run logs."
                )
                workflow.record("failed", message=workflow.summary)
            else:
                path = self.path(run_id)
                path.mkdir(parents=True, exist_ok=True)
                message = "Could not initialize the workflow. Check the server configuration and logs."
                event = {"event": "failed", "message": message}
                (path / "events.jsonl").write_text(
                    json.dumps(event) + "\n", encoding="utf-8"
                )
                write_json(
                    path / "workflow.json", {"status": "failed", "summary": message}
                )
        finally:
            with self.lock:
                self.active.discard(run_id)
                workflow = self.runs.get(run_id)
                if workflow and workflow.status in {
                    "awaiting_plan_approval",
                    "awaiting_outlier_approval",
                }:
                    # The UI can submit the next decision after the operation releases the run.
                    workflow.record("approval_ready", status=workflow.status)
