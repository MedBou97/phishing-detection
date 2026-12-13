"""Local FastAPI interface for dataset exploration and workflow monitoring."""

import csv
import json
from asyncio import sleep
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from io import StringIO
from itertools import islice
from pathlib import Path
from time import monotonic
from typing import Annotated, Literal

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StrictBool, StringConstraints

from backend.api.auth import COOKIE, AccessControl, install_auth
from backend.api.dataset import DatasetView
from backend.api.runs import TERMINAL, RunService
from backend.dataset import DEFAULT_SOURCE, ROOT
from backend.model_comparison import METRIC_COLUMNS
from backend.tools.dataset import NUMERIC_FIELDS


class StartRun(BaseModel):
    request: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=3000)
    ]
    parent_run: str | None = None
    detect_outliers: StrictBool | None = None


class Approval(BaseModel):
    approved: StrictBool


async def stream_events(
    service: RunService,
    run_id: str,
    after: int,
    access: AccessControl,
    session_token: str | None,
) -> AsyncIterator[bytes]:
    path = service.path(run_id) / "events.jsonl"
    # Track the byte offset so polling an active file does not reread its history.
    offset = 0
    sequence = 0
    last_sent = monotonic()
    while access.valid(session_token):
        # The runner appends the event before publishing the corresponding snapshot.
        state = service.snapshot(run_id)
        if path.is_file():
            with path.open("rb") as file:
                file.seek(offset)
                for line in file:
                    if not line.endswith(b"\n"):
                        break
                    offset += len(line)
                    sequence += 1
                    if sequence > after:
                        yield f"id: {sequence}\ndata: ".encode() + line + b"\n"
                        last_sent = monotonic()
        if state["status"] in TERMINAL and not state["busy"]:
            return
        if monotonic() - last_sent >= 15:
            yield b": keep-alive\n\n"
            last_sent = monotonic()
        await sleep(0.25)


def create_app(
    source: Path = DEFAULT_SOURCE,
    runs_root: Path = ROOT / "data" / "runs",
    provider_factory=None,
    access: AccessControl | None = None,
    frontend: Path | None = None,
) -> FastAPI:
    service = RunService(source, runs_root, provider_factory)
    dataset = DatasetView(source)
    access = access if access is not None else AccessControl.from_environment()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        service.worker.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="PhiUSIIL Workflow API", lifespan=lifespan)
    install_auth(app, access)

    def read_dataset(operation, *args):
        try:
            return operation(*args)
        except FileNotFoundError:
            raise HTTPException(404, "Local PhiUSIIL CSV is missing.") from None
        except (OSError, ValueError):
            raise HTTPException(
                422, "The local PhiUSIIL CSV could not be read."
            ) from None

    @app.get("/api/dataset")
    def dataset_summary():
        return read_dataset(dataset.summary)

    @app.get("/api/dataset/samples")
    def dataset_samples(
        label: Annotated[int | None, Query(ge=0, le=1)] = None,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
    ):
        return read_dataset(dataset.samples, label, offset, limit)

    @app.get("/api/dataset/distribution")
    def dataset_distribution(
        feature: str, bins: Annotated[int, Query(ge=2, le=50)] = 20
    ):
        if feature not in NUMERIC_FIELDS or feature == "label":
            raise HTTPException(
                422, "Choose a numeric feature from the dataset summary."
            )
        return read_dataset(dataset.distribution, feature, bins)

    @app.get("/api/runs")
    def list_runs():
        return service.list_runs()

    @app.post("/api/runs", status_code=202)
    def create_run(body: StartRun):
        run_id = service.start(body.request, body.parent_run, body.detect_outliers)
        return {"run_id": run_id}

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str):
        return service.snapshot(run_id)

    @app.post("/api/runs/{run_id}/approvals/{kind}", status_code=202)
    def decide(run_id: str, kind: Literal["plan", "outliers"], body: Approval):
        service.decide(run_id, kind, body.approved)
        return {"run_id": run_id}

    @app.get("/api/runs/{run_id}/events")
    async def events(
        run_id: str,
        request: Request,
        after: Annotated[int, Query(ge=0)] = 0,
        last_event_id: Annotated[int | None, Header(ge=0)] = None,
    ):
        state = service.snapshot(run_id)
        # A browser reconnect should resume from its last acknowledged event.
        cursor = last_event_id if last_event_id is not None else after
        if state["status"] in TERMINAL and not state["busy"] and cursor:
            path = service.path(run_id) / "events.jsonl"
            with path.open("rb") as file:
                count = sum(1 for line in file if line.endswith(b"\n"))
            if cursor >= count:
                return Response(status_code=204)
        return StreamingResponse(
            stream_events(service, run_id, cursor, access, request.cookies.get(COOKIE)),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    def result_path(run_id: str, name: str) -> Path:
        state = service.snapshot(run_id)
        if state["status"] != "completed":
            raise HTTPException(409, "Results are available after the run completes.")
        path = service.path(run_id) / name
        if not path.is_file():
            raise HTTPException(404, "Run artifact not found.")
        return path

    @app.get("/api/runs/{run_id}/results")
    def results(run_id: str):
        return json.loads(
            result_path(run_id, "results.json").read_text(encoding="utf-8")
        )

    @app.get("/api/runs/{run_id}/results/predictions")
    def prediction_examples(
        run_id: str, limit: Annotated[int, Query(ge=1, le=100)] = 20
    ):
        with result_path(run_id, "predictions.csv").open(
            encoding="utf-8", newline=""
        ) as file:
            return [
                {key: int(value) for key, value in row.items()}
                for row in islice(csv.DictReader(file), limit)
            ]

    @app.get("/api/runs/{run_id}/exports/{artifact}")
    def export(
        run_id: str, artifact: Literal["results.json", "predictions.csv", "metrics.csv"]
    ):
        if artifact == "metrics.csv":
            report = results(run_id)
            buffer = StringIO()
            writer = csv.writer(buffer)
            writer.writerow(["model", *METRIC_COLUMNS])
            for name, metrics in report["models"].items():
                writer.writerow([name, *(metrics[column] for column in METRIC_COLUMNS)])
            return Response(
                buffer.getvalue(),
                media_type="text/csv",
                headers={"Content-Disposition": 'attachment; filename="metrics.csv"'},
            )
        media_type = "application/json" if artifact.endswith(".json") else "text/csv"
        return FileResponse(
            result_path(run_id, artifact), media_type=media_type, filename=artifact
        )

    # Register API routes before the root mount serves the production build.
    if frontend is not None and (frontend / "index.html").is_file():
        app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
    return app


app = create_app(frontend=ROOT / "frontend" / "dist")
