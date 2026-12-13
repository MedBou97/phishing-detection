"""Exercise the complete HTTP workflow with scripted model responses."""

import csv
import random
import unittest
from asyncio import sleep
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from httpx2 import ASGITransport, AsyncClient
from test_prototype import ScriptedModel, reply
from test_workflow import plan_replies, stage_replies

from backend.api.auth import AccessControl
from backend.api.main import create_app
from backend.tools.dataset import NUMERIC_FIELDS, TEXT_FIELDS


async def wait_for(client, url, status):
    # Approval endpoints enqueue work. Poll for the state that the browser will see.
    deadline = monotonic() + 15
    while monotonic() < deadline:
        response = await client.get(url)
        state = response.json()
        if state["status"] == status and not state["busy"]:
            return state
        if state["status"] == "failed":
            raise AssertionError(state)
        await sleep(0.02)
    raise AssertionError(f"Timed out waiting for {status}: {state}")


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_workflow_approvals_sse_and_results(self):
        # Script only the LLM responses. The request handlers and Python stages run normally.
        responses = plan_replies()
        for stage in ("transform", "filter", "extract_features", "detect_outliers"):
            responses.extend(stage_replies(stage))
        responses.append(
            [
                reply(
                    "pause",
                    "final_answer",
                    answer="Approve excluding the flagged rows?",
                )
            ]
        )
        for stage in ("execute_algorithms", "evaluate"):
            responses.extend(stage_replies(stage))
        responses.append(
            [reply("summary", "final_answer", answer="Comparison complete.")]
        )

        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "fixture.csv"
            rng = random.Random(42)
            with source.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=TEXT_FIELDS + NUMERIC_FIELDS)
                writer.writeheader()
                for index in range(200):
                    label = index % 2
                    values = {
                        name: str(rng.randrange(30) + label * 20)
                        for name in NUMERIC_FIELDS
                    }
                    writer.writerow(
                        dict.fromkeys(TEXT_FIELDS, "")
                        | values
                        | {
                            "URL": f"https://host{index}.example/",
                            "label": str(label),
                        }
                    )

            password = "integration-test-password"
            app = create_app(
                source,
                root / "runs",
                lambda: ScriptedModel(responses),
                AccessControl(password),
            )
            async with (
                app.router.lifespan_context(app),
                AsyncClient(
                    transport=ASGITransport(app=app), base_url="http://testserver"
                ) as client,
            ):
                self.assertEqual(
                    (
                        await client.post(
                            "/api/runs", json={"request": "Compare models."}
                        )
                    ).status_code,
                    401,
                )
                self.assertEqual(
                    (
                        await client.get("/api/runs/workflow-000000000000/events")
                    ).status_code,
                    401,
                )
                self.assertEqual(
                    (
                        await client.get(
                            "/api/runs/workflow-000000000000/exports/metrics.csv"
                        )
                    ).status_code,
                    401,
                )
                hostile = await client.post(
                    "/api/auth/login",
                    json={"password": password},
                    headers={"Origin": "https://other.example"},
                )
                self.assertEqual(hostile.status_code, 403)
                login = await client.post(
                    "/api/auth/login", json={"password": password}
                )
                self.assertEqual(login.status_code, 200)
                self.assertIn("HttpOnly", login.headers["set-cookie"])
                self.assertEqual((await client.get("/api/dataset")).json()["rows"], 200)
                samples = (
                    await client.get("/api/dataset/samples?label=0&limit=2")
                ).json()
                self.assertEqual(samples["total"], 100)
                self.assertEqual(len(samples["rows"]), 2)
                histogram = (
                    await client.get(
                        "/api/dataset/distribution?feature=URLLength&bins=8"
                    )
                ).json()
                self.assertEqual(sum(item["count"] for item in histogram["bins"]), 200)

                response = await client.post(
                    "/api/runs", json={"request": "Compare models."}
                )
                self.assertEqual(response.status_code, 202)
                url = f"/api/runs/{response.json()['run_id']}"
                plan = await wait_for(client, url, "awaiting_plan_approval")
                self.assertEqual(plan["reports"], {})
                self.assertIn("Approve", plan["summary"])
                self.assertEqual((await client.get(f"{url}/results")).status_code, 409)
                self.assertEqual(
                    (
                        await client.post(
                            f"{url}/approvals/outliers", json={"approved": True}
                        )
                    ).status_code,
                    409,
                )
                self.assertEqual(
                    (
                        await client.post(
                            f"{url}/approvals/plan", json={"approved": "yes"}
                        )
                    ).status_code,
                    422,
                )

                self.assertEqual(
                    (
                        await client.post(
                            f"{url}/approvals/plan", json={"approved": True}
                        )
                    ).status_code,
                    202,
                )
                paused = await wait_for(client, url, "awaiting_outlier_approval")
                self.assertNotIn("execute_algorithms", paused["reports"])
                transform = paused["reports"]["transform"]
                self.assertEqual(transform["column_types"], {"int": 51, "float": 0, "text": 5})
                self.assertEqual(transform["label_values"], [0, 1])
                filtered = paused["reports"]["filter"]
                self.assertEqual(filtered["source_class_counts"], {"phishing": 100, "legitimate": 100})
                features = paused["reports"]["extract_features"]
                self.assertEqual(features["feature_types"], {"int": 44, "float": 0, "text": 0})
                self.assertEqual(features["output_dtype"], "float64")
                self.assertEqual(features["imputed_values"], 0)
                self.assertEqual(
                    (
                        await client.post(
                            f"{url}/approvals/plan", json={"approved": True}
                        )
                    ).status_code,
                    409,
                )
                self.assertEqual(
                    (
                        await client.post(
                            f"{url}/approvals/outliers", json={"approved": False}
                        )
                    ).status_code,
                    202,
                )
                completed = await wait_for(client, url, "completed")
                self.assertEqual(
                    completed["reports"]["execute_algorithms"]["outliers_excluded"], 0
                )

                events = await client.get(f"{url}/events")
                self.assertIn("text/event-stream", events.headers["content-type"])
                ids = [
                    int(line[4:])
                    for line in events.text.splitlines()
                    if line.startswith("id: ")
                ]
                self.assertEqual(ids, list(range(1, len(ids) + 1)))
                self.assertIn('"event": "awaiting_outlier_approval"', events.text)
                replay = await client.get(
                    f"{url}/events?after=1", headers={"Last-Event-ID": str(ids[-2])}
                )
                self.assertEqual(
                    [
                        line
                        for line in replay.text.splitlines()
                        if line.startswith("id: ")
                    ],
                    [f"id: {ids[-1]}"],
                )
                self.assertEqual(
                    (await client.get(f"{url}/events?after={ids[-1]}")).status_code, 204
                )
                self.assertEqual(
                    len((await client.get(f"{url}/results")).json()["models"]), 3
                )
                self.assertEqual(
                    len(
                        (await client.get(f"{url}/results/predictions?limit=3")).json()
                    ),
                    3,
                )
                self.assertIn(
                    "peak_rss_mib",
                    (await client.get(f"{url}/exports/metrics.csv")).text,
                )
                self.assertIn(
                    "attachment",
                    (await client.get(f"{url}/exports/predictions.csv")).headers[
                        "content-disposition"
                    ],
                )

                # Replaying a revoked cookie must fail even if the browser forgets to delete it.
                original_token = client.cookies.get("phiusiil_session")
                self.assertEqual(
                    (await client.post("/api/auth/logout", json={})).status_code, 200
                )
                forbidden = await client.get(
                    url, headers={"Cookie": f"phiusiil_session={original_token}"}
                )
                self.assertEqual(forbidden.status_code, 401)

    async def test_password_setup_and_attempt_limit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for password in (None, "integration-test-password"):
                app = create_app(
                    root / "data.csv",
                    root,
                    access=AccessControl(password, "https://workbench.example"),
                )
                async with AsyncClient(
                    transport=ASGITransport(app=app),
                    base_url="https://workbench.example",
                ) as client:
                    session = await client.get("/api/auth/session")
                    self.assertEqual(
                        session.json(),
                        {"authenticated": False, "configured": password is not None},
                    )
                    if password is None:
                        response = await client.post(
                            "/api/auth/login", json={"password": "anything"}
                        )
                        self.assertEqual(response.status_code, 503)
                    else:
                        response = await client.post(
                            "/api/auth/login", json={"password": password}
                        )
                        self.assertIn("Secure", response.headers["set-cookie"])
                        for _ in range(8):
                            self.assertEqual(
                                (
                                    await client.post(
                                        "/api/auth/login", json={"password": "wrong"}
                                    )
                                ).status_code,
                                401,
                            )
                        self.assertEqual(
                            (
                                await client.post(
                                    "/api/auth/login", json={"password": password}
                                )
                            ).status_code,
                            429,
                        )
