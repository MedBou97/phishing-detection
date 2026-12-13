"""Run the seven-agent workflow interactively from a terminal."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

from backend.dataset import DEFAULT_SOURCE, ROOT
from backend.models.prototype_model import load_provider
from backend.workflow.runner import Workflow


def ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    # A closed input stream is treated like an empty response.
    except EOFError:
        return ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", help="Natural-language comparison request.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_SOURCE)
    args = parser.parse_args()

    try:
        provider = load_provider(requests_per_minute=12)
    except ValueError as error:
        parser.exit(1, f"Provider configuration failed: {error}\n")
    previous = None
    request = args.request
    while request:
        output = ROOT / "data" / "runs" / f"workflow-{uuid4().hex[:12]}"
        workflow = Workflow(provider, args.csv.resolve(), output, previous)
        print(f"Run artifacts: {output}", flush=True)
        print(workflow.propose(request), flush=True)
        if workflow.status != "awaiting_plan_approval":
            parser.exit(
                1, "No valid plan was produced. See workflow.json and llm.jsonl.\n"
            )
        # Display the exact settings before accepting a start decision.
        print(json.dumps(workflow.plan, indent=2), flush=True)
        workflow.decide_plan(
            ask("Approve this plan? Type yes to approve: ").lower() == "yes"
        )
        while workflow.status in {"running", "awaiting_outlier_approval"}:
            if workflow.status == "awaiting_outlier_approval":
                report = workflow.reports["detect_outliers"]
                print(f"Proposed outliers: {json.dumps(report)}", flush=True)
                workflow.decide_outliers(
                    ask("Exclude these training rows? Type yes to approve: ").lower()
                    == "yes",
                )
            else:
                print(workflow.run_until_pause(), flush=True)
        if workflow.status == "failed":
            parser.exit(
                1, "Workflow failed. See workflow.json, events.jsonl, and llm.jsonl.\n"
            )
        if workflow.status != "completed":
            return
        # Pass the completed run to the follow-up so compatible data can be reused.
        previous = workflow
        request = ask("Follow-up request (Enter to finish): ")


if __name__ == "__main__":
    main()
