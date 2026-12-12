"""Run the approved Task 1 delegation demo from the repository root."""

import argparse
from pathlib import Path
from uuid import uuid4

from backend.agents.prototype import PLAN, SAMPLES, run_prototype
from backend.models.prototype_model import load_provider


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--approve", action="store_true", help="Approve the displayed demo plan."
    )
    args = parser.parse_args()
    print(PLAN)
    print(f"Samples: {SAMPLES}")
    if not args.approve:
        print("Run again with --approve to start.")
        return

    project = Path(__file__).resolve().parents[1]
    log_path = project / "results" / "prototype" / f"{uuid4().hex}.jsonl"
    print(f"Audit log: {log_path}", flush=True)
    try:
        provider = load_provider()
        print(f"Model: {provider.model_id}", flush=True)
        answer = run_prototype(provider, log_path)
    except (RuntimeError, ValueError) as error:
        parser.exit(1, f"Prototype failed: {error}\n")
    print(f"Main agent result: {answer}")


if __name__ == "__main__":
    main()
