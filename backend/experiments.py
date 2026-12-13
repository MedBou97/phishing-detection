"""Reproduce Task 8 comparisons from the inspected PhiUSIIL split."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import GroupShuffleSplit

from backend.dataset import DEFAULT_SOURCE, ROOT
from backend.tools.dataset import normalized_hostname
from backend.tools.model_comparison import (
    DEFAULT_PARAMETERS,
    MODELS,
    benchmark_model,
    evaluate_predictions,
)
from backend.tools.preprocessing import load_partitions, prepare_features
from backend.workflow.stages import StageTools, write_json

SIZES = (10, 50, 100)
GRID = {
    "gaussian_nb": ("var_smoothing", [1e-11, 1e-9, 1e-7]),
    "decision_tree": ("max_depth", [4, 12, None]),
    "linear_svm": ("C", [0.1, 1.0, 10.0]),
}
RUNS = ROOT / "data/runs"


def prepare(output: Path) -> None:
    output.mkdir(parents=True)
    start = perf_counter()
    train, holdout, provenance = load_partitions(
        DEFAULT_SOURCE, RUNS / "phiusiil-seed-42"
    )
    load_seconds = perf_counter() - start
    cases = []
    # Each size reuses the fixed holdout and fits preprocessing on its own training sample.
    for size in SIZES:
        folder = output / str(size)
        folder.mkdir()
        tools = StageTools(DEFAULT_SOURCE, folder, {"training_percent": size})
        tools.train, tools.holdout = train, holdout
        start = perf_counter()
        tools.extract_features()
        preparation_seconds = perf_counter() - start
        start = perf_counter()
        proposal = tools.detect_outliers()
        detection_seconds = perf_counter() - start
        np.savez_compressed(
            folder / "prepared.npz",
            train_features=tools.train_features,
            train_labels=tools.sample["label"].to_numpy(dtype=int),
            holdout_features=tools.holdout_features,
            holdout_labels=holdout["label"].to_numpy(dtype=int),
            holdout_ids=holdout.index.to_numpy(dtype=int),
            train_ids=tools.sample.index.to_numpy(dtype=int),
        )
        cases.append(
            {
                "percent": size,
                "training_rows": len(tools.sample),
                "preparation_seconds": preparation_seconds,
                "detection_seconds": detection_seconds,
                "mask_sha256": sha256(
                    (folder / proposal["file"]).read_bytes()
                ).hexdigest(),
                **proposal,
            }
        )
        print(
            size,
            len(tools.sample),
            proposal["flagged"],
            proposal["class_counts"],
            flush=True,
        )
    write_json(
        output / "proposal.json",
        {**provenance, "load_seconds": load_seconds, "cases": cases},
    )


def paired(actual, left, right) -> dict:
    # McNemar uses only rows where one model was correct and the other was wrong.
    a, b = left == actual, right == actual
    left_only, right_only = int((a & ~b).sum()), int((b & ~a).sum())
    total = left_only + right_only
    return {
        "left_only_correct": left_only,
        "right_only_correct": right_only,
        "mcnemar_exact_p": float(binomtest(left_only, total).pvalue) if total else 1.0,
    }


def compare(output: Path, approval: str | None) -> None:
    proposal_path = output / "proposal.json"
    # An exclusion run must match the exact proposal that was approved.
    proposal_bytes = proposal_path.read_bytes()
    if approval and sha256(proposal_bytes).hexdigest() != approval:
        raise ValueError("The approved proposal fingerprint does not match.")
    mode = "exclude" if approval else "keep"
    if (output / f"{mode}.json").exists():
        raise ValueError(f"Comparison already exists for {mode}.")
    results = []
    with ProcessPoolExecutor(
        max_workers=1, max_tasks_per_child=1, mp_context=get_context("spawn")
    ) as pool:
        for case in json.loads(proposal_bytes)["cases"]:
            size = case["percent"]
            folder = output / str(size)
            with np.load(folder / "prepared.npz") as data:
                actual, ids = data["holdout_labels"], data["holdout_ids"]
                input_path = folder / "prepared.npz"
                training_rows = len(data["train_labels"])
                if approval:
                    mask_path = folder / case["file"]
                    if (
                        sha256(mask_path.read_bytes()).hexdigest()
                        != case["mask_sha256"]
                    ):
                        raise ValueError("The approved row mask has changed.")
                    mask = pd.read_csv(mask_path)
                    if not np.array_equal(mask["source_row"], data["train_ids"]):
                        raise ValueError("The mask does not match the training rows.")
                    keep = ~mask["proposed_exclusion"].to_numpy(dtype=bool)
                    training_rows = int(keep.sum())
                    input_path = folder / "excluded.npz"
                    np.savez_compressed(
                        input_path,
                        train_features=data["train_features"][keep],
                        train_labels=data["train_labels"][keep],
                        holdout_features=data["holdout_features"],
                    )
            predictions = {"source_row": ids, "actual": actual}
            for name in MODELS:
                predicted, perf = pool.submit(
                    benchmark_model, name, input_path
                ).result()
                predictions[name] = predicted
                results.append(
                    {
                        "training_percent": size,
                        "training_rows": training_rows,
                        "mode": mode,
                        "model": name,
                        **evaluate_predictions(actual, predicted),
                        **perf,
                    }
                )
            pd.DataFrame(predictions).to_csv(
                folder / f"{mode}-predictions.csv", index=False
            )
            print(mode, size, "complete", flush=True)
    write_json(
        output / f"{mode}.json", {"approval_sha256": approval, "models": results}
    )
    pd.DataFrame(results).drop(columns=["parameters", "confusion_matrix"]).to_csv(
        output / f"{mode}.csv", index=False
    )


def tune(output: Path) -> None:
    train, holdout, _ = load_partitions(DEFAULT_SOURCE, RUNS / "phiusiil-seed-42")
    urls = pd.read_csv(DEFAULT_SOURCE, usecols=["URL"])["URL"]
    group = urls.loc[train.index].str.strip().map(normalized_hostname)
    # Keep hostnames together inside the training-only validation split.
    fit, validation = next(
        GroupShuffleSplit(test_size=0.2, random_state=42).split(train, groups=group)
    )
    fit_rows, validation_rows = train.iloc[fit], train.iloc[validation]
    train_x, validation_x = prepare_features(fit_rows, validation_rows)
    input_path = output / "validation.npz"
    np.savez_compressed(
        input_path,
        train_features=train_x,
        train_labels=fit_rows["label"].to_numpy(dtype=int),
        holdout_features=validation_x,
    )
    results, choices, final = [], {}, []
    with ProcessPoolExecutor(
        max_workers=1, max_tasks_per_child=1, mp_context=get_context("spawn")
    ) as pool:
        for name, (key, values) in GRID.items():
            for value in values:
                predicted, perf = pool.submit(
                    benchmark_model, name, input_path, {key: value}
                ).result()
                results.append(
                    {
                        "model": name,
                        "parameter": key,
                        "value": value,
                        **evaluate_predictions(validation_rows["label"], predicted),
                        **perf,
                    }
                )
            best = max(
                (row for row in results if row["model"] == name),
                key=lambda row: (
                    row["f1"],
                    row["value"] == DEFAULT_PARAMETERS[name][key],
                ),
            )
            choices[name] = {key: best["value"]}
        # Evaluate each selected setting on the holdout after validation is finished.
        baseline = pd.read_csv(output / "100/keep-predictions.csv")
        if not np.array_equal(baseline["source_row"], holdout.index):
            raise ValueError(
                "Validation workflow and baseline use different holdout rows."
            )
        for name, choice in choices.items():
            predicted, perf = pool.submit(
                benchmark_model, name, output / "100/prepared.npz", choice
            ).result()
            final.append(
                {
                    "model": name,
                    "selected": choice,
                    **evaluate_predictions(holdout["label"], predicted),
                    **perf,
                    "paired_vs_default": paired(
                        holdout["label"].to_numpy(),
                        predicted,
                        baseline[name].to_numpy(),
                    ),
                }
            )
    write_json(
        output / "tuning.json",
        {
            "validation_rows": len(validation_rows),
            "fit_rows": len(fit_rows),
            "validation": results,
            "final_holdout": final,
        },
    )
    print("Parameter selection and final holdout complete", flush=True)


def telemetry(output: Path, run_ids: list[str] | None = None) -> None:
    # Match live telemetry to the dataset used by the benchmark.
    target = json.loads((output / "proposal.json").read_text())["source_sha256"]
    records = []
    selected = set(run_ids or [])
    for folder in sorted(RUNS.glob("workflow-*")):
        if selected and folder.name not in selected:
            continue
        path = folder / "workflow.json"
        if not path.is_file():
            continue
        state = json.loads(path.read_text())
        if (
            state["status"] != "completed"
            or state["reports"].get("transform", {}).get("source_sha256") != target
        ):
            continue
        agents = {}
        for row in map(json.loads, (folder / "llm.jsonl").read_text().splitlines()):
            name = row["agent"]
            info = agents.setdefault(
                name,
                {"llm_calls": 0, "llm_wall_seconds": 0.0, "stage_wall_seconds": 0.0},
            )
            info["llm_calls"] += 1
            info["llm_wall_seconds"] += row["duration_seconds"]
        for row in map(json.loads, (folder / "events.jsonl").read_text().splitlines()):
            if row["event"] == "stage_report":
                name = row["stage"] + "_agent"
                if name in agents:
                    agents[name]["stage_wall_seconds"] += row["duration_seconds"]
        records.extend(
            {
                "run": folder.name,
                "training_percent": state["plan"]["training_percent"],
                "outliers_excluded": state["reports"]["execute_algorithms"]["outliers_excluded"],
                "outlier_approval_requested": state["plan"]["exclude_outliers"],
                "agent": name,
                **values,
            }
            for name, values in agents.items()
        )
    pd.DataFrame(records, columns=[
        "run", "training_percent", "outliers_excluded", "outlier_approval_requested",
        "agent", "llm_calls", "llm_wall_seconds", "stage_wall_seconds",
    ]).to_csv(output / "agent-telemetry.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["prepare", "keep", "exclude", "tune", "telemetry"]
    )
    parser.add_argument("--output", type=Path, default=RUNS / "task8")
    parser.add_argument(
        "--approve-proposal", help="SHA-256 of proposal.json after explicit approval."
    )
    parser.add_argument(
        "--live-run", action="append", help="Include only this workflow ID in telemetry. Repeat for multiple runs."
    )
    args = parser.parse_args()
    if args.command == "exclude" and not args.approve_proposal:
        parser.error(
            "Outlier exclusion requires explicit approval of the saved proposal."
        )
    if args.command in {"keep", "exclude"}:
        compare(
            args.output, args.approve_proposal if args.command == "exclude" else None
        )
    elif args.command == "telemetry":
        telemetry(args.output, args.live_run)
    else:
        {"prepare": prepare, "tune": tune}[args.command](args.output)


if __name__ == "__main__":
    main()
