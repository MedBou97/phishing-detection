"""Compare the three classifiers on the full prepared training partition."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import file_digest
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import sklearn

from backend.dataset import ROOT
from backend.tools.dataset import (
    LEGITIMATE_LABEL,
    PHISHING_LABEL,
    TRAINING_FEATURES,
    class_counts,
)
from backend.tools.model_comparison import MODELS, benchmark_model, evaluate_predictions

METRIC_COLUMNS = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "fit_seconds",
    "predict_seconds",
    "runtime_seconds",
    "peak_rss_mib",
)


def compare(prepared: Path, output: Path) -> list[dict]:
    features_path = prepared / "features.npz"
    preparation = json.loads(
        (prepared / "preparation.json").read_text(encoding="utf-8")
    )
    if preparation["outliers"]["applied"] is not False:
        raise ValueError(
            "This baseline requires the full, unfiltered training partition."
        )
    if preparation["positive_label"] != PHISHING_LABEL or preparation[
        "features"
    ] != list(TRAINING_FEATURES):
        raise ValueError(
            "Prepared artifacts use an incompatible label or feature mapping."
        )
    with np.load(features_path, allow_pickle=False) as data:
        actual = data["holdout_labels"]
        row_ids = data["holdout_source_rows"]
        if (
            actual.shape != (preparation["holdout_rows"],)
            or row_ids.shape != actual.shape
            or data["train_labels"].shape != (preparation["train_rows"],)
            or not np.isin(actual, (PHISHING_LABEL, LEGITIMATE_LABEL)).all()
        ):
            raise ValueError("Prepared arrays do not match the preparation report.")
    with features_path.open("rb") as file:
        features_hash = file_digest(file, "sha256").hexdigest()

    # Retain the holdout row IDs so all model predictions can be compared row by row.
    results = []
    prediction_columns = {"source_row": row_ids, "actual_label": actual}
    # A new process per algorithm gives each peak RSS measurement its own baseline.
    with ProcessPoolExecutor(
        max_workers=1,
        max_tasks_per_child=1,
        mp_context=get_context("spawn"),
    ) as worker:
        for name in MODELS:
            print(f"Training {name}", flush=True)
            predicted, performance = worker.submit(
                benchmark_model, name, features_path
            ).result()
            prediction_columns[name] = predicted
            results.append(
                {
                    "model": name,
                    **evaluate_predictions(actual, predicted),
                    **performance,
                }
            )

    report = {
        "source_sha256": preparation["source_sha256"],
        "split_sha256": preparation["split_sha256"],
        "features_sha256": features_hash,
        "scikit_learn_version": sklearn.__version__,
        "train_rows": preparation["train_rows"],
        "holdout_rows": preparation["holdout_rows"],
        "holdout_class_counts": class_counts(pd.Series(actual)),
        "outlier_exclusion": False,
        "positive_label": PHISHING_LABEL,
        "confusion_matrix_label_order": [LEGITIMATE_LABEL, PHISHING_LABEL],
        "memory_method": "Peak RSS in a fresh worker, including interpreter, data loading and model",
        "models": results,
    }
    # Write the three export files before publishing the output directory.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "comparison"
        staging.mkdir()
        pd.DataFrame(results).loc[:, ["model", *METRIC_COLUMNS]].to_csv(
            staging / "metrics.csv", index=False
        )
        pd.DataFrame(prediction_columns).to_csv(
            staging / "predictions.csv", index=False
        )
        (staging / "comparison.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(output)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepared", type=Path, default=ROOT / "data/runs/phiusiil-prepared"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/runs/phiusiil-baseline"
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("The output directory already exists. Choose a new --output path.")

    try:
        results = compare(args.prepared, args.output)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Comparison failed: {error}\n")

    for result in results:
        print(
            f"{result['model']}: accuracy={result['accuracy']:.4f}, F1={result['f1']:.4f}"
        )
    print(f"Artifacts: {args.output}")


if __name__ == "__main__":
    main()
