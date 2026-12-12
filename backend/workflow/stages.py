"""Python operations called by the six specialist agents."""

import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from backend.tools.dataset import (
    PHISHING_LABEL,
    TRAINING_FEATURES,
    class_counts,
    read_source,
    split_source,
)
from backend.tools.model_comparison import MODELS, benchmark_model, evaluate_predictions
from backend.tools.preprocessing import (
    prepare_features,
    propose_outliers,
    select_partition,
)


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


class StageTools:
    """Keep row-level data in Python and return compact reports to the agents."""

    def __init__(self, source: Path, output: Path, plan: dict):
        self.source = source
        self.output = output
        self.plan = plan
        self.exclude_approved = False

    def transform(self) -> dict:
        # Read the csv file and load its data to a DataFrame assigned to self.frame, and compute the
        # hash
        self.frame, self.digest = read_source(self.source)
        counts = {"rows": len(self.frame), "features": len(self.frame.columns) - 2}
        return {
            "before": counts,
            "after": counts,
            "encoding": "UTF-8",
            "format": "Schema-validated table with text fields parsed before numeric conversion",
            "source_sha256": self.digest,
        }

    def filter(self) -> dict:
        # returns assignment DataFrame which contains original index and the assigned partition (train/holdout), and a report of the number of excluded rows that are not valid
        assignments, report = split_source(self.frame, self.digest, self.source.name)
        assignments.to_csv(self.output / "split.csv", index=False)

        # store the actual rows of training and holdout partitions in self.train and self.holdout for later use
        self.train = select_partition(self.frame, assignments, "train")
        self.holdout = select_partition(self.frame, assignments, "holdout")
        return {
            "excluded_rows": report["excluded_rows"],
            "train_rows": len(self.train),
            "holdout_rows": len(self.holdout),
            "holdout_seed": 42,
        }

    def extract_features(self) -> dict:
        # user might give a percentage of training rows, we use the loaded training partition and balanced sample it to the given percentage.
        percent = self.plan["training_percent"]
        self.sample = self.train
        if percent < 100:
            generator = np.random.default_rng(42)
            indices = []
            for _, rows in self.train.groupby("label"):
                size = max(1, round(len(rows) * percent / 100))
                indices.extend(generator.permutation(rows.index)[:size])
            self.sample = self.train.loc[sorted(indices)]

        # we prepare the features by scaling and imputing missing values and store the results in self.train_features and self.holdout_features for later use
        self.train_features, self.holdout_features = prepare_features(
            self.sample, self.holdout
        )
        return {
            "training_percent": percent,
            "train_rows": len(self.sample),
            "holdout_rows": len(self.holdout),
            "numeric_features": len(TRAINING_FEATURES),
            "method": "Training median imputation and standard scaling",
        }

    def detect_outliers(self) -> dict:
        # return an array of boolean values indicating which rows in the training partition are proposed to be excluded as outliers (marked as True) and store it in self.mask for later use
        self.mask = propose_outliers(self.train_features)
        pd.DataFrame(
            {
                "source_row": self.sample.index,
                "proposed_exclusion": self.mask,
            }
        ).to_csv(self.output / "outlier_proposal.csv", index=False)
        return {
            "method": "Isolation Forest",
            "contamination": 0.01,
            "flagged": int(self.mask.sum()),
            "class_counts": class_counts(self.sample.loc[self.mask, "label"]),
            "file": "outlier_proposal.csv",
        }

    def execute_algorithms(self) -> dict:
        # if user chose to exclude outliers, we keep the valid ones only and store the features and labels of the training partition and the features of the holdout partition in a compressed npz file for later use
        keep = (
            ~self.mask
            if self.exclude_approved
            else np.ones(len(self.sample), dtype=bool)
        )
        features_path = self.output / "model_inputs.npz"
        np.savez_compressed(
            features_path,
            train_features=self.train_features[keep],
            train_labels=self.sample["label"].to_numpy(dtype=int)[keep],
            holdout_features=self.holdout_features,
        )

        # we run the benchmar_model to train and evaluate each model and store the predictions and performance metrics in self.performance for later use
        self.performance = {}
        predictions = {
            "source_row": self.holdout.index,
            "actual_label": self.holdout["label"].to_numpy(dtype=int),
        }
        with ProcessPoolExecutor(
            max_workers=1,
            max_tasks_per_child=1,
            mp_context=get_context("spawn"),
        ) as worker:
            for name in MODELS:
                predictions[name], self.performance[name] = worker.submit(
                    benchmark_model,
                    name,
                    features_path,
                    self.plan["parameters"][name],
                ).result()
        pd.DataFrame(predictions).to_csv(self.output / "predictions.csv", index=False)
        return {
            "training_rows_used": int(keep.sum()),
            "outliers_excluded": int((~keep).sum()),
            "models": self.performance,
            "file": "predictions.csv",
        }

    def evaluate(self) -> dict:
        # call evaluate_predictions to compute the performance metrics for each model and store the results in a JSON file for later use
        predictions = pd.read_csv(self.output / "predictions.csv")
        evaluations = {
            name: evaluate_predictions(predictions["actual_label"], predictions[name])
            for name in MODELS
        }
        results = {
            "positive_label": PHISHING_LABEL,
            "holdout_rows": len(predictions),
            "confusion_matrix_label_order": [1, 0],
            "models": {
                name: evaluations[name] | self.performance[name] for name in MODELS
            },
        }
        write_json(self.output / "results.json", results)
        return results

    def reuse_prepared(self, previous: "StageTools") -> None:
        # Reuse the same prepared partitions and proposed mask in a linked run.
        self.sample = previous.sample
        self.holdout = previous.holdout
        self.train_features = previous.train_features
        self.holdout_features = previous.holdout_features
        self.mask = previous.mask
