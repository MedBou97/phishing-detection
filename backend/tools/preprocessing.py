"""Prepare model inputs and propose training outliers for human review."""

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend.tools.dataset import TRAINING_FEATURES, class_counts, convert_source, read_source

OUTLIER_TREES = 64
OUTLIER_MAX_SAMPLES = 256


def load_partitions(
    source: Path, split_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Resolve saved row IDs against the exact CSV snapshot from Task 2."""

    # load the split inspection report produced by task 2 from the split dir
    report = json.loads((split_dir / "inspection.json").read_text(encoding="utf-8"))
    frame, source_digest = read_source(source)

    # verify that the source CSV and feature allowlist match the saved split and checks the hash for integrity
    if source_digest != report["source_sha256"]:
        raise ValueError("The source CSV fingerprint differs from the saved split.")
    if report["training_features"] != list(TRAINING_FEATURES):
        raise ValueError("The split uses a different feature allowlist.")

    split_bytes = (split_dir / "split.csv").read_bytes()
    assignments = pd.read_csv(BytesIO(split_bytes), dtype={"source_row": "int64"})
    if list(assignments.columns) != ["source_row", "partition"]:
        raise ValueError("Expected source_row and partition columns in split.csv.")
    row_ids = assignments["source_row"]
    if (
        row_ids.duplicated().any()
        or not row_ids.between(0, len(frame) - 1).all()
        or set(assignments["partition"]) != {"train", "holdout"}
    ):
        raise ValueError(
            "The split contains duplicate, out-of-range, or invalid assignments."
        )

    conversion = convert_source(frame)
    if conversion.invalid_training_rows.loc[row_ids].any():
        raise ValueError("Saved assignments contain malformed training features.")
    frame = conversion.frame
    partitions = {}
    for partition in ("train", "holdout"):
        rows = select_partition(frame, assignments, partition)
        if (
            len(rows) != report["split"][f"{partition}_rows"]
            or class_counts(rows["label"])
            != report["split"][f"{partition}_class_counts"]
            or not rows["label"].isin((0, 1)).all()
        ):
            raise ValueError(
                f"The {partition} assignments do not match the saved inspection counts."
            )
        partitions[partition] = rows

    return (
        partitions["train"],
        partitions["holdout"],
        {
            "source_sha256": source_digest,
            "split_sha256": sha256(split_bytes).hexdigest(),
            "split_seed": report["split"]["seed"],
            "positive_label": report["positive_label"],
        },
    )


def select_partition(
    frame: pd.DataFrame, assignments: pd.DataFrame, partition: str
) -> pd.DataFrame:
    """
    takes the original frame, the assignments DataFrame that holds the partition information,
    and the partition name return the rows of the original frame that belong to the specified
    partition (train or holdout)
    """
    ids = assignments.loc[assignments["partition"].eq(partition), "source_row"]
    rows = frame.loc[ids, [*TRAINING_FEATURES, "label"]]
    rows.index.name = "source_row"
    return rows


def prepare_features(
    train: pd.DataFrame, holdout: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Fit median imputation and standard scaling on training features only."""
    # Fill missing values with the median and scale features using StandardScaler. (x - mean) / std
    columns = list(TRAINING_FEATURES)
    preprocessor = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
    )
    train_features = preprocessor.fit_transform(train[columns])
    holdout_features = preprocessor.transform(holdout[columns])
    return train_features, holdout_features


def propose_outliers(
    train_features: np.ndarray,
    *,
    seed: int = 42,
    contamination: float = 0.01,
) -> np.ndarray:
    """Return a boolean proposal aligned with training rows, without filtering."""
    # use the Isolation Forest algorithm to propose outliers for human review.
    # The contamination parameter controls the proportion of outliers in the training data.
    if not 0 < contamination <= 0.5:
        raise ValueError("Contamination must be greater than 0 and at most 0.5.")
    detector = IsolationForest(
        contamination=contamination,
        random_state=seed,
        n_estimators=OUTLIER_TREES,
        max_samples=min(OUTLIER_MAX_SAMPLES, len(train_features)),
    )
    return detector.fit_predict(train_features) == -1
