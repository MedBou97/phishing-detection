"""Generate prepared arrays and an unapplied training outlier proposal."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from backend.dataset import DEFAULT_SOURCE, ROOT
from backend.tools.dataset import TRAINING_FEATURES, class_counts
from backend.tools.preprocessing import (
    OUTLIER_MAX_SAMPLES,
    OUTLIER_TREES,
    load_partitions,
    prepare_features,
    propose_outliers,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument(
        "--split", type=Path, default=ROOT / "data/runs/phiusiil-seed-42"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/runs/phiusiil-prepared"
    )
    parser.add_argument("--seed", type=int, default=42, help="Isolation Forest seed.")
    parser.add_argument("--contamination", type=float, default=0.01)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("The output directory already exists. Choose a new --output path.")

    try:
        # Resolve the saved row IDs against the original CSV fingerprint.
        train, holdout, provenance = load_partitions(args.csv, args.split)
        train_features, holdout_features = prepare_features(train, holdout)
        proposed = propose_outliers(
            train_features, seed=args.seed, contamination=args.contamination
        )
        # Store a proposal keyed by source row ID for later approval.
        mask = pd.DataFrame({"source_row": train.index, "proposed_exclusion": proposed})
        report = {
            **provenance,
            "features": list(TRAINING_FEATURES),
            "preprocessing": "Training median imputation and standard scaling",
            "train_rows": len(train),
            "holdout_rows": len(holdout),
            "outliers": {
                "method": "IsolationForest",
                "seed": args.seed,
                "contamination": args.contamination,
                "trees": OUTLIER_TREES,
                "max_samples": min(OUTLIER_MAX_SAMPLES, len(train)),
                "proposed_rows": int(proposed.sum()),
                "proposed_class_counts": class_counts(train.loc[proposed, "label"]),
                "applied": False,
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # Publish the arrays, mask and report as one artifact directory.
        with TemporaryDirectory(dir=args.output.parent) as temporary:
            staging = Path(temporary) / "prepared"
            staging.mkdir()
            np.savez_compressed(
                staging / "features.npz",
                train_features=train_features,
                holdout_features=holdout_features,
                train_labels=train["label"].to_numpy(dtype=np.int64),
                holdout_labels=holdout["label"].to_numpy(dtype=np.int64),
                train_source_rows=train.index.to_numpy(dtype=np.int64),
                holdout_source_rows=holdout.index.to_numpy(dtype=np.int64),
            )
            mask.to_csv(staging / "outlier_proposal.csv", index=False)
            (staging / "preparation.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            staging.rename(args.output)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Preparation failed: {error}\n")

    print(f"Prepared {len(train):,} training rows and {len(holdout):,} holdout rows.")
    print(f"Proposed {proposed.sum():,} training exclusions for approval.")
    print(f"Artifacts: {args.output}")


if __name__ == "__main__":
    main()
