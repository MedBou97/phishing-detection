"""Write a local PhiUSIIL dataset inspection report and fixed holdout manifest."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.tools.dataset import inspect_and_split

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data" / "raw" / "PhiUSIIL_Phishing_URL_Dataset.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, help="New directory for the inspection artifacts."
    )
    args = parser.parse_args()
    output = args.output or ROOT / "data" / "runs" / f"phiusiil-seed-{args.seed}"
    if output.exists() or output.is_symlink():
        parser.error("The output directory already exists. Choose a new --output path.")

    try:
        # The report fingerprints the CSV that the row assignments refer to.
        assignments, summary = inspect_and_split(args.csv, args.seed)
        output.parent.mkdir(parents=True, exist_ok=True)
        # Publish the split and its inspection report together.
        with TemporaryDirectory(dir=output.parent) as temporary:
            staging = Path(temporary) / "dataset"
            staging.mkdir()
            assignments.to_csv(staging / "split.csv", index=False)
            (staging / "inspection.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8"
            )
            staging.rename(output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Dataset inspection failed: {error}\n")
    print(f"Inspected {summary['source_rows']:,} source rows.")
    print(f"Training rows: {summary['split']['train_rows']:,}")
    print(f"Holdout rows: {summary['split']['holdout_rows']:,}")
    print(f"Artifacts: {output}")


if __name__ == "__main__":
    main()
