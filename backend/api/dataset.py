"""Read-only dataset views for the local Dataset Manager."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from backend.tools.dataset import (
    NUMERIC_FIELDS,
    TRAINING_FEATURES,
    class_counts,
    read_source,
)

SAMPLE_COLUMNS = ["URL", "Domain", "URLLength", "IsHTTPS", "label"]


# Modification time and size invalidate the cached table when the source changes.
@lru_cache(maxsize=1)
def _load(path: Path, modified_ns: int, size: int) -> tuple[pd.DataFrame, str]:
    return read_source(path)


class DatasetView:
    def __init__(self, source: Path):
        self.source = source

    def load(self) -> tuple[pd.DataFrame, str]:
        stat = self.source.stat()
        return _load(self.source, stat.st_mtime_ns, stat.st_size)

    def summary(self) -> dict:
        frame, digest = self.load()
        labels = pd.to_numeric(frame["label"], errors="coerce")
        return {
            "name": self.source.name,
            "rows": len(frame),
            "feature_count": len(frame.columns) - 2,
            "class_counts": class_counts(labels),
            "source_sha256": digest,
            "numeric_features": [name for name in NUMERIC_FIELDS if name != "label"],
            "training_features": list(TRAINING_FEATURES),
        }

    def samples(self, label: int | None, offset: int, limit: int) -> dict:
        frame, _ = self.load()
        if label is not None:
            frame = frame.loc[pd.to_numeric(frame["label"], errors="coerce").eq(label)]
        # Filter first so offsets and totals refer to the selected class.
        rows = frame.iloc[offset : offset + limit][SAMPLE_COLUMNS].copy()
        rows.insert(0, "source_row", rows.index)
        return {"total": len(frame), "offset": offset, "rows": rows.to_dict("records")}

    def distribution(self, feature: str, bins: int) -> dict:
        frame, _ = self.load()
        values = pd.to_numeric(frame[feature], errors="coerce").to_numpy(dtype=float)
        # Exclude missing and infinite inputs before computing histogram edges.
        finite_values = values[np.isfinite(values)]
        counts, edges = np.histogram(finite_values, bins=bins)
        return {
            "feature": feature,
            "missing": len(values) - len(finite_values),
            "bins": [
                {"start": start, "end": end, "count": int(count)}
                for start, end, count in zip(edges[:-1], edges[1:], counts)
            ],
        }
