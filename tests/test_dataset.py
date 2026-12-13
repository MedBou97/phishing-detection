"""Verify schema validation, filtering, and group isolation on synthetic data."""

import csv
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.tools.dataset import (
    EXCLUDED_SCORES,
    NUMERIC_FIELDS,
    TEXT_FIELDS,
    inspect_and_split,
    normalized_hostname,
)


class DatasetTests(unittest.TestCase):
    def test_filters_and_reproduces_hostname_holdout(self):
        urls = [
            f"https://{'www.' if variant else ''}host{index}.example/{variant}"
            for index in range(12)
            for variant in range(2)
        ]
        # Include distinct hosts for both classes and targeted malformed rows below.
        rows = [
            {
                **dict.fromkeys(TEXT_FIELDS, ""),
                **dict.fromkeys(NUMERIC_FIELDS, "1"),
                "URL": url,
                "label": str(index // 2 % 2),
            }
            for index, url in enumerate(urls)
        ]
        rows.extend(
            [
                dict(rows[0]),
                dict(rows[0], URL="bad-url"),
                dict(rows[0], URL="https://invalid-label.example", label="2"),
                dict(rows[0], URL="https://invalid-number.example", URLLength="broken"),
                dict(rows[0], URL="https://conflict.example", label="0"),
                dict(rows[0], URL="https://conflict.example", label="1"),
            ]
        )
        rows[1]["URLLength"] = ""
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.csv"
            with path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=TEXT_FIELDS + NUMERIC_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            original = path.read_bytes()
            assignments, report = inspect_and_split(path, seed=42)
            repeated, _ = inspect_and_split(path, seed=42)
            self.assertEqual(path.read_bytes(), original)
        self.assertEqual(report["source_sha256"], sha256(original).hexdigest())
        self.assertTrue(assignments.equals(repeated))
        self.assertEqual(
            report["excluded_rows"],
            {
                "invalid": 3,
                "conflicting_url_labels": 2,
                "duplicate_url": 1,
            },
        )
        self.assertEqual(report["missing_training_values_in_source"]["URLLength"], 1)
        self.assertEqual(report["positive_label"], 0)
        self.assertTrue(set(report["training_features"]).isdisjoint(EXCLUDED_SCORES))
        self.assertEqual(set(assignments["source_row"]), set(range(len(urls))))
        groups = {}
        for row in assignments.itertuples(index=False):
            hostname = normalized_hostname(urls[row.source_row])
            self.assertEqual(groups.setdefault(hostname, row.partition), row.partition)

    def test_rejects_wrong_schema(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "wrong.csv"
            path.write_text("label,other\n0,1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "PhiUSIIL schema mismatch"):
                inspect_and_split(path)


if __name__ == "__main__":
    unittest.main()
