"""Verify the three classifiers and the phishing-positive metric convention."""

import unittest

import numpy as np

from backend.tools.model_comparison import MODELS, evaluate_predictions, fit_and_predict


class ModelComparisonTests(unittest.TestCase):
    def test_scores_phishing_as_positive(self):
        # This fixture has unequal class recalls, so reversing the positive label fails the test.
        actual = np.array([0, 0, 0, 1, 1])
        predicted = np.array([0, 1, 1, 0, 1])
        result = evaluate_predictions(actual, predicted)
        self.assertEqual(result["confusion_matrix"], [[1, 1], [2, 1]])
        self.assertAlmostEqual(result["accuracy"], 2 / 5)
        self.assertAlmostEqual(result["precision"], 1 / 2)
        self.assertAlmostEqual(result["recall"], 1 / 3)
        self.assertAlmostEqual(result["f1"], 2 / 5)

    def test_all_classifiers_fit_and_predict(self):
        train_features = np.array([[-4], [-3], [-2], [2], [3], [4]])
        train_labels = np.array([0, 0, 0, 1, 1, 1])
        holdout_features = np.array([[-2.5], [2.5]])
        for name in MODELS:
            with self.subTest(model=name):
                predicted, report = fit_and_predict(
                    name, train_features, train_labels, holdout_features
                )
                np.testing.assert_array_equal(predicted, [0, 1])
                self.assertGreater(report["fit_seconds"], 0)
                self.assertGreater(report["predict_seconds"], 0)
