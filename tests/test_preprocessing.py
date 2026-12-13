"""Check that holdout values cannot influence fitting or outlier proposals."""

import unittest

import numpy as np
import pandas as pd

from backend.tools.dataset import TRAINING_FEATURES
from backend.tools.preprocessing import prepare_features, propose_outliers


class PreprocessingTests(unittest.TestCase):
    def test_imputation_and_scaling_use_only_training_values(self):
        train = pd.DataFrame({name: [1.0, 3.0, np.nan] for name in TRAINING_FEATURES})
        holdout = pd.DataFrame({name: [100.0, np.nan] for name in TRAINING_FEATURES})
        train_before = train.copy()
        holdout_before = holdout.copy()
        train_features, holdout_features = prepare_features(train, holdout)
        scale = np.sqrt(2 / 3)
        np.testing.assert_allclose(train_features[:, 0], [-1 / scale, 1 / scale, 0])
        np.testing.assert_allclose(holdout_features[:, 0], [98 / scale, 0])
        different_holdout = holdout * 100
        repeated_train_features, _ = prepare_features(train, different_holdout)
        np.testing.assert_array_equal(train_features, repeated_train_features)
        pd.testing.assert_frame_equal(train, train_before)
        pd.testing.assert_frame_equal(holdout, holdout_before)

    def test_mask_is_reproducible_and_leaves_training_rows_intact(self):
        # A clearly separated point makes the detector check reproducible.
        regular = np.linspace(0, 1, 99)
        train = np.append(regular, 100).reshape(-1, 1)
        original = train.copy()
        mask = propose_outliers(train, seed=42, contamination=0.05)
        self.assertEqual(mask.shape, (100,))
        self.assertEqual(mask.dtype, np.dtype(bool))
        self.assertTrue(mask[-1])
        np.testing.assert_array_equal(
            mask, propose_outliers(train, seed=42, contamination=0.05)
        )
        np.testing.assert_array_equal(train, original)


if __name__ == "__main__":
    unittest.main()
