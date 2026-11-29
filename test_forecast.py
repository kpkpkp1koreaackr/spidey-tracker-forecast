import unittest

import numpy as np
import pandas as pd

from forecast import HISTORY_LENGTH, chronological_split, errors_km, observation_features


class ForecastTest(unittest.TestCase):
    def test_history_features_cancel_target_time(self):
        points = np.tile([40.7, -74.0], (2, HISTORY_LENGTH, 1))
        gaps = np.array([[1.1, 0.9, 0.5, 0.3, 0.1], [0.9, 0.8, 0.6, 0.5, 0.3]])
        shifted_gaps = gaps + np.array([[0.4], [1.2]])

        features = observation_features(points, gaps)
        np.testing.assert_allclose(features, observation_features(points, shifted_gaps))
        np.testing.assert_array_equal(features[:, -1, 2], [0, 0])
        np.testing.assert_allclose(features[0, :, 2], [1.0, 0.8, 0.4, 0.2, 0.0])

    def test_split_keeps_equal_timestamps_together_and_purges_shared_events(self):
        timestamps = pd.Series(pd.date_range("2025-01-01", periods=110, freq="min", tz="UTC"))
        timestamps.iloc[72] = timestamps.iloc[71]
        split = chronological_split(pd.DataFrame({
            "target_timestamp": timestamps,
            "split": ["train"] * 90 + ["test"] * 20,
        }))

        self.assertEqual(split["train"][-1], 70)
        self.assertEqual(split["validation"][0], 76)
        self.assertEqual(split["test"][0], 95)
        for earlier, later in (("train", "validation"), ("validation", "test")):
            self.assertLess(split[earlier][-1] + HISTORY_LENGTH, split[later][0])

    def test_haversine_distance_returns_kilometers(self):
        actual = np.array([[0, 0], [0, 0]])
        predicted = np.array([[0, 0], [1, 0]])
        np.testing.assert_allclose(errors_km(actual, predicted), [0, 111.194927], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
