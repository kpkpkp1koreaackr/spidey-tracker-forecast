import unittest

import numpy as np
import pandas as pd
import torch

from runfile_2 import (
    CONTEXT_LENGTH, MINUTE, TrackGRU, local_history, route_splits,
    track_features, track_indices, verification_folds,
)


class PipelineChronologyTest(unittest.TestCase):
    def test_local_history_excludes_ties_and_future(self):
        frame = pd.DataFrame({
            "timestamp": pd.to_datetime(["2026-01-01 00:00", "2026-01-01 00:01",
                                         "2026-01-01 00:01", "2026-01-01 00:02"], utc=True),
            "latitude": [40.7] * 4, "longitude": [-74.0] * 4, "district": ["a"] * 4,
        })
        history = local_history(frame)
        self.assertEqual(history.shape, (4, CONTEXT_LENGTH))
        np.testing.assert_array_equal(history[1, -2:], [-1, 0])
        np.testing.assert_array_equal(history[1], history[2])
        np.testing.assert_array_equal(history[1], local_history(frame.iloc[:2])[1])

    def test_track_includes_current_record_without_admitting_tied_records(self):
        times = MINUTE * np.array([0, 1, 1, 2])
        indices = track_indices(times, np.ones(4, dtype=bool), 3)
        np.testing.assert_array_equal(indices[2], [-1, 0, 2])
        no_accept = track_indices(times, np.zeros(4, dtype=bool), 3)
        np.testing.assert_array_equal(no_accept, -np.ones((4, 3), dtype=int))

    def test_missing_tokens_do_not_copy_real_features(self):
        indices = np.array([[-1, 0], [0, 1]])
        points = np.array([[1, 3], [2, 5]])
        features = track_features(indices, points, np.array([0, MINUTE]), np.array([.6, .8]))
        np.testing.assert_array_equal(features[0, 0], np.zeros(7))

    def test_no_probability_control_ignores_probability_channel(self):
        x = torch.ones(2, 10, 7)
        model = TrackGRU(False, 0).eval()
        expected = model(x)
        x[:, :, 3] = .01
        torch.testing.assert_close(model(x), expected)

    def test_route_labels_are_strictly_future_and_inside_each_partition(self):
        times = np.arange(60, dtype=np.int64) * 60 * MINUTE
        verified = np.arange(60) % 4 == 0
        folds = verification_folds(times, 42)
        split = {"train": np.arange(42), "validation": np.arange(42, 51),
                 "test": np.arange(51, 60)}
        labels, cases = route_splits(times, verified, folds, split, np.arange(60) >= 10)
        for (_, groups), source in zip(cases, [*folds, split], strict=True):
            for name, ids in groups.items():
                self.assertTrue(np.all(times[labels[ids]] > times[ids]))
                self.assertTrue(np.all(labels[ids] <= source[name][-1]))
        self.assertLessEqual(labels[cases[-1][1]["validation"]].max(), 50)


if __name__ == "__main__":
    unittest.main()
