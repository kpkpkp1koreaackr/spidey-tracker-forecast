import unittest

import numpy as np
import pandas as pd
import torch

from run_context_experiments import past_sighting_context, route_districts, routed_outputs
from run_experiments import (
    CATEGORIES, ResidualMLP, exact_history_hours, gated_measurement, past_crime_counts,
    verification_inputs,
)
from run_followup import LOOKBACKS, false_alarm_threshold, history_inputs


class ExperimentPreprocessingTest(unittest.TestCase):
    def test_sighting_context_excludes_same_time_future_and_unnearby_points(self):
        frame = pd.DataFrame({
            "timestamp": pd.to_datetime([
                "2026-01-01 11:58", "2026-01-01 11:59", "2026-01-01 12:00",
                "2026-01-01 12:00", "2026-01-01 12:01",
            ], utc=True),
            "district": ["a", "a", "a", "a", "a"],
            "latitude": [40.7, 40.9, 40.7, 40.7, 40.7],
            "longitude": -74.0,
            "report_source": ["app", "web", "app", "web", "web"],
        })
        context = past_sighting_context(frame)
        np.testing.assert_array_equal(context[2], [2, 2, 1, 1, 1])
        np.testing.assert_array_equal(context[2], context[3])
        np.testing.assert_array_equal(context[2], past_sighting_context(frame.iloc[:3])[2])

    def test_district_join_disambiguates_equal_timestamps_with_coordinates(self):
        times = pd.to_datetime(["2026-01-01 12:00"] * 2, utc=True)
        sightings = pd.DataFrame({"timestamp": times.astype(str), "is_verified": 1,
                                 "latitude": [40.9, 40.7], "longitude": -74.0,
                                 "district": ["north", "south"]})
        targets = np.array([[40.7, -74.0], [40.9, -74.0]])
        labels = route_districts(pd.DataFrame({"target_timestamp": times}), targets, sightings)
        np.testing.assert_array_equal(labels, ["south", "north"])

    def test_routing_anchors_candidate_offsets_and_selects_top_class(self):
        prediction = torch.tensor([[0.0, 2.0, 0.0, 0.0, 2.0, 3.0]])
        _, _, soft, top1 = routed_outputs(prediction, torch.tensor([[10.0, 20.0]]), None)
        torch.testing.assert_close(top1, torch.tensor([[12.0, 23.0]]))
        self.assertTrue(10.0 < soft[0, 0] < 12.0)

    def test_long_history_features_ignore_future_coordinates_and_timestamps(self):
        length = max(LOOKBACKS)
        values = np.column_stack([np.arange(length + 2), np.zeros(length + 2)])
        times = np.arange(length + 2, dtype=np.int64) * (60 * 10**9)
        expected = history_inputs(values, times, length, True)
        values[length:] = 1000
        times[length:] += 900 * 10**9
        row = length - 5
        np.testing.assert_array_equal(history_inputs(values, times, length, True)[row], expected[row])
        np.testing.assert_array_equal(expected[row, -1, :2], [0, 0])

    def test_validation_alert_cutoff_respects_false_positive_limit_with_ties(self):
        verified = np.array([0.2] * 17 + [0.6] * 3)
        threshold = false_alarm_threshold(verified)
        self.assertEqual(threshold, 0.6)
        self.assertLessEqual((verified > threshold).mean(), 0.05)

    def test_auxiliary_head_keeps_the_same_initial_binary_predictor(self):
        torch.manual_seed(42)
        binary = ResidualMLP(4).eval()
        torch.manual_seed(42)
        auxiliary = ResidualMLP(4, auxiliary_classes=7).eval()
        features = torch.ones(2, 4)
        self.assertEqual(auxiliary(features).shape, (2, 8))
        torch.testing.assert_close(binary(features), auxiliary(features)[:, :1])

    def test_exact_history_excludes_the_target_time(self):
        times = pd.date_range("2026-01-01", periods=7, freq="min", tz="UTC")
        coords = np.column_stack([np.arange(7, dtype=float), np.zeros(7)])
        histories = np.stack([coords[:5], coords[1:6]])
        targets = coords[5:]

        def hours(public_times):
            sightings = pd.DataFrame({
                "timestamp": public_times.astype(str), "latitude": coords[:, 0],
                "longitude": coords[:, 1], "is_verified": 1,
            })
            frame = pd.DataFrame({"target_timestamp": public_times[5:]})
            return exact_history_hours(frame, histories, targets, sightings)

        changed = times.where(times != times[-1], times[-1] + pd.Timedelta(hours=4))
        np.testing.assert_allclose(hours(times), hours(changed))
        np.testing.assert_allclose(hours(times)[0], np.arange(4, -1, -1) / 60)

    def test_equal_time_positions_can_appear_in_either_order(self):
        times = pd.date_range("2026-01-01", periods=6, freq="min", tz="UTC")
        times = times.where(times != times[1], times[0])
        coords = np.column_stack([np.arange(6, dtype=float), np.zeros(6)])
        sightings = pd.DataFrame({
            "timestamp": times.astype(str), "latitude": coords[:, 0],
            "longitude": coords[:, 1], "is_verified": 1,
        })
        reordered = coords[[1, 0, 2, 3, 4]]
        frame = pd.DataFrame({"target_timestamp": times[5:]})
        hours = exact_history_hours(frame, reordered[None], coords[5:], sightings)
        self.assertEqual(hours[0, 0], hours[0, 1])

    def test_observed_zero_and_not_applicable_keep_distinct_inputs(self):
        values = np.array([0.0, np.nan, 9.0])
        features = gated_measurement(values, np.array([0, 1, 2]), np.log1p)
        np.testing.assert_array_equal(features[:, 1], [1, 0, 1])
        np.testing.assert_array_equal(features[1], [0, 0])
        self.assertTrue(np.isfinite(features).all())

    def test_quality_is_ignored_when_there_is_no_photo(self):
        frame = pd.DataFrame({
            **{column: ['example'] * 3 for column in CATEGORIES},
            'timestamp': pd.date_range('2026-01-01', periods=3, freq='min', tz='UTC'),
            'photo_evidence': [True, False, True], 'video_evidence': False,
            'audio_evidence': False, 'mean_photo_quality': [0.8, np.nan, 0.2],
            'latitude': 40.7, 'longitude': -74.0, 'unique_source_count': 1,
            'visibility_m': 100, 'crowd_density_score': 0.3, 'location_spread_m': 0,
            'estimated_speed_kmh': [1, 2, 3], 'estimated_altitude_m': [2, 3, 4],
        })
        train = np.arange(len(frame))
        expected = verification_inputs(frame, train)['motion_log_photo']
        frame.loc[1, 'mean_photo_quality'] = 0.99
        np.testing.assert_array_equal(verification_inputs(frame, train)['motion_log_photo'], expected)

    def test_future_crimes_leave_history_features_unchanged(self):
        sightings = pd.DataFrame({
            "timestamp": pd.to_datetime(["2026-01-01 12:00"], utc=True),
            "latitude": [40.7], "longitude": [-74.0],
        })
        crimes = pd.DataFrame({
            "timestamp": ["2026-01-01 09:00", "2026-01-01 11:35", "2026-01-01 12:15"],
            "latitude": [40.7] * 3, "longitude": [-74.0] * 3,
        })
        expected = np.array([[np.log(2), 1]])
        np.testing.assert_allclose(past_crime_counts(sightings, crimes), expected)
        np.testing.assert_allclose(past_crime_counts(sightings, crimes.iloc[:2]), expected)


if __name__ == "__main__":
    unittest.main()
