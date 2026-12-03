"""Behavioral checks for IMU filtering; run with Python's standard unittest.

These use independent synthetic signals so the expected physical behavior is
known. They do not treat lower variance on the real recordings as ground truth.
"""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import imu_kalman as imu


def recording(n=1000, dt=0.01, gravity=9.81, noise=0.0, seed=123):
    """Stationary readings with a known gyro bias, in the documented units."""
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float) * dt
    values = np.tile([0.0, 0.0, gravity, 0.4, -0.3, 0.2], (n, 1))
    values += rng.normal(0.0, noise, size=values.shape)
    frame = pd.DataFrame(values, columns=imu.SIGNAL_COLUMNS)
    frame.insert(0, "time_s", t)
    frame.insert(0, "pc_time", "2026-11-14T21:04:41.122")
    return frame


class KalmanBehaviorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Freeze calibration independently of all later evaluation signals.
        cls.training = recording(n=12001, noise=0.05, seed=19)
        cls.calibration = imu.calibrate(cls.training, start=10, end=110, tau_s=0.10)

    def load_csv(self, frame):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recording.csv"
            frame.to_csv(path, index=False)
            return imu.load_recording(path)

    def test_causal_prefix_is_unchanged_by_future_samples(self):
        frame = recording(n=1400, noise=0.05, seed=41)
        frame.loc[800:, imu.ACCEL_COLUMNS[0]] += 3.0
        prefix = imu.apply_filter(frame.iloc[:650].copy(), self.calibration)
        full = imu.apply_filter(frame, self.calibration)
        for column in imu.SIGNAL_COLUMNS:
            np.testing.assert_array_equal(
                prefix[column + "_kf"].to_numpy(),
                full[column + "_kf"].to_numpy()[:650],
            )

    def test_recordings_reset_state_and_accept_upside_down_initial_pose(self):
        upside_down = recording(n=400, gravity=-9.81)
        first = imu.apply_filter(upside_down, self.calibration)
        imu.apply_filter(recording(n=400, gravity=9.81), self.calibration)
        second = imu.apply_filter(upside_down, self.calibration)
        np.testing.assert_array_equal(
            first[imu.ACCEL_COLUMNS[2] + "_kf"],
            second[imu.ACCEL_COLUMNS[2] + "_kf"],
        )
        self.assertAlmostEqual(first[imu.ACCEL_COLUMNS[2] + "_kf"].iloc[0], -9.81)

    def test_startup_zeros_are_retained_but_have_no_filter_estimate(self):
        frame = recording(n=300)
        frame.loc[:7, list(imu.SIGNAL_COLUMNS)] = 0.0
        loaded, _ = self.load_csv(frame)
        self.assertEqual(len(loaded), len(frame))
        self.assertTrue(loaded["startup_invalid"].iloc[:8].all())
        self.assertFalse(loaded["startup_invalid"].iloc[8:].any())
        output = imu.apply_filter(loaded, self.calibration)
        self.assertTrue(output[imu.ACCEL_COLUMNS[2] + "_kf"].iloc[:8].isna().all())
        self.assertAlmostEqual(output[imu.ACCEL_COLUMNS[2] + "_kf"].iloc[8], 9.81)
        np.testing.assert_array_equal(output[imu.ACCEL_COLUMNS[2]], frame[imu.ACCEL_COLUMNS[2]])

    def test_later_freefall_is_valid_data_not_misclassified_as_startup(self):
        frame = recording(n=500)
        # A genuine near-zero specific-force interval after initialization.
        frame.loc[200:259, list(imu.SIGNAL_COLUMNS)] = 0.0
        loaded, _ = self.load_csv(frame)
        self.assertTrue(loaded["valid_sample"].iloc[200:260].all())
        self.assertFalse(loaded["startup_invalid"].iloc[200:260].any())
        output = imu.apply_filter(loaded, self.calibration)
        self.assertTrue(np.isfinite(output[imu.ACCEL_COLUMNS[2] + "_kf"].iloc[200:260]).all())
        self.assertLess(output[imu.ACCEL_COLUMNS[2] + "_kf"].iloc[259], 0.2)
        self.assertEqual(output[imu.ACCEL_COLUMNS[2]].iloc[230], 0.0)

    def test_stationary_holdout_reduces_noise_without_removing_gravity(self):
        frame = recording(n=6000, noise=0.05, seed=77)
        output = imu.apply_filter(frame, self.calibration).iloc[100:]
        for column in imu.SIGNAL_COLUMNS:
            self.assertLess(output[column + "_kf"].std(), 0.5 * output[column].std())
        self.assertAlmostEqual(output[imu.ACCEL_COLUMNS[2] + "_kf"].mean(), 9.81, delta=0.01)
        for column in imu.GYRO_COLUMNS:
            self.assertAlmostEqual(output[column + "_kf"].mean(), 0.0, delta=0.01)

    def test_accelerometer_calibration_preserves_specific_force(self):
        frame = recording(n=500, noise=0.05, seed=3)
        output = imu.apply_filter(frame, self.calibration)
        for column in imu.ACCEL_COLUMNS:
            np.testing.assert_array_equal(output[column + "_calibrated"], frame[column])

    def test_step_is_causal_attenuated_then_tracks_with_finite_lag(self):
        frame = recording(n=500)
        column = imu.ACCEL_COLUMNS[0]
        frame.loc[200:, column] = 2.0
        output = imu.apply_filter(frame, self.calibration)[column + "_kf"].to_numpy()
        self.assertLess(np.max(np.abs(output[:200])), 1e-10)
        self.assertGreater(output[200], 0.0)
        self.assertLess(output[200], 0.5)
        crossing = np.flatnonzero(output >= 1.8)[0]
        lag_s = frame.time_s.iloc[crossing] - frame.time_s.iloc[200]
        self.assertGreater(lag_s, 0.10)
        self.assertLess(lag_s, 0.40)
        self.assertAlmostEqual(output[-1], 2.0, delta=0.001)

    def test_irregular_positive_dt_produces_finite_bounded_response(self):
        frame = recording(n=500)
        intervals = np.tile([0.005, 0.015], 250)[:499]
        frame["time_s"] = np.r_[0.0, np.cumsum(intervals)]
        frame.loc[200:, imu.ACCEL_COLUMNS[0]] = 2.0
        result = imu.apply_filter(frame, self.calibration)[imu.ACCEL_COLUMNS[0] + "_kf"]
        self.assertTrue(np.isfinite(result).all())
        self.assertGreaterEqual(result.min(), 0.0)
        self.assertLessEqual(result.max(), 2.0)
        self.assertGreater(result.iloc[-1], 1.99)

    def test_duplicate_or_backward_timestamps_are_rejected(self):
        for bad_time in [0.49, 0.48]:
            with self.subTest(time=bad_time):
                frame = recording(n=100)
                frame.loc[50, "time_s"] = bad_time
                with self.assertRaises(ValueError):
                    self.load_csv(frame)
                with self.assertRaises(ValueError):
                    imu.apply_filter(frame, self.calibration)

    def test_nonfinite_measurements_are_rejected(self):
        for value in [np.nan, np.inf, -np.inf]:
            with self.subTest(value=value):
                frame = recording(n=100)
                frame.loc[50, imu.GYRO_COLUMNS[0]] = value
                with self.assertRaises(ValueError):
                    self.load_csv(frame)
                with self.assertRaises(ValueError):
                    imu.apply_filter(frame, self.calibration)

    def test_missing_sensor_column_is_rejected(self):
        frame = recording(n=100).drop(columns=[imu.GYRO_COLUMNS[2]])
        with self.assertRaises(ValueError):
            self.load_csv(frame)

    def test_gravity_vector_comparison_handles_antipodal_and_scaled_vectors(self):
        self.assertAlmostEqual(imu.gravity_angle_deg([0, 0, 9.81], [0, 0, -9.7]), 180.0)
        self.assertAlmostEqual(imu.gravity_angle_deg([1, 2, 3], [2, 4, 6]), 0.0, delta=1e-5)
        self.assertAlmostEqual(imu.gravity_angle_deg([1, 0, 0], [0, 1, 0]), 90.0)

    def test_white_noise_allan_deviation_has_expected_half_power_slope(self):
        rng = np.random.default_rng(84)
        n = 65536
        sigma = 0.4
        t = np.arange(n) * 0.01
        signals = pd.DataFrame({"white": rng.normal(0, sigma, n)})
        result = imu.overlapping_allan(t, signals)
        selected = result[(result["tau_s"] >= 0.01) & (result["tau_s"] <= 1.0)]
        slope = np.polyfit(np.log(selected["tau_s"]), np.log(selected["white"]), 1)[0]
        self.assertAlmostEqual(slope, -0.5, delta=0.08)
        self.assertAlmostEqual(result["white"].iloc[0], sigma, delta=0.04)

    def test_allan_rejects_nonuniform_sampling(self):
        t = np.cumsum(np.tile([0.005, 0.015], 500))
        signals = pd.DataFrame({"white": np.random.default_rng(9).normal(size=1000)})
        with self.assertRaises(ValueError):
            imu.overlapping_allan(t, signals)


if __name__ == "__main__":
    unittest.main(verbosity=2)
