"""Behavioral tests for live filtering, including equivalence with recorded data."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from imu_kalman import SIGNAL_COLUMNS, apply_filter, load_recording
from imu_stream import StreamingIMUFilter, load_calibration


ROOT = Path(__file__).resolve().parents[1]
FILTER_COLUMNS = [name + "_kf" for name in SIGNAL_COLUMNS]
CALIBRATED_COLUMNS = [name + "_calibrated" for name in SIGNAL_COLUMNS]


def preset():
    return {
        "signal_columns": list(SIGNAL_COLUMNS),
        "gyro_columns": list(SIGNAL_COLUMNS[3:]),
        "measurement_variance": [0.01] * 6,
        "process_noise_density": [0.01] * 6,
        "gyro_bias_dps": [0.4, -0.3, 0.2],
        "nominal_dt_s": 0.01,
        "tau_s": 0.1,
    }


def readings(n=500, seed=31):
    rng = np.random.default_rng(seed)
    return np.tile([0., 0., 9.81, .4, -.3, .2], (n, 1)) + rng.normal(0, .02, (n, 6))


def filtered_values(row):
    return np.array([row[name] for name in FILTER_COLUMNS], dtype=float)


class StreamingBehaviorTests(unittest.TestCase):
    def test_causal_prefix_does_not_depend_on_later_motion(self):
        samples = readings()
        samples[350:, :3] *= -1
        short, full = StreamingIMUFilter(preset()), StreamingIMUFilter(preset())
        first = [filtered_values(short.process(i * .01, sample)) for i, sample in enumerate(samples[:250])]
        second = [filtered_values(full.process(i * .01, sample)) for i, sample in enumerate(samples)]
        np.testing.assert_array_equal(first, second[:250])

    def test_default_preserves_gyro_mean_and_bias_correction_is_explicit(self):
        sample = [0., 0., 9.81, .4, -.3, .2]
        normal = StreamingIMUFilter(preset())
        corrected = StreamingIMUFilter(preset(), apply_gyro_bias=True)
        for i in range(50):
            raw_mode = normal.process(i * .01, sample)
            bias_mode = corrected.process(i * .01, sample)
        np.testing.assert_array_equal(filtered_values(raw_mode), sample)
        np.testing.assert_array_equal(filtered_values(bias_mode), [0., 0., 9.81, 0., 0., 0.])
        np.testing.assert_array_equal([bias_mode[c] for c in SIGNAL_COLUMNS], sample)

    def test_startup_prefix_is_flagged_and_first_valid_gravity_is_retained(self):
        stream = StreamingIMUFilter(preset())
        for i in range(4):
            result = stream.process(i * .01, np.zeros(6))
            self.assertFalse(result["valid_sample"])
            self.assertTrue(result["startup_invalid"])
            self.assertEqual(result["filter_status"], "waiting_for_sensor")
            self.assertTrue(np.isnan(filtered_values(result)).all())
            np.testing.assert_array_equal([result[c] for c in SIGNAL_COLUMNS], np.zeros(6))
        result = stream.process(.04, [0, 0, -9.81, .4, -.3, .2])
        self.assertTrue(result["valid_sample"])
        self.assertFalse(result["startup_invalid"])
        self.assertEqual(result["filter_status"], "initialized")
        self.assertEqual(result["accel_z_mps2_kf"], -9.81)

    def test_later_freefall_remains_real_input(self):
        stream = StreamingIMUFilter(preset())
        stream.process(0., [0., 0., 9.81, 0., 0., 0.])
        for i in range(1, 150):
            result = stream.process(i * .01, np.zeros(6))
            self.assertTrue(result["valid_sample"])
            self.assertFalse(result["startup_invalid"])
            self.assertEqual(result["accel_z_mps2"], 0.)
            self.assertTrue(np.isfinite(filtered_values(result)).all())
        self.assertLess(result["accel_z_mps2_kf"], .001)

    def test_duplicate_time_is_saved_invalid_without_advancing_filter(self):
        stream, reference = StreamingIMUFilter(preset()), StreamingIMUFilter(preset())
        start = [0., 0., 9.81, .4, -.3, .2]
        stream.process(0., start)
        reference.process(0., start)
        duplicate = stream.process(0., [5., 6., 7., 8., 9., 10.])
        self.assertEqual(duplicate["filter_status"], "duplicate_time")
        self.assertFalse(duplicate["valid_sample"])
        self.assertTrue(np.isnan(filtered_values(duplicate)).all())
        self.assertEqual(duplicate["gyro_z_dps"], 10.)
        next_sample = [1., 2., 9.81, .1, .2, .3]
        np.testing.assert_array_equal(filtered_values(stream.process(.01, next_sample)),
                                      filtered_values(reference.process(.01, next_sample)))

    def test_backward_device_time_starts_a_new_recording_segment(self):
        stream = StreamingIMUFilter(preset())
        before = stream.process(10., [0., 0., 9.81, .4, -.3, .2])
        stream.process(10.01, [0., 0., 9.81, .4, -.3, .2])
        after = stream.process(0., [0., 0., -9.81, .1, -.1, .1])
        self.assertEqual(after["segment_id"], before["segment_id"] + 1)
        self.assertTrue(after["filter_reset"])
        self.assertEqual(after["reset_reason"], "backward_time")
        self.assertEqual(after["accel_z_mps2_kf"], -9.81)

    def test_large_gap_does_not_blend_old_orientation_into_new_sample(self):
        stream = StreamingIMUFilter(preset())
        before = stream.process(0., [0., 0., 9.81, .4, -.3, .2])
        stream.process(.01, [0., 0., 9.81, .4, -.3, .2])
        new_sample = [9.81, 0., 0., -.4, .3, -.2]
        after = stream.process(1., new_sample)
        np.testing.assert_array_equal(filtered_values(after), new_sample)
        self.assertEqual(after["segment_id"], before["segment_id"] + 1)
        self.assertTrue(after["filter_reset"])
        self.assertEqual(after["reset_reason"], "time_gap")

    def test_explicit_reset_clears_history(self):
        stream = StreamingIMUFilter(preset())
        before = stream.process(1., [0., 0., 9.81, .4, -.3, .2])
        stream.reset(reason="header")
        after = stream.process(2., [0., 0., -9.81, 0., 0., 0.])
        self.assertEqual(after["segment_id"], before["segment_id"] + 1)
        self.assertEqual(after["reset_reason"], "header")
        self.assertEqual(after["accel_z_mps2_kf"], -9.81)

    def test_invalid_measurement_does_not_poison_filter_state(self):
        cases = [(float("nan"), readings(1)[0]), (float("inf"), readings(1)[0]),
                 (.01, [0., 0., 9.81, float("nan"), 0., 0.]),
                 (.01, [0., 0., 9.81, 0., float("inf"), 0.]), (.01, [0., 0.])]
        for bad_time, bad_sample in cases:
            with self.subTest(time=bad_time, sample=bad_sample):
                stream, reference = StreamingIMUFilter(preset()), StreamingIMUFilter(preset())
                start = [0., 0., 9.81, .4, -.3, .2]
                stream.process(0., start)
                reference.process(0., start)
                with self.assertRaises(ValueError):
                    stream.process(bad_time, bad_sample)
                np.testing.assert_array_equal(filtered_values(stream.process(.02, start)),
                                              filtered_values(reference.process(.02, start)))

    def test_real_impulse_is_preserved_and_annotated_not_clipped(self):
        stream = StreamingIMUFilter(preset())
        for i in range(50):
            stream.process(i * .01, [0., 0., 9.81, 0., 0., 0.])
        impulse = stream.process(.5, [40., 0., 9.81, 0., 0., 0.])
        self.assertEqual(impulse["accel_x_mps2"], 40.)
        self.assertTrue(impulse["disturbance_flag"])
        self.assertTrue(impulse["valid_sample"])
        self.assertGreater(impulse["accel_x_mps2_kf"], 0.)

    def test_malformed_calibration_is_rejected_before_streaming(self):
        cases = []
        for field, value in [("signal_columns", list(reversed(SIGNAL_COLUMNS))),
                             ("measurement_variance", [0.] * 6),
                             ("measurement_variance", [float("nan")] * 6),
                             ("measurement_variance", [1.] * 5),
                             ("process_noise_density", [-1.] * 6),
                             ("process_noise_density", [float("inf")] * 6),
                             ("gyro_bias_dps", [0., 0.]),
                             ("gyro_bias_dps", [float("nan")] * 3),
                             ("nominal_dt_s", 0.), ("tau_s", -1.)]:
            broken = deepcopy(preset())
            broken[field] = value
            cases.append((field, broken))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calibration.json"
            for field, broken in cases:
                with self.subTest(field=field, value=broken[field]):
                    path.write_text(json.dumps(broken), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_calibration(path)
                    with self.assertRaises(ValueError):
                        StreamingIMUFilter(broken)

    def test_explicit_bias_stream_matches_offline_on_both_source_recordings(self):
        calibration = load_calibration(ROOT / "analysis/results/calibration.json")
        files = [ROOT / "IMU Readings/Standing still readings.csv",
                 ROOT / "IMU Readings/Flat upside down_180degrees_60 seconds read.csv"]
        for path in files:
            with self.subTest(recording=path.name):
                frame, _ = load_recording(path)
                offline = apply_filter(frame, calibration)
                stream = StreamingIMUFilter(calibration, apply_gyro_bias=True)
                actual = [stream.process(t, values) for t, values in zip(
                    frame.time_s.to_numpy(), frame[list(SIGNAL_COLUMNS)].to_numpy())]
                for columns in [FILTER_COLUMNS, CALIBRATED_COLUMNS]:
                    actual_values = np.array([[r[c] for c in columns] for r in actual])
                    np.testing.assert_allclose(actual_values, offline[columns].to_numpy(),
                                               rtol=0., atol=0., equal_nan=True)
                np.testing.assert_array_equal([r["valid_sample"] for r in actual], offline.valid_sample)
                np.testing.assert_array_equal([r["disturbance_flag"] for r in actual], offline.disturbance_flag)


if __name__ == "__main__":
    unittest.main(verbosity=2)
