"""Stateful IMU signal filtering shared by the serial reader and CSV replay.

This wrapper uses the same scalar Kalman recurrence as the offline analysis.
The default smooths readings without transferring the old recording's gyro
bias to a new session. Bias subtraction is an explicit opt-in. It estimates
sensor signals, not orientation or position, and never clips real disturbances.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import json
import math
from pathlib import Path

try:  # Works both as analysis.imu_stream and from scripts inside analysis/.
    from .imu_kalman import GYRO_COLUMNS, SIGNAL_COLUMNS, ScalarKalmanFilter
except ImportError:
    from imu_kalman import GYRO_COLUMNS, SIGNAL_COLUMNS, ScalarKalmanFilter


def _vector(value, size: int, name: str) -> list[float]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must contain {size} finite numbers.")
    try:
        items = list(value)
        if len(items) != size or any(isinstance(v, bool) for v in items):
            raise ValueError
        result = [float(v) for v in items]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain {size} finite numbers.") from exc
    if not all(math.isfinite(v) for v in result):
        raise ValueError(f"{name} must contain {size} finite numbers.")
    return result


def _positive(value, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite and positive.") from exc
    if isinstance(value, bool) or not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be finite and positive.")
    return number


def validate_calibration(calibration: Mapping) -> dict:
    """Validate and copy frozen parameters before a stream is started.

    Array order is part of the contract; accepting reordered parameters would
    silently apply one channel's noise model to a different measurement.
    """
    if not isinstance(calibration, Mapping):
        raise ValueError("Calibration must be a JSON object / mapping.")
    result = deepcopy(dict(calibration))
    if result.get("signal_columns") != list(SIGNAL_COLUMNS):
        raise ValueError(f"signal_columns must be exactly {list(SIGNAL_COLUMNS)}.")
    if "gyro_columns" in result and result["gyro_columns"] != list(GYRO_COLUMNS):
        raise ValueError(f"gyro_columns must be exactly {list(GYRO_COLUMNS)}.")
    for key, size in (("measurement_variance", 6), ("process_noise_density", 6),
                      ("gyro_bias_dps", 3)):
        result[key] = _vector(result.get(key), size, key)
    if any(v <= 0 for v in result["measurement_variance"]):
        raise ValueError("measurement_variance requires R > 0 on every axis.")
    if any(v < 0 for v in result["process_noise_density"]):
        raise ValueError("process_noise_density requires q >= 0 on every axis.")
    result["nominal_dt_s"] = _positive(result.get("nominal_dt_s"), "nominal_dt_s")
    if "tau_s" in result:
        result["tau_s"] = _positive(result["tau_s"], "tau_s")
    return result


def load_calibration(path: str | Path) -> dict:
    """Load a saved parameter file, rejecting invalid or ambiguous settings."""
    with Path(path).open(encoding="utf-8") as handle:
        return validate_calibration(json.load(handle))


class StreamingIMUFilter:
    """Process each six-channel reading once, using device time in seconds.

    Segment 0 is the initial stream. ``reset()`` starts the next segment; the
    caller should use it at a new device header or reconnect. Backwards device
    time and a gap larger than ``gap_reset_s`` also start new segments. No
    estimate crosses those boundaries. ``filter_reset`` and ``reset_reason``
    annotate the first emitted row after each reset, including startup rows.

    Initial near-zero acceleration is treated as sensor startup until |a| >=
    1 m/s². Later low acceleration remains valid (it may be freefall). A stream
    that begins in freefall needs another initialization policy.

    Duplicate timestamps produce an invalid row with NaN estimates and leave
    all filter/timing state unchanged. Malformed/nonfinite measurements raise
    ValueError before state changes; the serial parser can count/drop them.
    Large innovations are only annotated, never rejected or clipped.
    """

    def __init__(self, calibration: Mapping, apply_gyro_bias: bool = False,
                 gap_reset_s: float = 0.5, disturbance_sigma: float = 6.0):
        self.calibration = validate_calibration(calibration)
        if not isinstance(apply_gyro_bias, bool):
            raise ValueError("apply_gyro_bias must be a boolean.")
        self.apply_gyro_bias = apply_gyro_bias
        self.gap_reset_s = _positive(gap_reset_s, "gap_reset_s")
        self.disturbance_sigma = _positive(disturbance_sigma, "disturbance_sigma")
        self.segment_id = 0
        self._reset_state()
        self._pending_reset_reason = ""

    def _reset_state(self) -> None:
        self._filters = [ScalarKalmanFilter(r, q) for r, q in zip(
            self.calibration["measurement_variance"],
            self.calibration["process_noise_density"])]
        self._last_received_time = None
        self._last_update_time = None
        self._initialized = False

    def reset(self, reason: str = "manual_reset") -> None:
        """Start a new segment, e.g. reset('device_header') after a new header."""
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("A reset reason must be a nonempty string.")
        self.segment_id += 1
        self._reset_state()
        self._pending_reset_reason = reason

    def _row(self, time_s: float, values: list[float]) -> dict:
        row = {"time_s": time_s, **dict(zip(SIGNAL_COLUMNS, values))}
        for name in SIGNAL_COLUMNS:
            row[name + "_calibrated"] = math.nan
            row[name + "_kf"] = math.nan
        row.update(valid_sample=False, startup_invalid=False,
                   innovation_score=math.nan, disturbance_flag=False,
                   segment_id=self.segment_id, filter_status="",
                   filter_reset=bool(self._pending_reset_reason),
                   reset_reason=self._pending_reset_reason)
        self._pending_reset_reason = ""
        return row

    def process(self, time_s: float, values6) -> dict:
        """Return a CSV-ready row with original values, estimates and status.

        With ``apply_gyro_bias=True``, a monotonic continuous recording gives
        the same numerical estimates as ``imu_kalman.apply_filter``. The
        default leaves gyro DC offsets intact and only reduces fluctuations.
        NaN estimates denote startup or invalid timing, not zero measurements.
        """
        # Validate everything before detecting boundaries or changing state.
        values = _vector(values6, 6, "values6")
        try:
            t = float(time_s)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("time_s must be finite and nonnegative.") from exc
        if isinstance(time_s, bool) or not math.isfinite(t) or t < 0:
            raise ValueError("time_s must be finite and nonnegative.")

        if self._last_received_time is not None:
            elapsed = t - self._last_received_time
            if elapsed == 0:
                row = self._row(t, values)
                row["filter_status"] = "duplicate_time"
                return row
            if elapsed < 0:
                self.reset("backward_time")
            elif elapsed > self.gap_reset_s:
                self.reset("time_gap")

        row = self._row(t, values)
        self._last_received_time = t
        if not self._initialized and math.hypot(*values[:3]) < 1.0:
            row.update(startup_invalid=True, filter_status="waiting_for_sensor")
            return row

        calibrated = values.copy()
        if self.apply_gyro_bias:
            for i, bias in enumerate(self.calibration["gyro_bias_dps"]):
                calibrated[i + 3] -= bias
        first = not self._initialized
        dt = 0.0 if first else t - self._last_update_time
        score = 0.0
        for name, measurement, kf in zip(SIGNAL_COLUMNS, calibrated, self._filters):
            estimate, axis_score = kf.update(measurement, dt)
            row[name + "_calibrated"] = measurement
            row[name + "_kf"] = estimate
            score = max(score, axis_score)
        self._initialized = True
        self._last_update_time = t
        row.update(valid_sample=True, innovation_score=score,
                   disturbance_flag=score > self.disturbance_sigma,
                   filter_status="initialized" if first else "filtering")
        return row
