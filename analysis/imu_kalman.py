"""Causal, per-axis Kalman denoising for the Lunar Hopper IMU recordings.

The state is the current value of each sensor signal, not pose or velocity.
Only a stationary gyro offset is calibrated; accelerometer gravity is retained.
``q`` is a signal-model tuning parameter, NOT an identified physical IMU noise
density. Calibration is offline: for a causal deployment it must be completed
before applying these frozen parameters to subsequent measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import math

import numpy as np
import pandas as pd

ACCEL_COLUMNS = tuple(f"accel_{axis}_mps2" for axis in "xyz")
GYRO_COLUMNS = tuple(f"gyro_{axis}_dps" for axis in "xyz")
SIGNAL_COLUMNS = ACCEL_COLUMNS + GYRO_COLUMNS
CSV_COLUMNS = ("pc_time", "time_s") + SIGNAL_COLUMNS


def _validated_values(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    missing = [name for name in ("time_s",) + SIGNAL_COLUMNS if name not in df]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if len(df) < 2:
        raise ValueError("At least two samples are required.")
    try:
        values = df.loc[:, ["time_s", *SIGNAL_COLUMNS]].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Time and sensor columns must be numeric.") from exc
    if not np.isfinite(values).all():
        raise ValueError("Time and sensor columns must contain only finite values.")
    t, signals = values[:, 0], values[:, 1:]
    if np.any(np.diff(t) <= 0):
        raise ValueError("Device time_s must be strictly increasing; do not sort or drop silently.")
    return t, signals


def _startup_mask(signals: np.ndarray) -> np.ndarray:
    """Flag only the initial near-zero prefix of these initially static logs.

    A low acceleration AFTER initialization remains a real measurement: it may
    be freefall. This is a recording-specific startup check, not a general
    sensor-validity classifier. Starting a recording during freefall requires
    a different initialization policy.
    """
    plausible = np.flatnonzero(np.linalg.norm(signals[:, :3], axis=1) >= 1.0)
    if not len(plausible):
        raise ValueError("No initialized accelerometer sample (norm >= 1 m/s^2) found.")
    mask = np.zeros(len(signals), dtype=bool)
    mask[: int(plausible[0])] = True
    return mask


def load_recording(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Read the exact logged schema and return original rows plus startup flags.

    Uses MCU ``time_s``; ``pc_time`` is preserved but not used for filtering
    because serial reception can batch several samples together.
    """
    path = Path(path)
    df = pd.read_csv(path)
    if tuple(df.columns) != CSV_COLUMNS:
        raise ValueError(f"Expected exact CSV schema {CSV_COLUMNS}; got {tuple(df.columns)}")
    t, signals = _validated_values(df)
    startup = _startup_mask(signals)
    df["startup_invalid"] = startup
    df["valid_sample"] = ~startup
    dt = np.diff(t)
    nominal_dt = float(np.median(dt))
    audit = {
        "filename": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(df),
        "start_time_s": float(t[0]),
        "end_time_s": float(t[-1]),
        "duration_s": float(t[-1] - t[0]),
        "nominal_dt_s": nominal_dt,
        "nominal_rate_hz": 1.0 / nominal_dt,
        "dt_min_s": float(dt.min()),
        "dt_max_s": float(dt.max()),
        "gaps_over_1_5_nominal_dt": int(np.sum(dt > 1.5 * nominal_dt)),
        "nonfinite_numeric_values": 0,
        "nonpositive_time_steps": 0,
        "startup_invalid_rows": int(startup.sum()),
        "all_six_zero_rows": int(np.sum(np.all(signals == 0, axis=1))),
        "first_valid_time_s": float(t[np.flatnonzero(~startup)[0]]),
        "timing_source": "time_s (device); pc_time retained only",
        "units": "CSV/logger declarations: acceleration m/s^2; gyro deg/s",
    }
    return df, audit


def calibrate(
    df: pd.DataFrame, start: float = 10.0, end: float = 110.0,
    tau_s: float = 0.10, trim_sigma: float = 6.0,
) -> dict:
    """Fit gyro mean offset and diagonal R on one declared stationary window.

    A joint six-MAD gate rejects isolated contamination from parameter fitting
    ONLY. It does not remove any input or output rows. ``R`` is sample variance
    of the retained samples, not a continuous-time spectral density. For each
    axis q is chosen to give a steady-state smoothing time constant ``tau_s``
    at nominal dt; it is not fit to minimize holdout variance.
    """
    if not (np.isfinite([start, end, tau_s, trim_sigma]).all()
            and end > start and tau_s > 0 and trim_sigma > 0):
        raise ValueError("Require finite start < end, tau_s > 0, trim_sigma > 0.")
    t, signals = _validated_values(df)
    startup = _startup_mask(signals)
    mask = (t >= start) & (t < end) & ~startup
    samples = signals[mask]
    if len(samples) < 100:
        raise ValueError("Calibration requires at least 100 initialized samples in its window.")
    center = np.median(samples, axis=0)
    mad_scale = 1.4826 * np.median(np.abs(samples - center), axis=0)
    fallback = np.std(samples, axis=0, ddof=1)
    robust_scale = np.where(mad_scale > 0, mad_scale, fallback)
    robust_scale = np.maximum(robust_scale, 1e-12)
    retained = np.all(np.abs(samples - center) <= trim_sigma * robust_scale, axis=1)
    clean = samples[retained]
    if len(clean) < 100 or len(clean) < 0.8 * len(samples):
        raise ValueError("Calibration window is too contaminated; choose and document a quiet interval.")
    if not (4.9 < np.linalg.norm(np.mean(clean[:, :3], axis=0)) < 14.7):
        raise ValueError("Calibration window is inconsistent with the expected stationary gravity scale.")
    variance = np.var(clean, axis=0, ddof=1)
    if np.any(variance <= 0):
        raise ValueError("Every calibration axis needs nonzero measured variance.")
    dt = float(np.median(np.diff(t[mask])))
    alpha = float(-np.expm1(-dt / tau_s))
    if alpha >= 1.0:
        raise ValueError("tau_s is too small relative to the nominal sample interval.")
    q = variance * alpha**2 / ((1.0 - alpha) * dt)
    gyro_bias = np.mean(clean[:, 3:], axis=0)
    return {
        "model": "six independent random-walk signal Kalman filters",
        "signal_columns": list(SIGNAL_COLUMNS),
        "gyro_columns": list(GYRO_COLUMNS),
        "gyro_bias_dps": gyro_bias.tolist(),
        "measurement_variance": variance.tolist(),
        "process_noise_density": q.tolist(),
        "nominal_dt_s": dt,
        "tau_s": float(tau_s),
        "steady_state_gain": alpha,
        "accelerometer_offset_applied": False,
        "window": {
            "start_s": float(start), "end_s": float(end),
            "end_exclusive": True, "candidate_rows": len(samples),
            "retained_rows": len(clean), "rejected_rows": int((~retained).sum()),
            "trim_sigma": float(trim_sigma),
            "trim_method": "joint per-axis median +/- trim_sigma * 1.4826*MAD; std fallback if MAD=0",
        },
        "parameter_interpretation": {
            "R": "local sample variance in declared stationary calibration interval",
            "q": "chosen signal random-walk variance per second; NOT fitted physical IMU noise density",
            "Q": "q * actual device time step",
        },
    }


@dataclass
class ScalarKalmanFilter:
    """One streaming signal filter. Recreate it at each independent recording.

    First measurement initializes x and P=R. Subsequent updates use the Joseph
    covariance form. There is no innovation rejection or clipping.
    """

    measurement_variance: float
    process_noise_density: float
    state: float | None = None
    covariance: float | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.measurement_variance) and self.measurement_variance > 0
                and math.isfinite(self.process_noise_density) and self.process_noise_density >= 0):
            raise ValueError("Require finite R > 0 and q >= 0.")

    def update(self, measurement: float, dt_s: float) -> tuple[float, float]:
        """Return filtered value and standardized absolute pre-update innovation."""
        if not math.isfinite(measurement) or not math.isfinite(dt_s) or dt_s < 0:
            raise ValueError("Measurement and nonnegative dt must be finite.")
        if self.state is None:
            self.state = float(measurement)
            self.covariance = self.measurement_variance
            return self.state, 0.0
        if dt_s <= 0:
            raise ValueError("After initialization dt_s must be positive.")
        p_prior = self.covariance + self.process_noise_density * dt_s
        innovation = measurement - self.state
        s = p_prior + self.measurement_variance
        gain = p_prior / s
        self.state += gain * innovation
        self.covariance = ((1.0 - gain)**2 * p_prior
                           + gain**2 * self.measurement_variance)
        return self.state, abs(innovation) / math.sqrt(s)


def apply_filter(df: pd.DataFrame, calibration: dict, disturbance_sigma: float = 6.0) -> pd.DataFrame:
    """Replay with frozen calibration; original samples and ordering are preserved.

    The disturbance flag is descriptive: large innovations can be true motion,
    impacts, electrical noise, or model mismatch. Flagged values are filtered
    normally. Invalid startup outputs are NaN; later zero acceleration is kept.
    """
    if not math.isfinite(disturbance_sigma) or disturbance_sigma <= 0:
        raise ValueError("disturbance_sigma must be finite and positive.")
    t, signals = _validated_values(df)
    startup = _startup_mask(signals)
    calibrated = signals.copy()
    for axis, name in enumerate(GYRO_COLUMNS):
        calibrated[:, axis + 3] -= calibration["gyro_bias_dps"][axis]
    calibrated[startup] = np.nan
    filtered = np.full(signals.shape, np.nan)
    scores = np.full(len(df), np.nan)
    filters = [ScalarKalmanFilter(calibration["measurement_variance"][axis],
                                 calibration["process_noise_density"][axis])
               for axis in range(len(SIGNAL_COLUMNS))]
    last_t = None
    for index in np.flatnonzero(~startup):
        dt = 0.0 if last_t is None else float(t[index] - last_t)
        score = 0.0
        for axis, kf in enumerate(filters):
            filtered[index, axis], axis_score = kf.update(float(calibrated[index, axis]), dt)
            score = max(score, axis_score)
        scores[index] = score
        last_t = t[index]
    out = df.copy()
    out["startup_invalid"] = startup
    out["valid_sample"] = ~startup
    for axis, name in enumerate(SIGNAL_COLUMNS):
        out[f"{name}_calibrated"] = calibrated[:, axis]
        out[f"{name}_kf"] = filtered[:, axis]
    out["innovation_score"] = scores
    out["disturbance_flag"] = scores > disturbance_sigma
    return out


def overlapping_allan(t, signals, points: int = 36, max_jitter_fraction: float = 0.02) -> pd.DataFrame:
    """Overlapping Allan DEVIATION of a contiguous, approximately uniform segment.

    Samples must not be stitched around excluded bumps. Bin means use actual
    consecutive samples, with tau=m*median(dt). A 2% maximum dt deviation is
    allowed for rounded device timestamps; larger gaps/jitter fail explicitly.
    Longest tau is at most duration/10 and at most n/20 samples, providing at
    least ten disjoint pairs (overlapping estimates are correlated).
    """
    t = np.asarray(t, dtype=float)
    if isinstance(signals, pd.DataFrame):
        columns = list(signals.columns)
        x = signals.to_numpy(dtype=float)
    else:
        x = np.asarray(signals, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        columns = [f"axis_{axis}" for axis in range(x.shape[1])] if x.ndim == 2 else []
    if (t.ndim != 1 or x.ndim != 2 or len(t) != len(x) or len(t) < 40
            or not np.isfinite(t).all() or not np.isfinite(x).all()):
        raise ValueError("Allan analysis needs >=40 finite contiguous samples with matching time.")
    if points < 1 or not math.isfinite(max_jitter_fraction) or max_jitter_fraction < 0:
        raise ValueError("Require points >= 1 and finite nonnegative jitter tolerance.")
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise ValueError("Allan time must be strictly increasing.")
    nominal_dt = float(np.median(dt))
    jitter = float(np.max(np.abs(dt - nominal_dt)) / nominal_dt)
    if jitter > max_jitter_fraction + 1e-9:
        raise ValueError("Allan interval has gaps or excessive timestamp jitter; select a contiguous interval.")
    max_m = min(len(t) // 20, int((t[-1] - t[0]) / (10.0 * nominal_dt)))
    ms = np.unique(np.geomspace(1, max_m, points).astype(int))
    cumulative = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    records = []
    for m in ms:
        means = (cumulative[m:] - cumulative[:-m]) / m
        difference = means[m:] - means[:-m]
        adev = np.sqrt(0.5 * np.mean(difference**2, axis=0))
        record = {"tau_s": float(m * nominal_dt), "disjoint_pairs": int(len(t) // (2*m))}
        record.update(zip(columns, map(float, adev)))
        records.append(record)
    result = pd.DataFrame(records)
    result.attrs.update({"nominal_dt_s": nominal_dt, "max_jitter_fraction": jitter,
                         "rows": len(t), "start_s": float(t[0]), "end_s": float(t[-1]),
                         "quantity": "Allan deviation (same units as input)",
                         "timing_assumption": "approximately uniform device time, no resampling"})
    return result


def gravity_angle_deg(a, b) -> float:
    """Angle between two nonzero mean gravity vectors; no Euler wrap ambiguity."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != (3,) or b.shape != (3,) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Need two finite three-dimensional vectors.")
    norm_product = np.linalg.norm(a) * np.linalg.norm(b)
    if norm_product <= 1e-12:
        raise ValueError("Gravity vectors must be nonzero.")
    cosine = np.clip(np.dot(a, b) / norm_product, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))
