# Lunar Hopper IMU Kalman analysis

For the connected serial reader with per-sample filtering, see
[LIVE_IMU.md](../LIVE_IMU.md). This page describes the original offline analysis.

Offline gyro-bias calibration and six-axis Kalman denoising of the two recorded
IMU datasets, with held-out static evaluation, disturbance response, Allan
deviation and a gravity-direction check. Start with the figures and results
below, or open **[results/report.html](results/report.html)** after cloning.

This folder is an offline analysis addition to `IMU-Record`, pinned at
`96b385e1877e98cc3aff9d1ed57f1baf20b88567`. Original CSVs and Arduino code are unchanged.
The proposed analysis is on `analysis/imu-kalman`, targeting `IMU-Record`.
This is an offline implementation; no hardware was flashed or exercised.

## Run

From the repository root (Python 3.10+):

```powershell
python -m pip install -r analysis/requirements.txt
python analysis/run_analysis.py
python -m unittest discover -s analysis -p "test_*.py" -v
```

The two large `results/*_filtered.csv` files are generated locally and excluded
from Git. The compact report, figures, calibration and metrics are committed.
`--data-dir` may relocate the exact source CSVs; their pinned SHA-256 hashes are
checked before the report is generated. For new data, use `filter_csv.py`.

The processing run does not open a serial port or command the robot.
The supplied environment was Python 3.13, NumPy 2.4.1, Pandas 3.1.1 and Matplotlib 3.10.8;
exact runtime versions are saved in `results/summary.json`.

Apply the frozen parameters to another recording with the same schema:

```powershell
python analysis/filter_csv.py "path/to/new.csv" --calibration analysis/results/calibration.json --output "path/to/new_filtered.csv"
```

This startup policy assumes the recording begins stationary: acceleration below
1 m/s² before the first usable sample is flagged as startup, but later low
acceleration remains in the signal (it could be freefall). Recalibrate for a
different sensor, range, sample rate, temperature regime or mounting experiment.

## Files

| File | Purpose |
| --- | --- |
| `imu_kalman.py` | Reusable filter, calibration, data audit and Allan functions |
| `run_analysis.py` | Reproduce analysis and figures on the two source recordings |
| `filter_csv.py` | Apply saved calibration to another same-schema CSV |
| `test_*.py` | Offline, streaming, serial-session and input-provenance tests |
| `results/report.html` | Human-readable report with seven figures |
| `results/*_filtered.csv` | Every original row and column, plus calibration/KF outputs and flags |
| `results/calibration.json` | Frozen R, q, bias and fit-window metadata |
| `results/metrics.csv` | Static holdout means, standard deviations and mean shifts |
| `results/allan_deviation.csv` | Allan deviation and number of disjoint sample pairs |
| `results/summary.json` | Input SHA-256 hashes, audit, parameters, windows and pose results |
| `SOURCES.md` | Public method references, source provenance and adaptations |
| `NEXT_CAPTURE.md` | Reviewer checklist and data needed before hardware integration |

## What the filter estimates

Six signal values are estimated independently, using a random-walk model:

```text
x_prior = x_previous
P_prior = P_previous + q * dt
K = P_prior / (P_prior + R)
x = x_prior + K * (measurement - x_prior)
P = (1-K)^2 * P_prior + K^2 * R
```

`R` is fitted per channel on upright 10–110 s. A joint 6-MAD gate excludes
21 of 10,000 calibration rows from parameter fitting only; it deletes no CSV
rows. Gyro means are subtracted. Accelerometer gravity is retained.

`q` is chosen for a 0.10 s smoothing time constant: at nominal `dt`,
`alpha = 1-exp(-dt/tau)` and `q = R*alpha²/((1-alpha)*dt)`.
This is an explicit smoothing/response tradeoff, **not** physical noise-model
identification. Under fixed sampling, the gain converges to an exponential
smoother; no superiority over other filters is claimed.
Because q/R and initial P/R are shared, all six axes have the same gain
trajectory. Per-axis R sets covariance and innovation scale; it does not learn
different smoothing strengths for different axes.

The recurrence is causal **given frozen calibration**. The complete calibration
workflow is offline: processing early rows with parameters fitted at 10–110 s
is replay, not an end-to-end online demonstration. Only later holdout rows
support the reported static comparison. For a live application, finish calibration
first, then use the saved bias/R/q on subsequent samples.

`ScalarKalmanFilter(R, q).update(measurement, dt_s)` is the reusable streaming
primitive. Create six instances, subtract the saved gyro biases before updates,
and recreate states at a new recording. Use actual device time steps.

## Observed results

| Result | Upright | Inverted |
| --- | --- | --- |
| File duration / rows | 940.97 s / 94,098 | 62.44 s / 6,245 |
| Startup rows flagged | 32 | 31 |
| Static evaluation window | 120–280 s | 30–60 s |
| Acceleration STD reduction | 67.6–77.3% | 52.7–80.1% |
| Gyroscope STD reduction | 74.4–76.8% | 73.0–76.5% |

Gyro bias estimate [x,y,z] = `[-0.049583, -0.143945, +0.013517] deg/s`.
The mean gravity vectors differ by **176.279°**, with z positive upright and
negative inverted. No operation forces the result to 180°.

There are no trusted motion ground-truth labels. STD reduction establishes
static smoothing, not an equivalent gain in orientation or position accuracy.
Frozen gyro bias leaves small residual offsets in the later/inverted data.

![Static holdout before and after filtering](results/standing_noise.png)

![Real disturbance attenuation](results/disturbance_response.png)

![Gravity-direction comparison](results/gravity_pose_check.png)

## Limits relevant to integration

- The 410.5 s upright bump and 21.6 s inverted disturbance are preserved and
  plotted. The filter attenuates real impact peaks. Keep raw acceleration for
  impact detection; do not replace its input with this 0.10 s smoother without
  validating the event thresholds and response time.
- The two mean acceleration magnitudes differ (~9.43 vs ~9.90 m/s²). Full
  accelerometer calibration is unfinished. Two unfixtured poses cannot identify
  all axis biases, scale factors and misalignment. Use a six-face calibration.
- Allan deviation is diagnostic on continuous upright 10–280 s. The longest
  averaging time is restricted by at least ten disjoint sample pairs. No CNN,
  GA, RRW or multi-Gauss-Markov noise identification was trained or validated.
- Static gravity gives tilt, not yaw. There is no recorded 180° transition.
  This is not an attitude EKF and does not make double-integrated position
  drift-free.
- The matching acquisition source was subsequently located in `main` as
  `Arduino Code/IMU_Readings_only.ino` at commit
  `0dedd97a358424df2ddbb55d0e0d21201ebc0c62` (its internal name is
  `imu_readings.ino`). It declares AMG raw mode, 100 Hz and the matching schema.
  It prints Adafruit `getVector` readings directly; the upstream driver converts
  acceleration to m/s² and gyro to deg/s. This supports the units used here,
  but the exact firmware/library version flashed during recording is unrecorded.
