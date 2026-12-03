# Review and next recordings

## Review this offline change

- Run the tests and `python analysis/run_analysis.py` from the repository root.
- Check `results/metrics.csv` and the static before/after figures. Confirm that
  the reported improvements are standard-deviation reductions, not claims of
  ground-truth orientation or position accuracy.
- Inspect the 410.5 s upright and 21.6 s inverted disturbance plots. Decide
  whether the 0.10 s smoothing time constant is suitable for the intended
  consumer; it attenuates short real impacts.
- Confirm the physical axes, sensor mounting and recording firmware. The
  matching main-branch source is linked in `SOURCES.md`; it is not proof of
  which firmware/library version was flashed for the existing recordings.

## Data needed after the sensor connection is repaired

Record with the sensor isolated from actuator commands. Keep the raw CSV schema
and device timestamps. Save a short metadata file with each run: sensor ID,
firmware commit, library version, operating mode/range, nominal sample rate,
orientation/mounting, temperature if available, and any deliberate disturbances.

| Recording | Purpose | Required notes |
| --- | --- | --- |
| Six separate stationary faces (+x, -x, +y, -y, +z, -z aligned vertically) | Estimate per-axis accelerometer offset/scale | Known face, settling period, stationary interval; do not pool transition samples |
| Repeated stationary runs under matched conditions | Check bias repeatability and residual drift | Same setup and temperature conditions; keep calibration and evaluation runs separate |
| Deliberate rotations with an external angle reference | Evaluate dynamic response and lag | Axis, reference angles and event timing; include the complete motion |
| Labelled disturbances in a controlled sensor-only setup | Evaluate attenuation and recovery | Which events are intentional; preserve raw peaks |

Set the acceptable tilt error, response delay and event-detection requirements
with the team before using these runs to tune parameters. Freeze calibration
and tuning before evaluating a separate run.

## Integration boundary

Keep raw acceleration available to landing/impact detection. A filter that
reduces static variance can also suppress the event that a detector needs.
Connect filtered readings to robot control only after the team reviews dynamic
data and the selected signal path. The live computer-side reader is documented
in [LIVE_IMU.md](../LIVE_IMU.md). Hardware control, a full attitude EKF and
drift-free position estimation remain outside this change.
