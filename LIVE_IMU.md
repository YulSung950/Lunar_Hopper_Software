# Live IMU noise reduction

The reader now filters **each received sample**, plots raw versus filtered
acceleration/angular rate, and saves both streams. This runs on the computer
connected to the IMU. The Arduino serial format is unchanged.

## Start with a connected sensor

From this branch's repository root:

```powershell
python -m pip install -r requirements-live.txt
python imu_live.py --port COM5
```

Replace `COM5` with the board's actual port. On macOS/Linux use the appropriate
`/dev/...` device. Omitting `--port` works only if exactly one likely Arduino
port is found. Close the Arduino Serial Monitor before starting the reader.
Opening the serial port may reset the board. The program sends no serial
commands and does not flash firmware or drive actuators.

Use the BNO055 raw-reading sketch that emits:

```text
time_s,accel_x_mps2,accel_y_mps2,accel_z_mps2,gyro_x_dps,gyro_y_dps,gyro_z_dps
```

The matching source is
[main/Arduino Code/IMU_Readings_only.ino](https://github.com/YulSung950/Lunar_Hopper_Software/blob/0dedd97a358424df2ddbb55d0e0d21201ebc0c62/Arduino%20Code/IMU_Readings_only.ino).
Its baud rate is 115200; the reader defaults to that rate. This change does
not prove which sketch is currently on a physical board.

Six panels show **gray = raw** and **color = Kalman filtered**. Press `q`, close
the graph, or press Ctrl+C in the terminal to finish and save. For a timed run:

```powershell
python imu_live.py --port COM5 --seconds 60 --name still_test
```

The following image is a CSV replay through the live reader, not a physical
sensor run:

![Live reader's raw/filtered view, using saved CSV replay](analysis/results/live_replay_preview.png)

The old command `python "Python code for IMU Reading" ...` also launches this
reader. Its former orientation/position integration demo is replaced by the
six-channel raw/filtered view; this tool does not output pose or position.

## Try it without hardware

```powershell
python imu_live.py --replay "IMU Readings/Flat upside down_180degrees_60 seconds read.csv" --replay-speed 1
```

This animates the saved recording. Replay uses the same per-sample filtering
and recording path, opens no serial port, and labels its metadata as replay.
Omit `--replay-speed 1` to process as fast as possible. A headless example:

```powershell
python imu_live.py --replay "IMU Readings/Standing still readings.csv" --no-plot --folder output/demo
```

## Get the resulting data

Files are saved in `~/Downloads/imu_readings` by default. The terminal prints
their full paths; use `--folder` to select another directory. Every run creates
unique filenames:

| Output | Contents |
| --- | --- |
| `*_raw.csv` | Original eight-column schema: PC arrival time, device time, six raw readings |
| `*_filtered.csv` | Raw fields plus six `*_kf` values, optional bias-corrected values and status flags |
| `*_metadata.json` | Live/replay source, exact filter parameters, whether gyro bias was applied, row/error counts and stop reason |

Use `accel_x_mps2_kf`, `accel_y_mps2_kf`, `accel_z_mps2_kf` and
`gyro_x_dps_kf`, `gyro_y_dps_kf`, `gyro_z_dps_kf` when `valid_sample` is true.
These are acceleration including gravity (m/s²) and angular rate (deg/s),
not orientation or position.

The default **only smooths**. It retains the gyro mean and uses the saved
noise/response parameters from the offline analysis. It does not silently
subtract an old recording's gyro bias from a new session. To reproduce the
earlier bias-corrected offline analysis explicitly:

```powershell
python imu_live.py --replay "IMU Readings/Standing still readings.csv" --apply-gyro-bias --no-plot --folder output/bias_replay
```

`--calibration another.json` loads another compatible parameter file.
`*_calibrated` equals raw values in the default mode; with
`--apply-gyro-bias`, only gyro channels have the saved offset removed.

## Handling interruptions and invalid readings

- Initial near-zero acceleration is marked `waiting_for_sensor`; filtered
  estimates remain blank. Later low acceleration, including possible freefall,
  stays in the data.
- Repeated headers, backwards device time and gaps longer than 0.5 s start a
  fresh filter segment. `segment_id`, `filter_reset` and `reset_reason` record
  the boundary. Old orientation values cannot bleed into a new segment.
- Duplicate device timestamps are preserved in the raw CSV and flagged invalid
  in filtered output; they do not advance the filter.
- Malformed/nonfinite serial rows are counted and skipped before filtering.
  A mismatched header stops recording explicitly. Idle timeout or disconnect
  closes the session and retains readings already written; metadata records
  the failure. Reconnect by starting a new run.

## Validation boundary

Tests cover the streaming filter, arbitrary serial chunk boundaries, startup,
malformed data, restarts and gaps. The two real CSVs are replayed sample by
sample. With saved gyro-bias correction enabled, uninterrupted-stream outputs
match the offline filter. Replay and mocked serial tests are software checks;
the connected physical sensor has not been exercised during this change.

The 0.10 s smoothing setting reduces static jitter but also delays changes and
attenuates short impacts. Keep the raw stream for impact/event work. New
captures are needed to evaluate the intended hardware use.

```powershell
python -m unittest discover -s analysis -p "test_*.py" -v
```

Serial behavior reference: [pySerial API](https://pyserial.readthedocs.io/en/latest/pyserial_api.html).
