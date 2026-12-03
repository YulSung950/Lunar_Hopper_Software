# Lunar_Hopper_Software
Lunar Hopper Software code. We the best.

## IMU readings with live Kalman filtering

```powershell
python -m pip install -r requirements-live.txt
python imu_live.py --port COM5
```

Use the board's actual serial port. The reader displays raw and filtered values
and saves both CSVs. Start with [LIVE_IMU.md](LIVE_IMU.md) for hardware-free replay,
output columns and setup. Physical-sensor validation is still pending.

The original two-recording analysis and figures are in [analysis/README.md](analysis/README.md).
