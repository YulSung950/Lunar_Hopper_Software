# Sources and adaptation decisions

## Method references, reviewed on 2026-12-03

- [IMU复杂噪声辨识实战](https://www.douyin.com/video/7708718673376201994)
  — used its Allan-deviation diagnostic approach and caution about finite-record
  identifiability. Its simulation performance numbers and trained CNN are not
  results or components of this implementation.
- [卡尔曼滤波直觉与预测-更新闭环拆解](https://www.douyin.com/video/7706692043498413690)
  — used the prediction/update and covariance framework. The note's velocity
  example requires a separate velocity observation. These CSVs contain only
  accelerometer and gyro channels, so this implementation estimates sensor
  signals with a random-walk model rather than claiming velocity fusion.

These references were reviewed through archived notes and transcripts, not a claim that the videos were
replayed or their simulation results independently reproduced.

## Primary technical checks

- [ETH Kalibr IMU noise model](https://github.com/ethz-asl/kalibr/wiki/IMU-Noise-Model):
  measurement noise and bias processes differ; noise density is not a per-sample
  variance. Our q is expressly a signal-model tuning parameter.
- [Analog Devices AN-1057](https://www.analog.com/en/resources/app-notes/2020/07/22/16/49/an-1057.html):
  tilt inference depends on gravity and is affected by linear acceleration,
  offsets and scale errors.
- [MathWorks imufilter](https://www.mathworks.com/help/nav/ref/imufilter-system-object.html):
  orientation fusion is a different state-estimation problem; it is not
  implemented by independently smoothing six channels.

## Original project data

Repository: https://github.com/YulSung950/Lunar_Hopper_Software

Branch: `IMU-Record`; commit `96b385e1877e98cc3aff9d1ed57f1baf20b88567`.

| File | Git blob |
| --- | --- |
| `IMU Readings/Standing still readings.csv` | `2499a336ec6a921dc9c0cd7ea6c4e42ce6c5d31e` |
| `IMU Readings/Flat upside down_180degrees_60 seconds read.csv` | `e1178a411f0a16d82c79f15b43a8b7f5dad25c04` |

Device time establishes 940.97 s and 62.44 s in the two files.
At the pinned source commit, the root file `Python code for IMU Reading` matches their column names and
declared units. The acquisition sketch is absent from `IMU-Record`, but was
subsequently found in `main` under a different filename:
[Arduino Code/IMU_Readings_only.ino](https://github.com/YulSung950/Lunar_Hopper_Software/blob/0dedd97a358424df2ddbb55d0e0d21201ebc0c62/Arduino%20Code/IMU_Readings_only.ino).
Its internal name is `imu_readings.ino`; it uses BNO055 AMG raw mode, a 10 ms
schedule, 115200 baud and the exact CSV schema. The main-branch
`Arduino_to_csv_file.py` logger has the same Git blob as that original IMU-Record
logger. In this PR, the old filename now forwards to the live `imu_live.py`
entry point; this historical source comparison refers to the pinned commit.

The sketch prints `getVector` outputs without further conversion. The
[upstream Adafruit driver](https://github.com/adafruit/Adafruit_BNO055/blob/master/Adafruit_BNO055.cpp)
converts gyro counts by 16 to deg/s and accelerometer counts by 100 to m/s²,
consistent with the declared units. The precise flashed firmware and library
version used during recording are not proven by this source match.
No Arduino sketch was modified or flashed during this analysis.
