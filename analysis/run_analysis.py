"""Reproduce the offline Lunar Hopper IMU filtering results; never opens hardware."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from imu_kalman import (ACCEL_COLUMNS, GYRO_COLUMNS, SIGNAL_COLUMNS,
                        load_recording, calibrate, apply_filter,
                        overlapping_allan, gravity_angle_deg)

ROOT = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = "96b385e1877e98cc3aff9d1ed57f1baf20b88567"
FILES = {"standing": "Standing still readings.csv",
         "upside_down": "Flat upside down_180degrees_60 seconds read.csv"}
SOURCE_SHA256 = {
    "standing": "6ec149cb6663301871a29cf9d5fbb15b308e3412fe2d229ef2179566e31d6262",
    "upside_down": "4eba9525d24f8d6c678196d598c812ceb26c59f91150586be3a1bf715bf250fb",
}
# Fixed intervals following raw-data audit, independent of the filter output.
# Calibration is 10--110 s upright only. Spikes around 289 s, 410 s, 901 s,
# 918 s upright and 15.6 s, 21.6 s inverted stay in the output and full plots.
HOLDOUT = {"standing": (120., 280.), "upside_down": (30., 60.)}
COLORS = ["#1d70a2", "#dc7134", "#3d8c6e"]


def interval(df, start, end):
    return df[(df.time_s >= start) & (df.time_s < end) & df.valid_sample]


def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def metrics_for(df, name):
    rows = []
    start, end = HOLDOUT[name]
    block = interval(df, start, end)
    for c in SIGNAL_COLUMNS:
        raw, filtered = block[c + "_calibrated"], block[c + "_kf"]
        rstd, fstd = raw.std(ddof=1), filtered.std(ddof=1)
        rows.append(dict(recording=name, column=c, start_s=start, end_s=end,
                         samples=len(block), raw_mean=float(raw.mean()),
                         filtered_mean=float(filtered.mean()), raw_std=float(rstd),
                         filtered_std=float(fstd), std_reduction_pct=float(100*(1-fstd/rstd)),
                         mean_shift=float(filtered.mean()-raw.mean())))
    return rows


def plot_noise(df, name, out):
    start, _ = HOLDOUT[name]
    b = interval(df, start, start + 5)
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
    fig.suptitle(f"{name.replace('_', ' ').title()} | 5 s of the held-out static interval", fontsize=15)
    for j, cols in enumerate([ACCEL_COLUMNS, GYRO_COLUMNS]):
        for i, c in enumerate(cols):
            ax = axes[i, j]
            ax.plot(b.time_s, b[c+"_calibrated"], color="#aebbc8", lw=.8, label="Raw (gyro bias removed)")
            ax.plot(b.time_s, b[c+"_kf"], color=COLORS[i], lw=1.5, label="Kalman")
            ax.set_ylabel(c.replace("accel_", "a_").replace("gyro_", "w_"))
            ax.grid(alpha=.18)
    axes[0, 0].legend(fontsize=8, loc="upper right")
    for ax in axes[-1]:
        ax.set_xlabel("Device time (s)")
    save_plot(fig, out / f"{name}_noise.png")


def plot_overview(df, name, out):
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.6), sharex=True)
    # Plot all rows; no decimation that could hide brief recorded impacts.
    for ax, cols, unit in zip(axes, [ACCEL_COLUMNS, GYRO_COLUMNS], ["m/s^2", "deg/s"]):
        raw = np.linalg.norm(df[list(cols)].to_numpy(), axis=1)
        filt = np.linalg.norm(df[[c+"_kf" for c in cols]].to_numpy(), axis=1)
        ax.plot(df.time_s, raw, color="#aebbc8", lw=.7, label="Original magnitude")
        ax.plot(df.time_s, filt, color="#1d70a2", lw=.8, label="Filtered (gyro bias removed)")
        ax.set_ylabel(unit)
        ax.grid(alpha=.18)
        ax.axvspan(*HOLDOUT[name], color="#3d8c6e", alpha=.1, label="Static evaluation interval")
    axes[0].legend(fontsize=8, ncol=3)
    axes[0].set_title(f"{name.replace('_', ' ').title()} | complete recording, including startup and disturbances")
    axes[-1].set_xlabel("Device time (s)")
    save_plot(fig, out / f"{name}_overview.png")


def plot_bump(recordings, out):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6))
    results = {}
    for j, (name, center) in enumerate([("standing", 410.48), ("upside_down", 21.64)]):
        df = recordings[name]
        b = interval(df, center-1, center+2)
        results[name] = {}
        for i, c in enumerate(["accel_z_mps2", "gyro_y_dps"]):
            ax = axes[i, j]
            raw, filt = b[c+"_calibrated"].to_numpy(), b[c+"_kf"].to_numpy()
            baseline = interval(df, center-3, center-1)[c+"_calibrated"].median()
            ax.plot(b.time_s, raw, color="#9ba9b8", label="Recorded")
            ax.plot(b.time_s, filt, color="#d06535", label="Kalman")
            ax.set_ylabel(c)
            ax.grid(alpha=.18)
            results[name][c] = dict(raw_peak_deviation=float(np.max(np.abs(raw-baseline))),
                                    filtered_peak_deviation=float(np.max(np.abs(filt-baseline))))
        axes[0,j].set_title(f"{name.replace('_',' ').title()} disturbance")
        axes[1,j].set_xlabel("Device time (s)")
    axes[0,0].legend(fontsize=9)
    fig.suptitle("Smoothing also attenuates real impacts: keep the raw event-detection path", fontsize=14)
    save_plot(fig, out / "disturbance_response.png")
    return results


def plot_allan(df, out):
    # One continuous quiet segment. Never concatenate segments across a bump.
    b = interval(df, 10, 280)
    adev = overlapping_allan(b.time_s.to_numpy(), b[list(SIGNAL_COLUMNS)])
    adev.to_csv(out / "allan_deviation.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, cols, title in zip(axes, [ACCEL_COLUMNS, GYRO_COLUMNS], ["Accelerometer", "Gyroscope"]):
        for c, color in zip(cols, COLORS):
            ax.loglog(adev.tau_s, adev[c], color=color, label=c)
        ax.set_title(title)
        ax.set_xlabel("Averaging time tau (s)")
        ax.set_ylabel("Allan deviation (same units as input)")
        ax.grid(which="both", alpha=.18)
        ax.legend(fontsize=8)
    fig.suptitle("Raw upright data, continuous 10-280 s segment | diagnostic, not a fitted noise model")
    save_plot(fig, out / "allan_deviation.png")
    return {"start_s": 10, "end_s": 280, "max_tau_s": float(adev.tau_s.max()),
            "use": "Exploratory diagnostic only; not used to fit q, RRW, or Gauss-Markov states."}


def orientation_summary(recordings, out):
    vectors = {}
    for name, df in recordings.items():
        b = interval(df, *HOLDOUT[name])
        vectors[name] = {"raw": b[list(ACCEL_COLUMNS)].mean().to_numpy(),
                         "filtered": b[[c+"_kf" for c in ACCEL_COLUMNS]].mean().to_numpy()}
    angles = {key: gravity_angle_deg(vectors["standing"][key], vectors["upside_down"][key])
              for key in ["raw", "filtered"]}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(3)
    ax.bar(x-.18, vectors["standing"]["filtered"], width=.36, color="#1d70a2", label="Upright")
    ax.bar(x+.18, vectors["upside_down"]["filtered"], width=.36, color="#d06535", label="Inverted")
    ax.set_xticks(x, ["x", "y", "z"])
    ax.set_ylabel("Mean acceleration incl. gravity (m/s^2)")
    ax.axhline(0, color="#bac4ce", lw=.8)
    ax.legend()
    ax.set_title(f"Gravity-direction separation: {angles['filtered']:.3f} degrees\nTwo static poses; no recorded 180-degree rotation trajectory")
    save_plot(fig, out / "gravity_pose_check.png")
    return {"direction_separation_deg": angles,
            "vectors": {n: {k: v.tolist() for k,v in vs.items()} for n,vs in vectors.items()},
            "full_accelerometer_calibration": False}


def build_report(out, summary, metrics):
    calibration = summary["calibration"]
    pose = summary["pose_check"]["direction_separation_deg"]["filtered"]
    shown = metrics.copy()
    table = shown[["recording", "column", "raw_std", "filtered_std", "std_reduction_pct", "mean_shift"]].to_html(index=False, float_format=lambda v:f"{v:.6f}", border=0)
    panels = [("standing_noise.png", "Upright static holdout"), ("upside_down_noise.png", "Inverted static holdout"),
              ("disturbance_response.png", "Disturbance response and signal loss"), ("gravity_pose_check.png", "Gravity direction check"),
              ("allan_deviation.png", "Noise timescale diagnostic"), ("standing_overview.png", "Full upright recording"),
              ("upside_down_overview.png", "Full inverted recording")]
    figures = "\n".join(f'<section><h2>{title}</h2><img src="{file}" alt="{title}"></section>' for file,title in panels)
    doc = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Lunar Hopper | IMU Kalman analysis</title><style>
body{{font-family:Segoe UI,Arial,sans-serif;color:#233347;background:#f4f6f8;margin:0}}main{{max-width:1140px;margin:auto;padding:42px 26px}}h1{{font-size:36px;margin:9px 0 18px}}h2{{font-size:21px}}p,li{{line-height:1.65}}.tag{{color:#28775d;font-weight:700;letter-spacing:1.5px;font-size:12px}}.cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}}.card,section{{background:white;border:1px solid #dfe5ea;border-radius:12px;padding:22px;margin:20px 0}}.value{{font-size:30px;font-weight:700;color:#176487}}img{{width:100%;height:auto}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{text-align:left;padding:9px;border-bottom:1px solid #e0e7ec}}.scroll{{overflow:auto}}a{{color:#176487}}code{{background:#edf1f4;padding:2px 5px}}@media(max-width:700px){{.cards{{grid-template-columns:1fr}}main{{padding:24px 14px}}h1{{font-size:29px}}}}
</style><main><div class="tag">OFFLINE ANALYSIS · REAL CSV RECORDINGS · 2026-12-03</div>
<h1>IMU noise reduction with a Kalman filter</h1>
<p>Offline calibration and filtering of two real IMU recordings. Acceleration retains gravity and original disturbances remain available. The results establish reduced static variation; attitude fusion, position accuracy and hardware validation are outside this analysis.</p>
<div class="cards"><div class="card"><div class="value">940.97 s</div>Upright recording · 94,098 rows</div><div class="card"><div class="value">62.44 s</div>Inverted recording · 6,245 rows</div><div class="card"><div class="value">{pose:.2f}°</div>Measured separation of mean gravity directions</div></div>
<section><h2>What was implemented</h2><p>Six independent causal scalar Kalman filters, one for each acceleration and angular-rate channel. The state follows a random walk. Prediction increases covariance by <code>q × dt</code>; measurement update uses the fitted per-axis <code>R</code> and a Joseph covariance update. Every recording initializes independently from its first valid sample. Device timestamps drive the filter; PC arrival times are not used.</p>
<p>Calibration uses only the upright 10–110 s block. Gyro bias is subtracted; accelerometer means are retained. Parameters then stay frozen. A declared 0.10 s smoothing time constant sets q/R, giving about 0.23 s to reach 90% of a steady step. q is a response-tuning parameter, not an identified physical IMU bias random walk.</p>
<p>The recurrence is causal given frozen parameters. Early rows replayed with calibration from 10–110 s are offline processing, not an online calibration demonstration; evaluation uses later data. All axes share q/R and initial P/R, hence share the same gain trajectory. Per-axis R sets covariance and innovation scale.</p>
<p>Gyro bias [x, y, z]: <code>{html.escape(str(np.round(calibration['gyro_bias_dps'],6).tolist()))} deg/s</code>. Startup samples before a usable gravity reading are flagged and filtered outputs are blank; original rows are preserved.</p></section>
<section><h2>Measured static smoothing</h2><p>Evaluation windows: upright 120–280 s (separate from calibration), inverted 30–60 s. These windows were chosen after inspecting raw disturbances, not after optimizing filter scores. Standard deviation reduction measures smoothness, not ground-truth accuracy. Mean shift is filtered minus calibrated raw mean. Units follow the channel names.</p><div class="scroll">{table}</div></section>
{figures}
<section><h2>Interpretation and limits</h2><ul>
<li>The strongest upright disturbance is around 410.5 s; the inverted file also contains a disturbance near 21.6 s. Other smaller events remain in the CSV and overview. Filtering attenuates real impacts, so raw readings must remain available for landing/impact detection.</li>
<li>Mean acceleration magnitude differs between the two poses (roughly 9.43 versus 9.90 m/s²). Filtering cannot remove accelerometer bias or scale error. A six-face calibration and known mounting geometry are needed before claiming full accelerometer calibration.</li>
<li>The two gravity directions are separated by {pose:.3f}°, not forced to 180°. Static gravity cannot measure yaw or reconstruct the motion between separately recorded poses.</li>
<li>Allan deviation uses one continuous 10–280 s interval. It is an exploratory timescale plot; this short record does not establish a multi-component noise model. CNN/GA training or a Gauss-Markov augmented-state filter was not performed.</li>
<li>The matching acquisition source was found in <a href="https://github.com/YulSung950/Lunar_Hopper_Software/blob/0dedd97a358424df2ddbb55d0e0d21201ebc0c62/Arduino%20Code/IMU_Readings_only.ino">main/Arduino Code/IMU_Readings_only.ino</a> (internal name imu_readings.ino): AMG raw mode, 100 Hz, matching fields. It prints Adafruit getVector outputs directly, consistent with m/s² and deg/s. The exact firmware/library version flashed during the recordings remains unrecorded.</li>
<li>This is offline signal denoising. It does not estimate drift-free position, replace an attitude EKF, or validate physical robot control.</li></ul></section>
<section><h2>Sources and reproducibility</h2><p>Data source: <a href="https://github.com/YulSung950/Lunar_Hopper_Software/tree/{SOURCE_COMMIT}/IMU%20Readings">IMU-Record, pinned source commit</a>. Source CSV hashes, calibration, windows, audit and software versions are in <a href="summary.json">summary.json</a>. See <a href="metrics.csv">metrics.csv</a> and the filtered CSVs for numerical outputs.</p>
<p>Method references: <a href="https://www.douyin.com/video/7708718673376201994">Allan deviation and noise-model identifiability</a> and <a href="https://www.douyin.com/video/7706692043498413690">Kalman prediction and correction</a>, reviewed through archived notes. Their simulation performance numbers are not results for this sensor. See SOURCES.md for the adaptations.</p>
<p>Primary checks: <a href="https://github.com/ethz-asl/kalibr/wiki/IMU-Noise-Model">ETH Kalibr noise model</a>; <a href="https://www.analog.com/en/resources/app-notes/2020/07/22/16/49/an-1057.html">Analog Devices AN-1057, gravity and tilt</a>.</p>
<p>Reproduce from repository root: <code>python analysis/run_analysis.py</code>. Tests: <code>python -m unittest discover -s analysis -p test_*.py -v</code>.</p></section></main></html>'''
    (out / "report.html").write_text(doc, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "IMU Readings",
                        help="Directory containing the exact pinned source CSVs (hash-verified)")
    parser.add_argument("--output", type=Path, default=ROOT / "analysis" / "results")
    args = parser.parse_args()
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.top":False, "axes.spines.right":False})
    recordings, audits, sources = {}, {}, {}
    for name, filename in FILES.items():
        path = args.data_dir / filename
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != SOURCE_SHA256[name]:
            parser.error(f"Source hash mismatch for {filename}; this report requires the pinned "
                         "IMU-Record data. Use filter_csv.py for other recordings.")
        recordings[name], audits[name] = load_recording(path)
        sources[name] = {"filename":filename,"sha256":digest}
    args.output.mkdir(parents=True, exist_ok=True)
    calibration = calibrate(recordings["standing"], start=10, end=110, tau_s=.10)
    (args.output / "calibration.json").write_text(json.dumps(calibration, indent=2, allow_nan=False), encoding="utf-8")
    metric_rows = []
    for name, frame in recordings.items():
        recordings[name] = df = apply_filter(frame, calibration)
        df.to_csv(args.output / f"{name}_filtered.csv", index=False)
        metric_rows.extend(metrics_for(df, name))
        plot_noise(df, name, args.output)
        plot_overview(df, name, args.output)
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(args.output / "metrics.csv", index=False)
    summary = {"source_commit": SOURCE_COMMIT, "sources": sources, "audit":audits,
               "calibration":calibration, "holdout_windows_s":HOLDOUT,
               "disturbances":plot_bump(recordings,args.output),
               "pose_check":orientation_summary(recordings,args.output),
               "allan":plot_allan(recordings["standing"], args.output),
               "software":{"python":platform.python_version(), "numpy":np.__version__,
                           "pandas":pd.__version__, "matplotlib":matplotlib.__version__}}
    (args.output / "summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    build_report(args.output,summary,metrics)
    print(metrics[["recording","column","std_reduction_pct"]].to_string(index=False))
    print(f"Gravity separation: {summary['pose_check']['direction_separation_deg']}")
    print(f"Report: {args.output / 'report.html'}")


if __name__ == "__main__":
    main()
