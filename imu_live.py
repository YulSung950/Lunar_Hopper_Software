#!/usr/bin/env python3
"""Live raw/Kalman IMU display and recording, or hardware-free CSV replay.

Run: python imu_live.py --port COM5
Demo: python imu_live.py --replay "IMU Readings/Standing still readings.csv"
The serial wire format and Arduino firmware are unchanged. No commands are
sent to the board; opening its serial port may reset an Arduino automatically.
"""
from __future__ import annotations

import argparse
import csv
from collections import deque
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

from analysis.imu_kalman import CSV_COLUMNS, SIGNAL_COLUMNS
from analysis.imu_stream import StreamingIMUFilter, load_calibration

ROOT = Path(__file__).resolve().parent
SERIAL_COLUMNS = ("time_s",) + SIGNAL_COLUMNS
EXTRA_COLUMNS = tuple(c + suffix for c in SIGNAL_COLUMNS for suffix in ("_calibrated", "_kf")) + (
    "valid_sample", "startup_invalid", "innovation_score", "disturbance_flag",
    "segment_id", "filter_status", "filter_reset", "reset_reason",
)


class SerialCSVParser:
    """Parse bounded serial lines across arbitrary read boundaries.

    Headers are mandatory, checked every time, and delivered as reset events.
    Bad rows never reach the filter. Host timestamps describe arrival only.
    """

    def __init__(self, max_line_bytes=4096):
        self.buffer = bytearray()
        self.discarding = False
        self.max_line_bytes = max_line_bytes
        self.have_header = False
        self.bad_rows = 0

    def feed(self, chunk: bytes, pc_time: str | None = None) -> list[dict]:
        if not isinstance(chunk, (bytes, bytearray)):
            raise TypeError("Serial chunks must be bytes.")
        timestamp = pc_time or datetime.now().isoformat(timespec="milliseconds")
        events = []
        for byte in chunk:
            if self.discarding:
                if byte == 10:
                    self.discarding = False
                continue
            if byte != 10:
                self.buffer.append(byte)
                if len(self.buffer) > self.max_line_bytes:
                    self.buffer.clear()
                    self.discarding = True
                    self.bad_rows += 1
                continue
            raw = bytes(self.buffer)
            self.buffer.clear()
            try:
                line = raw.decode("utf-8").strip()
            except UnicodeDecodeError:
                self.bad_rows += 1
                continue
            if not line:
                continue
            if line.startswith("#"):
                events.append({"type": "message", "text": line})
                continue
            fields = tuple(p.strip() for p in line.split(","))
            if fields[0] == "time_s":
                if fields != SERIAL_COLUMNS:
                    # Deliver earlier samples from this same chunk before the
                    # recorder stops. Raising here would silently lose them.
                    self.have_header = False
                    events.append({"type": "error", "message": "Unexpected IMU serial header; expected " + ",".join(SERIAL_COLUMNS)})
                    return events
                self.have_header = True
                events.append({"type": "header"})
                continue
            if not self.have_header:
                continue
            try:
                values = [float(p) for p in fields]
                if len(values) != len(SERIAL_COLUMNS) or not all(math.isfinite(v) for v in values) or values[0] < 0:
                    raise ValueError
            except ValueError:
                self.bad_rows += 1
                continue
            events.append({"type": "sample", "pc_time": timestamp, **dict(zip(SERIAL_COLUMNS, values))})
        return events


def replay_events(path: Path):
    """Stream original-schema CSV rows through the same per-sample filter path."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != CSV_COLUMNS:
            raise ValueError("Replay requires an original-schema raw CSV, not an augmented filtered CSV.")
        yield {"type": "header"}
        for row_number, row in enumerate(reader, start=2):
            try:
                values = [float(row[c]) for c in SERIAL_COLUMNS]
                if not all(math.isfinite(v) for v in values) or values[0] < 0 or None in row:
                    raise ValueError
            except (ValueError, TypeError, KeyError):
                raise ValueError(f"Invalid replay row {row_number}; raw file was not changed.") from None
            yield {"type": "sample", "pc_time": row["pc_time"], **dict(zip(SERIAL_COLUMNS, values))}


def find_arduino_port(ports):
    hints = ("usbserial", "usbmodem", "arduino", "ch340", "ch341", "ftdi", "ttyusb", "ttyacm")
    matches = []
    for port in ports:
        description = f"{port.device} {port.description} {port.manufacturer or ''}".lower()
        if "bluetooth" not in description and any(hint in description for hint in hints):
            matches.append(port.device)
    if len(matches) != 1:
        raise ValueError("Specify --port explicitly: " + (", ".join(matches) if matches else "no unique Arduino port found"))
    return matches[0]


class LivePlot:
    """Bounded recent history; plotting is slower than acquisition by design."""

    def __init__(self, interactive=True):
        import matplotlib
        if not interactive:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self.plt = plt
        self.interactive = interactive
        self.history = deque(maxlen=6000)
        self.segment = None
        self.closed = False
        if interactive:
            plt.ion()
        self.fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
        self.axes = [axes[i, j] for j in range(2) for i in range(3)]
        self.lines = []
        colors = ["#1d70a2", "#d66a32", "#3c8d6b"]
        for i, (ax, column) in enumerate(zip(self.axes, SIGNAL_COLUMNS)):
            raw, = ax.plot([], [], color="#a7b3c2", lw=.9, label="Raw")
            filtered, = ax.plot([], [], color=colors[i % 3], lw=1.5, label="Kalman")
            self.lines.append((raw, filtered))
            unit = "m/s²" if i < 3 else "deg/s"
            ax.set_ylabel(f"{'Acceleration' if i < 3 else 'Gyro'} {'xyz'[i % 3]} ({unit})")
            ax.grid(alpha=.2)
            ax.legend(loc="upper right", fontsize=8)
        for ax in axes[-1]:
            ax.set_xlabel("Device time (s)")
        self.title = self.fig.suptitle("Waiting for IMU readings | gray: raw; color: Kalman")
        self.fig.tight_layout(rect=(0, 0, 1, .95))
        self.fig.canvas.mpl_connect("close_event", lambda _: setattr(self, "closed", True))
        self.fig.canvas.mpl_connect("key_press_event", self._key)

    def _key(self, event):
        if event.key == "q":
            self.closed = True

    def add(self, row):
        if self.segment != row["segment_id"]:
            self.history.clear()
            self.segment = row["segment_id"]
        self.history.append(row)

    def draw(self, label):
        if self.history:
            latest = self.history[-1]["time_s"]
            rows = [r for r in self.history if r["time_s"] >= latest - 20]
            times = [r["time_s"] for r in rows]
            for i, column in enumerate(SIGNAL_COLUMNS):
                self.lines[i][0].set_data(times, [r[column] for r in rows])
                self.lines[i][1].set_data(times, [r[column + "_kf"] for r in rows])
                self.axes[i].relim()
                self.axes[i].autoscale_view(scalex=False)
                self.axes[i].set_xlim(max(0, latest - 20), max(20, latest))
            self.title.set_text(label)
        if self.interactive and not self.closed:
            self.plt.pause(.001)

    def save(self, path):
        self.fig.savefig(path, dpi=140)

    def close(self):
        self.plt.close(self.fig)


def run(args, serial_factory=None, list_ports=None) -> dict:
    """One recorder session. Serial is injectable for hardware-free acceptance tests."""
    calibration = load_calibration(args.calibration)
    stream = StreamingIMUFilter(calibration, apply_gyro_bias=args.apply_gyro_bias)
    wire = SerialCSVParser()
    serial_connection = None
    reader = None
    mode = "replay" if args.replay else "serial"
    if args.replay:
        reader = iter(replay_events(args.replay))
    else:
        if serial_factory is None:
            try:
                import serial
                import serial.tools.list_ports
            except ImportError:
                raise ValueError("Install dependencies first: python -m pip install -r requirements-live.txt") from None
            serial_factory = serial.Serial
            list_ports = serial.tools.list_ports.comports
        port = args.port or find_arduino_port(list_ports())

    folder = args.folder.expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    label = "".join(c if c.isalnum() or c in "-_" else "_" for c in args.name) or "imu"
    stem = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f") + "_" + label
    paths = {name: folder / (stem + suffix) for name, suffix in
             (("raw", "_raw.csv"), ("filtered", "_filtered.csv"), ("metadata", "_metadata.json"))}
    if args.snapshot and args.snapshot.exists():
        raise ValueError("Snapshot already exists; choose a new path.")
    metadata = {
        "mode": mode, "hardware_connected": False,
        "source": str(args.replay) if args.replay else port,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "apply_gyro_bias": args.apply_gyro_bias, "calibration": calibration,
        "recorded_rows": 0, "valid_filtered_rows": 0, "parser_bad_rows": 0,
        "segments": 0, "stop_reason": "running", "files": {k: str(v) for k, v in paths.items()},
    }
    plot = None
    started = last_sample = next_draw = time.monotonic()
    previous_replay_t = None
    have_header = False
    metadata_reserved = False
    print("Replay mode: no hardware connected." if args.replay else "Starting IMU recording.")
    print("Gyro offset correction: " + ("saved bias applied" if args.apply_gyro_bias else "off (smoothing only)"))
    print("Raw CSV: " + str(paths["raw"]))
    print("Filtered CSV: " + str(paths["filtered"]))
    try:
        # Reserve the receipt too: an existing run must never be overwritten,
        # including when output-file setup fails before opening the port.
        with paths["metadata"].open("x", encoding="utf-8"):
            pass
        metadata_reserved = True
        # Exclusive creation preserves any earlier recording even with a name collision.
        with paths["raw"].open("x", newline="", encoding="utf-8") as raw_file, paths["filtered"].open("x", newline="", encoding="utf-8") as filtered_file:
            raw_writer = csv.DictWriter(raw_file, fieldnames=CSV_COLUMNS)
            filtered_writer = csv.DictWriter(filtered_file, fieldnames=CSV_COLUMNS + EXTRA_COLUMNS)
            raw_writer.writeheader()
            filtered_writer.writeheader()
            if not args.no_plot or args.snapshot:
                plot = LivePlot(interactive=not args.no_plot)
            if reader is None:
                # Reads only. Opening the port may reset an Arduino automatically.
                serial_connection = serial_factory(port, args.baud, timeout=.05)
                metadata["hardware_connected"] = True
                print("Connected. Raw and Kalman values are recorded together.")
            started = last_sample = next_draw = time.monotonic()
            while True:
                now = time.monotonic()
                if args.seconds and now - started >= args.seconds:
                    metadata["stop_reason"] = "duration_reached"
                    break
                if plot and plot.closed:
                    metadata["stop_reason"] = "window_closed"
                    break
                if reader is not None:
                    try:
                        events = [next(reader)]
                    except StopIteration:
                        metadata["stop_reason"] = "replay_complete"
                        break
                else:
                    events = wire.feed(serial_connection.read(min(65536, serial_connection.in_waiting) or 1))
                for event in events:
                    if event["type"] == "error":
                        raise ValueError(event["message"])
                    if event["type"] == "message":
                        print(event["text"])
                        continue
                    if event["type"] == "header":
                        if have_header:
                            stream.reset(reason="header_reset")
                        have_header = True
                        continue
                    sample_t = event["time_s"]
                    if reader is not None and args.replay_speed > 0 and previous_replay_t is not None:
                        wait = max(0, sample_t - previous_replay_t) / args.replay_speed
                        deadline = time.monotonic() + wait
                        while time.monotonic() < deadline:
                            if args.seconds and time.monotonic() - started >= args.seconds:
                                break
                            if plot:
                                plot.draw("CSV replay | gray: raw; color: Kalman")
                                if plot.closed:
                                    break
                            time.sleep(min(.01, max(0, deadline - time.monotonic())))
                        if ((args.seconds and time.monotonic() - started >= args.seconds)
                                or (plot and plot.closed)):
                            break
                    previous_replay_t = sample_t
                    filtered = stream.process(sample_t, [event[c] for c in SIGNAL_COLUMNS])
                    raw = {c: event[c] for c in CSV_COLUMNS}
                    raw_writer.writerow(raw)
                    row = {**raw, **filtered}
                    # CSV has blank estimates for invalid startup/duplicate rows.
                    filtered_writer.writerow({c: ("" if isinstance(row[c], float) and not math.isfinite(row[c]) else row[c])
                                              for c in CSV_COLUMNS + EXTRA_COLUMNS})
                    metadata["recorded_rows"] += 1
                    metadata["valid_filtered_rows"] += int(filtered["valid_sample"])
                    metadata["segments"] = max(metadata["segments"], filtered["segment_id"] + 1)
                    last_sample = time.monotonic()
                    if plot:
                        plot.add(row)
                    if metadata["recorded_rows"] % 100 == 0:
                        raw_file.flush()
                        filtered_file.flush()
                now = time.monotonic()
                if plot and now >= next_draw:
                    status = "waiting for readings" if not plot.history else plot.history[-1]["filter_status"]
                    plot.draw(f"{mode.title()} | gray: raw; color: Kalman | {metadata['recorded_rows']} rows | {status}")
                    next_draw = now + .1
                if reader is None and now - last_sample >= args.idle_timeout:
                    raise TimeoutError("No valid IMU samples received before the idle timeout; check wiring, firmware and baud rate.")
            if not metadata["recorded_rows"]:
                raise ValueError("No IMU data was recorded.")
    except KeyboardInterrupt:
        metadata["stop_reason"] = "interrupted"
    except Exception as exc:
        metadata["stop_reason"] = "error"
        metadata["error"] = str(exc)
        raise
    finally:
        if serial_connection:
            serial_connection.close()
        metadata["parser_bad_rows"] = wire.bad_rows
        metadata["elapsed_wall_s"] = time.monotonic() - started
        if metadata_reserved:
            paths["metadata"].write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
        if plot:
            plot.draw(f"{mode.title()} complete | gray: raw; color: Kalman | {metadata['recorded_rows']} rows")
            if args.snapshot:
                args.snapshot.parent.mkdir(parents=True, exist_ok=True)
                plot.save(args.snapshot)
            plot.close()
        print(f"Saved {metadata['recorded_rows']} rows; {metadata['valid_filtered_rows']} have filter estimates.")
        print("Run details: " + str(paths["metadata"]))
    return metadata


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--port", help="Serial port, e.g. COM5 or /dev/ttyACM0; auto-detect only if unique")
    source.add_argument("--replay", type=Path, help="Replay a raw CSV instead of opening hardware")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--name", default="live")
    parser.add_argument("--folder", type=Path, default=Path.home() / "Downloads" / "imu_readings")
    parser.add_argument("--seconds", type=float, default=0, help="Stop after this many wall-clock seconds; 0 means unlimited")
    parser.add_argument("--calibration", type=Path, default=ROOT / "analysis" / "results" / "calibration.json")
    parser.add_argument("--apply-gyro-bias", action="store_true", help="Also subtract the saved gyro bias; default only smooths")
    parser.add_argument("--no-plot", action="store_true", help="Record without opening a graph window")
    parser.add_argument("--snapshot", type=Path, help="Save the final recent-history plot to a new PNG")
    parser.add_argument("--replay-speed", type=float, default=0, help="Replay pacing: 0 fastest, 1 real time, 2 twice as fast")
    parser.add_argument("--idle-timeout", type=float, default=10, help="Seconds without a valid serial sample before stopping")
    return parser


def main(argv=None):
    parser = argument_parser()
    args = parser.parse_args(argv)
    if (not all(math.isfinite(v) for v in [args.seconds, args.replay_speed, args.idle_timeout])
            or args.seconds < 0 or args.replay_speed < 0 or args.idle_timeout <= 0 or args.baud <= 0):
        parser.error("Timing values must be finite and nonnegative; baud and idle timeout must be positive.")
    try:
        run(args)
    except Exception as exc:
        print(f"IMU recorder stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
