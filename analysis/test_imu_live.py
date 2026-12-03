"""Serial framing tests; these run without opening a hardware port."""
from pathlib import Path
from collections import deque
from contextlib import redirect_stdout
from datetime import datetime as RealDatetime
import csv
import io
import json
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from imu_live import SerialCSVParser, argument_parser, run
from analysis.imu_kalman import SIGNAL_COLUMNS


HEADER = ",".join(["time_s", *SIGNAL_COLUMNS])
LINE = "0.01,0.1,-0.2,9.81,0.4,-0.3,0.2"
PC_TIME = "2026-12-03T12:34:56.789"


class SerialParserTests(unittest.TestCase):
    def test_arbitrary_byte_boundaries_do_not_change_parsed_samples(self):
        payload = (HEADER + "\r\n" + LINE + "\r\n").encode("ascii")
        reference = SerialCSVParser().feed(payload, pc_time=PC_TIME)
        parser = SerialCSVParser()
        fragmented = []
        for byte in payload:
            fragmented.extend(parser.feed(bytes([byte]), pc_time=PC_TIME))
        self.assertEqual(fragmented, reference)
        self.assertEqual([e["type"] for e in fragmented], ["header", "sample"])
        sample = fragmented[-1]
        self.assertEqual(sample["pc_time"], PC_TIME)
        self.assertEqual(sample["time_s"], .01)
        self.assertEqual([sample[c] for c in SIGNAL_COLUMNS], [.1, -.2, 9.81, .4, -.3, .2])

    def test_incomplete_final_line_waits_for_its_newline(self):
        parser = SerialCSVParser()
        events = parser.feed((HEADER + "\n" + LINE).encode(), pc_time=PC_TIME)
        self.assertEqual([e["type"] for e in events], ["header"])
        events = parser.feed(b"\n", pc_time=PC_TIME)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "sample")

    def test_repeated_header_is_an_event_in_serial_order(self):
        parser = SerialCSVParser()
        payload = "# BNO055 found\n" + HEADER + "\n" + LINE + "\n" + HEADER + "\n" + LINE + "\n"
        events = parser.feed(payload.encode(), pc_time=PC_TIME)
        self.assertEqual([e["type"] for e in events], ["message", "header", "sample", "header", "sample"])
        self.assertIn("BNO055 found", events[0]["text"])

    def test_numeric_data_before_header_is_not_guessed(self):
        parser = SerialCSVParser()
        self.assertEqual(parser.feed((LINE + "\n").encode(), pc_time=PC_TIME), [])
        events = parser.feed((HEADER + "\n" + LINE + "\n").encode(), pc_time=PC_TIME)
        self.assertEqual([e["type"] for e in events], ["header", "sample"])

    def test_nonfinite_malformed_and_truncated_rows_are_skipped(self):
        parser = SerialCSVParser()
        parser.feed((HEADER + "\n").encode())
        bad = ["0.01,0.1,-0.2,9.81,nan,-0.3,0.2",
               "0.01,0.1,-0.2,9.81,0.4,inf,0.2",
               "nan,0.1,-0.2,9.81,0.4,-0.3,0.2",
               "0.01,0.1,-0.2,9.81,0.4,wrong,0.2",
               "0.01,0.1,-0.2", "0.01,0.1,-0.2,9.81,0.4,-0.3,0.2,extra"]
        events = parser.feed(("\n".join(bad) + "\n" + LINE + "\n").encode(), pc_time=PC_TIME)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "sample")
        self.assertEqual(parser.bad_rows, len(bad))

    def test_mismatched_sensor_schema_emits_error_instead_of_guessing_columns(self):
        headers = ["time_s," + ",".join(reversed(SIGNAL_COLUMNS)),
                   HEADER.replace("gyro_x_dps", "gyro_x_rads"), HEADER + ",temperature"]
        for header in headers:
            with self.subTest(header=header):
                events = SerialCSVParser().feed((header + "\n").encode())
                self.assertEqual([e["type"] for e in events], ["error"])
                self.assertIn("Unexpected IMU serial header", events[0]["message"])

    def test_oversized_partial_line_is_discarded_then_parser_recovers(self):
        parser = SerialCSVParser()
        parser.feed((HEADER + "\n").encode())
        # More than the declared 4096-byte line bound, split across chunks.
        self.assertEqual(parser.feed(b"0.01," + b"9" * 3000), [])
        self.assertEqual(parser.feed(b"9" * 3000), [])
        events = parser.feed((",0,0,0,0,0\n" + LINE + "\n").encode(), pc_time=PC_TIME)
        self.assertEqual([e["type"] for e in events], ["sample"])
        self.assertEqual(parser.bad_rows, 1)
        self.assertEqual(events[0]["accel_z_mps2"], 9.81)

    def test_empty_chunks_and_blank_lines_do_not_create_samples(self):
        parser = SerialCSVParser()
        self.assertEqual(parser.feed(b""), [])
        self.assertEqual(parser.feed(b"\r\n\n"), [])
        events = parser.feed((HEADER + "\n\n" + LINE + "\n\n").encode(), pc_time=PC_TIME)
        self.assertEqual([e["type"] for e in events], ["header", "sample"])


class FakeSerial:
    """Chunked receive stream. Any attempt to transmit fails this test."""

    def __init__(self, chunks):
        self.chunks = deque(chunks)
        self.closed = False
        self.write_calls = 0

    @property
    def in_waiting(self):
        return len(self.chunks[0]) if self.chunks and isinstance(self.chunks[0], bytes) else 1

    def read(self, size):
        if self.chunks:
            chunk = self.chunks.popleft()
            if isinstance(chunk, Exception):
                raise chunk
            if len(chunk) > size:
                self.chunks.appendleft(chunk[size:])
                return chunk[:size]
            return chunk
        time.sleep(.001)
        return b""

    def write(self, data):
        self.write_calls += 1
        raise AssertionError("The recorder must not send commands to the board.")

    def close(self):
        self.closed = True


class SerialSessionTests(unittest.TestCase):
    def args(self, folder, *extra):
        return argument_parser().parse_args([
            "--port", "COM_TEST", "--no-plot", "--folder", str(folder), "--name", "unit",
            "--seconds", ".04", "--idle-timeout", ".2", *extra,
        ])

    def test_session_records_raw_and_filtered_rows_with_header_reset(self):
        payload = (HEADER + "\n0,0,0,0,0,0,0\n"
                   ".01,0,0,9.81,.4,-.3,.2\n"
                   ".02,1,0,9.81,.4,-.3,.2\n"
                   ".02,99,0,9.81,.4,-.3,.2\n"
                   ".025,nan,0,9.81,.4,-.3,.2\n" + HEADER +
                   "\n.03,0,0,-9.81,.4,-.3,.2\n").encode()
        serial = FakeSerial([payload[:11], payload[11:117], payload[117:]])
        opened = []

        def factory(port, baud, timeout):
            opened.append((port, baud, timeout))
            return serial

        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            metadata = run(self.args(folder), serial_factory=factory)
            self.assertEqual(opened, [("COM_TEST", 115200, .05)])
            self.assertTrue(serial.closed)
            self.assertEqual(serial.write_calls, 0)
            self.assertEqual(metadata["recorded_rows"], 5)
            self.assertEqual(metadata["valid_filtered_rows"], 3)
            self.assertEqual(metadata["parser_bad_rows"], 1)
            self.assertEqual(metadata["segments"], 2)
            self.assertEqual(metadata["stop_reason"], "duration_reached")
            with Path(metadata["files"]["raw"]).open(newline="", encoding="utf-8") as handle:
                raw_reader = csv.DictReader(handle)
                raw = list(raw_reader)
                self.assertEqual(raw_reader.fieldnames, ["pc_time", "time_s", *SIGNAL_COLUMNS])
            with Path(metadata["files"]["filtered"]).open(newline="", encoding="utf-8") as handle:
                filtered = list(csv.DictReader(handle))
            self.assertEqual(len(raw), len(filtered))
            self.assertEqual(float(raw[3]["accel_x_mps2"]), 99.)
            self.assertEqual(filtered[0]["accel_z_mps2_kf"], "")
            self.assertEqual(filtered[3]["filter_status"], "duplicate_time")
            self.assertEqual(filtered[3]["accel_x_mps2_kf"], "")
            self.assertEqual(filtered[-1]["segment_id"], "1")
            self.assertEqual(float(filtered[-1]["accel_z_mps2_kf"]), -9.81)
            self.assertEqual(float(filtered[-1]["gyro_x_dps_kf"]), .4)
            saved = json.loads(Path(metadata["files"]["metadata"]).read_text(encoding="utf-8"))
            self.assertEqual(saved["recorded_rows"], 5)
            self.assertFalse(saved["apply_gyro_bias"])

    def test_disconnect_closes_port_and_keeps_completed_rows_and_error_metadata(self):
        serial = FakeSerial([(HEADER + "\n" + LINE + "\n").encode(), OSError("simulated disconnect")])
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(OSError, "simulated disconnect"):
                run(self.args(folder), serial_factory=lambda *a, **k: serial)
            self.assertTrue(serial.closed)
            self.assertEqual(serial.write_calls, 0)
            metadata = json.loads(next(Path(folder).glob("*_metadata.json")).read_text(encoding="utf-8"))
            self.assertEqual(metadata["stop_reason"], "error")
            self.assertIn("simulated disconnect", metadata["error"])
            self.assertEqual(metadata["recorded_rows"], 1)
            with Path(metadata["files"]["raw"]).open(newline="", encoding="utf-8") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 1)

    def test_idle_serial_timeout_does_not_report_success_or_leave_port_open(self):
        serial = FakeSerial([(HEADER + "\n").encode()])
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            with self.assertRaises(TimeoutError):
                run(self.args(folder, "--seconds", "0", "--idle-timeout", ".02"),
                    serial_factory=lambda *a, **k: serial)
            self.assertTrue(serial.closed)
            self.assertEqual(serial.write_calls, 0)
            metadata = json.loads(next(Path(folder).glob("*_metadata.json")).read_text(encoding="utf-8"))
            self.assertEqual(metadata["stop_reason"], "error")
            self.assertEqual(metadata["recorded_rows"], 0)

    def test_output_setup_failure_never_leaves_an_open_serial_port(self):
        serial = FakeSerial([])
        opened = []

        def factory(*args, **kwargs):
            opened.append(True)
            return serial

        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            invalid_folder = Path(folder) / "already-a-file"
            invalid_folder.write_text("must remain untouched", encoding="utf-8")
            with self.assertRaises(OSError):
                run(self.args(invalid_folder), serial_factory=factory)
            self.assertTrue(not opened or serial.closed)
            self.assertEqual(invalid_folder.read_text(encoding="utf-8"), "must remain untouched")

    def test_bad_header_keeps_earlier_valid_rows_from_the_same_serial_chunk(self):
        # One read contains a valid record followed by an incompatible firmware header.
        # The valid prefix must be written before the recorder fails closed.
        bad_header = HEADER.replace("gyro_x_dps", "gyro_x_rads")
        serial = FakeSerial([(HEADER + "\n" + LINE + "\n" + bad_header + "\n" + LINE + "\n").encode()])
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "Unexpected IMU serial header"):
                run(self.args(folder), serial_factory=lambda *a, **k: serial)
            self.assertTrue(serial.closed)
            metadata = json.loads(next(Path(folder).glob("*_metadata.json")).read_text(encoding="utf-8"))
            self.assertEqual(metadata["stop_reason"], "error")
            self.assertEqual(metadata["recorded_rows"], 1)
            for kind in ["raw", "filtered"]:
                with Path(metadata["files"][kind]).open(newline="", encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), 1)
                self.assertEqual(float(rows[0]["accel_z_mps2"]), 9.81)

    def test_filename_collision_preserves_existing_metadata_without_opening_serial(self):
        fixed = RealDatetime(2026, 12, 3, 12, 30, 0, 123456)

        class FixedDatetime:
            @staticmethod
            def now(tz=None):
                return fixed.replace(tzinfo=tz)

        opened = []

        def factory(*args, **kwargs):
            opened.append(True)
            return FakeSerial([])

        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            existing = Path(folder) / (fixed.strftime("%Y-%m-%d_%H%M%S_%f") + "_unit_metadata.json")
            original = '{"original_run":"keep me unchanged"}\n'
            existing.write_text(original, encoding="utf-8")
            with patch("imu_live.datetime", FixedDatetime), self.assertRaises(FileExistsError):
                run(self.args(folder), serial_factory=factory)
            self.assertEqual(opened, [])
            self.assertEqual(existing.read_text(encoding="utf-8"), original)
            self.assertEqual(list(Path(folder).glob("*_raw.csv")), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
