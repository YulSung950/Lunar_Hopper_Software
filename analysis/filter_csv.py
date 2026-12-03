"""Apply a previously frozen calibration to a new CSV with the same sensor schema."""
import argparse
import json
from pathlib import Path
from imu_kalman import load_recording, apply_filter


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--calibration", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.output.resolve() in (args.input.resolve(), args.calibration.resolve()):
        p.error("Output must not replace the input or calibration file.")
    if args.output.exists():
        p.error("Output already exists; choose a new output path.")
    data, audit = load_recording(args.input)
    calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
    result = apply_filter(data, calibration)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Saved {len(result)} rows to {args.output}; {audit['startup_invalid_rows']} startup rows flagged.")


if __name__ == "__main__":
    main()
