"""Prevent a report for new measurements from claiming pinned-source provenance."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class SourceProvenanceTests(unittest.TestCase):
    def test_report_rejects_different_data_before_writing_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "Standing still readings.csv").write_text("different measurements\n", encoding="utf-8")
            output = root / "results"
            result = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("run_analysis.py")),
                 "--data-dir", str(root), "--output", str(output)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("Source hash mismatch", result.stderr)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
