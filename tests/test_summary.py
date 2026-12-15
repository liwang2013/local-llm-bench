import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from bench.__main__ import execute
from bench.summary import benchmark_summary, metrics


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "status": "passed",
            "warmup": {"stats": {"tokens_per_second": 99}},
            "measurement": {
                "text": "OK",
                "first_text_ms": 300,
                "elapsed_ms": 400,
                "stats": {"tokens_per_second": 15.376},
                "end_to_end_tokens_per_second": 5,
            },
            "memory": {"peak_rss_bytes": 8 * 2**30},
        }

    def test_unavailable_rates_and_zero(self):
        result = self.row["measurement"]
        result["stats"].clear()
        result["end_to_end_tokens_per_second"] = None
        self.assertEqual(metrics(self.row)[2:4], ("N/A", "N/A"))
        result["stats"]["tokens_per_second"] = 0
        self.assertEqual(metrics(self.row)[2:4], ("0.00", "N/A"))

    def test_no_rates_for_failed_or_blocked_checks(self):
        for status in ("failed", "blocked"):
            self.assertEqual(metrics({**self.row, "status": status}), ("N/A",) * 5)

    @patch("bench.__main__.preflight")
    @patch("bench.__main__.smoke_one")
    def test_cli_and_csv_share_the_measured_values(self, smoke, preflight):
        preflight.return_value = {
            "models": {"A": {"status": "ready"}}, "server": "test",
            "errors": [], "unverified_weight_bytes": 0, "disk_free_bytes": 1,
            "environment": {"chip": "test", "lm_studio": "test", "gguf_engine": "test"},
        }
        smoke.side_effect = lambda studio, model, root, row: row.update(self.row)
        args = SimpleNamespace(model="A", command="smoke", models_dir=Path("."))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(execute(Mock(), args, Path(tmp) / "manifest.json"), 0)
            with (Path(tmp) / "summary.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["tokens_per_second"], "15.38")
        self.assertEqual(rows[0]["end_to_end_tokens_per_second"], "5.00")
        live, table = stdout.getvalue().split("Smoke summary")
        self.assertIn("TPS 15.38 | E2E TPS 5.00", live)
        self.assertIn("TPS E2E TPS", " ".join(table.split()))
        self.assertIn("15.38 5.00", " ".join(table.split()))

    def test_benchmark_includes_incorrect_responses_but_excludes_failures(self):
        plan = {"case_ids": ["x", "y", "z"], "rounds": [{}], "preset": "quick",
                "weights": {"A": {"filename": "fake.gguf"}}}
        good = {**self.row, "status": "answered", "model": "A", "attempt": 1, "correct": True}
        wrong = {**good, "correct": False, "attempt": 2,
                 "measurement": {**good["measurement"], "elapsed_ms": 200}}
        failed = {"status": "failed", "model": "A", "attempt": 1}
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp) / "summary.csv"
            benchmark_summary(plan, [good, wrong, failed], path)
            with path.open(newline="") as file:
                row = next(csv.DictReader(file))
        self.assertEqual(float(row["accuracy"]), 1/3)
        self.assertEqual(row["median_elapsed_ms"], "300.0")
        self.assertEqual((row["failed"], row["retries"], row["answered"]), ("1", "1", "2"))
