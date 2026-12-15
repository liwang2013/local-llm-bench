import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from bench.__main__ import main
from bench.catalog import catalog
from bench.dataset import load_dataset
from bench.plan import build_plan


class PlanTests(unittest.TestCase):
    def test_preset_counts(self):
        models = catalog()
        for dataset, counts in [(load_dataset(), [12, 96, 240]),
                                (load_dataset(Path("examples/custom.jsonl")), [8, 24, 40])]:
            for preset, count in zip(("quick", "standard", "full"), counts):
                plan = build_plan(dataset, preset, models)
                self.assertEqual(plan["planned"], count)
                self.assertEqual(plan, build_plan(dataset, preset, models))
                for r in plan["rounds"]:
                    self.assertCountEqual(r["cases"], plan["case_ids"])
                    self.assertCountEqual(r["models"], "ABCD")
        quick = build_plan(load_dataset(), "quick", models)
        self.assertEqual(quick["case_ids"], ["E1", "R1", "T2"])

    @patch("bench.__main__.httpx.Client")
    def test_no_connection_for_preview_or_validation(self, client):
        for args, expected in [
            (["validate"], "Valid: 12"), (["run", "--dry-run"], "Planned requests: 96"),
            (["run", "--dataset", "examples/custom.jsonl", "--dry-run"], "Planned requests: 24"),
        ]:
            with patch("sys.argv", ["bench", *args]), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main(), 0)
            self.assertIn(expected, out.getvalue())
        client.assert_not_called()

    @patch("bench.__main__.httpx.Client")
    def test_invalid_file_blocks_execution(self, client):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text("{}")
            for action in ["validate", "run"]:
                with patch("sys.argv", ["bench", action, "--dataset", str(path)]):
                    with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as ctx:
                        main()
                    self.assertNotEqual(ctx.exception.code, 0)
                    self.assertIn("line 1", err.getvalue())
        client.assert_not_called()
