import io
import json
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from bench.catalog import catalog
from bench.demo import demo
from bench.jobs import compare_jobs, lookup_job


class DemoTests(unittest.TestCase):
    def test_jobs_require_two_distinct_known_ids(self):
        self.assertEqual(lookup_job("J101")["office_days_per_week"], 2)
        self.assertEqual(compare_jobs(["J101", "J205"])["office_days_difference"], 2)
        for ids in (["J101"], ["J101", "J101"], ["J101", "J999"]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                compare_jobs(ids)

    @patch("bench.demo.compare_jobs", wraps=compare_jobs)
    @patch("bench.demo.MemorySampler")
    @patch("bench.demo.find_worker")
    @patch("bench.demo.chat")
    @patch("bench.demo.preflight")
    def test_demo_executes_only_a_valid_proposal(self, preflight, chat, find, sampler, tool):
        preflight.side_effect = lambda *args: {
            "errors": [], "models": {"D": {"status": "ready"}}, "environment": {},
        }
        find.return_value.cmdline.return_value = []
        sampler.return_value.__enter__.return_value.summary.return_value = {}

        @contextmanager
        def loaded(*args):
            yield "fake"

        studio = Mock(loaded=loaded)
        valid = {"tool": "compare_jobs", "arguments": {"job_ids": ["J101", "J205"]}}
        invalid = {**valid, "arguments": {**valid["arguments"], "extra": True}}
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            args = SimpleNamespace(models_dir=root, model="D", compare_run=None)
            for status, answer in ((0, valid), (1, invalid)):
                path = root / str(status) / "manifest.json"
                chat.return_value = {"text": json.dumps(answer)}
                self.assertEqual(demo(studio, args, path, catalog()), status)
                artifact = json.loads(path.read_text())
                self.assertEqual(artifact["status"], "failed" if status else "passed")
        tool.assert_called_once_with(["J101", "J205"])
