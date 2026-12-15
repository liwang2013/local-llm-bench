import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx

from bench.__main__ import execute
from bench.catalog import catalog
from bench.checks import preflight, worker_settings
from bench.studio import command


class CheckTests(unittest.TestCase):
    @patch("bench.studio.subprocess.run")
    def test_cli_estimate_on_stderr(self, run):
        run.return_value = SimpleNamespace(returncode=0, stdout="", stderr="Estimated Total Memory: 9 GiB")
        self.assertEqual(command("lms", "load", "--estimate-only"), run.return_value.stderr)

    def test_worker_allowlist(self):
        worker = Mock()
        worker.cmdline.return_value = ["llama-server", "-ngl", "42", "--key", "private"]
        settings = worker_settings(worker)
        self.assertEqual(settings["gpu_layers"], "42")
        self.assertNotIn("private", str(settings))
        self.assertIsNone(settings["kv_precision_k"])

    @patch("bench.checks.probe", return_value={"rss": True})
    @patch("bench.checks.environment", return_value={"gguf_engine": "llama.cpp"})
    def test_unreachable_service_and_missing_files(self, *_):
        studio = Mock()
        studio.models.side_effect = httpx.ConnectError("offline")
        studio.listing.return_value = []
        with tempfile.TemporaryDirectory() as tmp:
            report = preflight(studio, catalog().values(), Path(tmp))
        self.assertIn("offline", report["errors"][0])
        self.assertEqual(report["unverified_weight_bytes"], 36652461632)
        self.assertEqual({m["status"] for m in report["models"].values()}, {"blocked"})

    @patch("builtins.print")
    @patch("bench.__main__.preflight")
    @patch("bench.__main__.smoke_one")
    def test_failure_does_not_hide_other_models(self, smoke, check, _):
        check.return_value = {
            "models": {k: {"status": "ready"} for k in "ABCD"}, "server": "test",
            "errors": [], "unverified_weight_bytes": 0, "disk_free_bytes": 1,
            "environment": {"chip": "test", "lm_studio": "test", "gguf_engine": "test"},
        }
        smoke.side_effect = ValueError("injected fault")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            args = SimpleNamespace(model=None, command="smoke", models_dir=Path(tmp))
            self.assertEqual(execute(Mock(), args, path), 1)
            report = json.loads(path.read_text())
        self.assertFalse(report["success"])
        self.assertEqual(smoke.call_count, 4)
        self.assertEqual({row["status"] for row in report["models"].values()}, {"failed"})
