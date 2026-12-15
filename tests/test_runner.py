import csv
import io
import json
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx

from bench.catalog import catalog
from bench.dataset import Case, load_dataset
from bench.journal import Journal
from bench.plan import SYSTEM_PROMPT, build_plan
from bench.runner import benchmark, run_case
from bench.stream import OPTIONS
from tests.test_stream import START, DELTA, END, wire


class RunTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.journal = Journal(self.root / "requests.jsonl", "test")
        self.case = Case("x", "test", "What is the code?", "exact", "private-key-123")
        self.worker = Mock(pid=1)
        self.worker.memory_info.return_value.rss = 1024

    def send(self, respond):
        with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(respond)) as client:
            return run_case(client, "demo", self.worker, self.case, ("A", "x", 1),
                            self.journal, SYSTEM_PROMPT)

    def test_prompt_isolation_and_stream_retry(self):
        requests = []

        def respond(req):
            payload = json.loads(req.content)
            self.assertEqual(payload["input"], self.case.prompt)
            self.assertEqual(payload["system_prompt"], SYSTEM_PROMPT)
            for forbidden in (self.case.expected, '"expected"', '"grader"', '"category"'):
                self.assertNotIn(forbidden, req.content.decode())
            requests.append(payload)
            events = [START, DELTA] if len(requests) == 1 else [START, DELTA, END]
            return httpx.Response(200, text=wire(*events))

        result = self.send(respond)
        self.assertEqual(result["attempt"], 2)
        self.assertFalse(result["correct"])
        self.assertEqual(result["measurement"]["text"], "OK")
        self.assertEqual(len(self.journal.results), 1)
        self.assertEqual(self.journal.attempts, 2)
        retry = self.journal.history[0]
        self.assertEqual(retry["partial_measurement"]["text"], "OK")
        self.assertIn("memory", retry)
        self.assertIsNone(retry["partial_measurement"]["ended_ns"])
        self.assertEqual(requests[0], requests[1])

    def test_sampling_temperature_reaches_native_chat(self):
        def respond(request):
            payload = json.loads(request.content)
            self.assertEqual(payload["temperature"], 0.7)
            self.assertEqual(payload["reasoning"], "off")
            self.assertEqual(payload["max_output_tokens"], 128)
            return httpx.Response(200, text=wire(START, DELTA, END))

        with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(respond)) as client:
            run_case(client, "demo", self.worker, self.case, ("A", "x", 1), self.journal,
                     SYSTEM_PROMPT, {**OPTIONS, "temperature": 0.7})
        self.assertEqual(self.journal.attempts, 1)

    def test_no_retry_for_bad_model_json(self):
        self.case = Case("x", "test", "Reply in JSON", "json", {"ok": True})
        result = self.send(lambda req: httpx.Response(200, text=wire(START, DELTA, END)))
        self.assertEqual(result["status"], "answered")
        self.assertFalse(result["correct"])
        self.assertEqual(self.journal.attempts, 1)

    def test_timeout_is_bounded(self):
        def timeout(req):
            raise httpx.ReadTimeout("injected timeout")

        self.assertEqual(self.send(timeout)["status"], "failed")
        self.assertEqual(self.journal.attempts, 2)
        self.assertEqual(len(self.journal.results), 1)

    @patch("bench.runner.preflight")
    @patch("bench.runner.find_worker")
    @patch("bench.runner.chat")
    def test_interrupted_run_and_completed_resume(self, chat, find, check):
        find.return_value = self.worker
        self.worker.cmdline.return_value = []
        check.side_effect = lambda *args: {"errors": [], "models": {}}
        studio = Mock()

        @contextmanager
        def loaded(model, record):
            yield "demo"

        studio.loaded = loaded
        args = SimpleNamespace(resume=False, models_dir=self.root)
        dataset = load_dataset()
        models = catalog()
        plan = build_plan(dataset, "quick", models)
        path = self.root / "run-01/manifest.json"
        answers = {q.prompt: json.dumps(q.expected) for q in dataset.cases.values()}

        def reply(client, instance, prompt, **kwargs):
            if chat.call_count == 4:
                raise KeyboardInterrupt
            return {"text": answers.get(prompt, "2"), "first_text_ms": 2, "elapsed_ms": 10,
                    "stats": {"tokens_per_second": 20}, "end_to_end_tokens_per_second": 10}

        chat.side_effect = reply
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                benchmark(studio, args, path, models, dataset, plan)
            self.assertEqual(json.loads(path.read_text())["finished"], 2)
            args.resume = True
            for _ in range(2):
                self.assertEqual(benchmark(studio, args, path, models, dataset, plan), 0)
        self.assertEqual(check.call_count, 2)
        report = json.loads(path.read_text())
        self.assertEqual((report["correct"], report["attempts"]), (12, 12))
        with path.with_name("summary.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([r["correct"] for r in rows], ["3"] * 4)
        self.assertEqual([r["median_tokens_per_second"] for r in rows], ["20.00"] * 4)
