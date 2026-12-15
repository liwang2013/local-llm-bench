import tempfile
import unittest
from pathlib import Path

from bench.journal import Journal, open_run


class JournalTests(unittest.TestCase):
    def test_interrupted_retry_and_partial_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "requests.jsonl"
            row = dict(model="A", case_id="E1", round=1, attempt=1, status="retry")
            Journal(path, "run").append(row)
            with path.open("ab") as file:
                file.write(b'{"partial":')
            restored = Journal(path, "run")
            self.assertEqual(restored.pending, {("A", "E1", 1)})
            self.assertFalse(restored.results)
            restored.append({**row, "attempt": 2, "status": "answered"})
            final = Journal(path, "run")
            self.assertEqual(len(final.results), 1)
            self.assertEqual(final.attempts, 2)
            self.assertFalse(final.pending)
            with self.assertRaises(ValueError):
                final.append(row)

    def test_resume_matches_the_entire_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "run-01/manifest.json"
            second = root / "run-02/manifest.json"
            plan = {"dataset": "v1", "options": {"temperature": 0}}
            open_run(first, plan, False)
            self.assertEqual(open_run(second, plan, True)[0], first)
            self.assertEqual(open_run(second, {**plan, "dataset": "v2"}, True)[0], second)
