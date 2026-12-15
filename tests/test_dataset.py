import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from bench.dataset import builtin_path, load_dataset


class DatasetTests(unittest.TestCase):
    def test_builtin(self):
        dataset = load_dataset()
        self.assertTrue(dataset.builtin)
        self.assertEqual(dataset.sha256, hashlib.sha256(builtin_path().read_bytes()).hexdigest())
        self.assertEqual(Counter(case.category for case in dataset.cases.values()), {
            "extraction": 3, "reasoning": 3, "tool_calling": 3, "error_handling": 3,
        })

    def test_custom(self):
        dataset = load_dataset(Path("examples/custom.jsonl"))
        self.assertFalse(dataset.builtin)
        self.assertEqual(list(dataset.cases), ["C1", "C2"])

    def test_line_errors(self):
        valid = dict(id="x", category="misc", prompt="Say yes", grader="exact", expected="yes")
        row = json.dumps(valid).encode()
        bad_rows = [
            (row, "duplicate id"), (b"\xff", "utf-8"), (b"{", "Expecting"),
            (b"{}", "missing id"), (b"[]", "JSON object"), (b"", "Expecting"),
            (b'{"id":1,"id":2}', "duplicate JSON key"),
            (json.dumps({**valid, "id": " "}).encode(), "non-empty"),
            (json.dumps({**valid, "grader": "python"}).encode(), "unknown grader"),
            (json.dumps({**valid, "grader": "tool_call"}).encode(), "arguments"),
            (json.dumps({**valid, "expected": None}).encode(), "string"),
            (json.dumps({**valid, "grader": "numeric", "expected": True}).encode(), "number"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cases.jsonl"
            path.touch()
            with self.assertRaisesRegex(ValueError, "line 1: empty"):
                load_dataset(path)
            for bad, reason in bad_rows:
                with self.subTest(bad=bad):
                    path.write_bytes(row + b"\n" + bad + b"\n")
                    with self.assertRaisesRegex(ValueError, f"line 2: .*{reason}"):
                        load_dataset(path)
