import json
import unittest
from pathlib import Path

from bench.dataset import Case, load_dataset
from bench.grading import agreement, grade


class GradingTests(unittest.TestCase):
    def test_replay_answer_keys(self):
        for dataset in [load_dataset(), load_dataset(Path("examples/custom.jsonl"))]:
            for case in dataset.cases.values():
                with self.subTest(id=case.id):
                    text = case.expected if case.grader == "exact" else json.dumps(case.expected)
                    self.assertTrue(grade(case, text)[0])

    def test_tool_name_and_arguments(self):
        case = load_dataset().cases["T2"]
        good = '{"arguments":{"job_ids":["J101","J205"]},"tool":"compare_jobs"}'
        self.assertTrue(grade(case, good)[0])
        for bad in [good.replace("J101", "J000"), good.replace("compare_jobs", "lookup_job"),
                    good.replace("J101", "J205"), good + " done", "~~~" + good + "~~~",
                    '{"extra":true,' + good[1:], '{"tool":"wrong",' + good[1:]]:
            with self.subTest(bad=bad):
                self.assertFalse(grade(case, bad)[0])

    def test_tool_rejects_undeclared_argument(self):
        case = load_dataset().cases["T2"]
        answer = {"tool": "compare_jobs", "arguments": {
            "job_ids": ["J101", "J205"], "comparison_criterion": "remote work policies",
        }}
        self.assertEqual(grade(case, json.dumps(answer)), (False, "Answer mismatch"))

    def test_strict_json(self):
        case = Case("j", "test", "Reply", "json", {"a": [1, 2]})
        self.assertTrue(grade(case, ' { "a": [1, 2] } ')[0])
        for bad in ['{"a":[true,2]}', '{"a":[2,1]}', '{"a":[1,2],"b":null}',
                    '{"a":[1,2],"a":[1,2]}', '{"a":[1,2]} trailing']:
            self.assertFalse(grade(case, bad)[0])

    def test_numeric_and_exact(self):
        case = Case("n", "test", "Reply", "numeric", 1)
        self.assertTrue(grade(case, "1.0")[0])
        for bad in ["true", "1 kg", '"1"', "NaN", "Infinity", "1e999", "1 1"]:
            self.assertFalse(grade(case, bad)[0])
        exact = Case("s", "test", "Reply", "exact", "Hello")
        self.assertTrue(grade(exact, " Hello\n")[0])
        self.assertFalse(grade(exact, "hello")[0])

    def test_consistent_but_wrong(self):
        case = load_dataset().cases["R2"]
        outputs = ["0"] * 5
        self.assertEqual(agreement(outputs), 1.0)
        self.assertEqual(sum(grade(case, text)[0] for text in outputs), 0)
        self.assertIsNone(agreement(["0"]))
        self.assertEqual(agreement(['{"a":1,"b":2}', '{"b":2, "a":1}', "bad"]), 1/3)
        self.assertEqual(agreement(["error", "error "]), 0)
