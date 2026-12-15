import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from bench.__main__ import main
from bench.analytics import consistency, paired, p95, sampling_comparison, values
from bench.catalog import catalog
from bench.dataset import load_dataset
from bench.journal import Journal, lock_run, open_run, save
from bench.plan import build_plan, sampling_config
from bench.report import latest_run, read_run, reconstruct
from bench.runner import Progress


class ReportTests(unittest.TestCase):
    def row(self, model, case, rnd, text, correct=True):
        return {
            "model": model, "case_id": case, "round": rnd, "status": "answered",
            "attempt": 1, "correct": correct,
            "category": "test",
            "measurement": {"text": text, "first_text_ms": rnd * 10, "stats": {}},
            "memory": {"samples": [{"rss_bytes": 2**30}, {"rss_bytes": 2**31}]},
        }

    def test_percentiles_samples_and_case_weighting(self):
        rows = [self.row("A", "x", rnd, '{"bad":0}', False) for rnd in range(1, 6)]
        rows.extend([self.row("A", "y", 1, "bad"), self.row("A", "y", 2, "no")])
        self.assertEqual(consistency(rows), {
            "agreement": 0.5, "agreement_cases": 2, "agreement_pairs": 11,
        })
        self.assertEqual(values(rows[0])["peak_rss_gib"], 2)
        self.assertIsNone(values(rows[0])["server_ttft_ms"])
        self.assertEqual(p95([0, 10, 20]), 19)
        self.assertIsNone(p95([12]))

    def test_pairs_exclude_missing_and_preserve_terminal_failures(self):
        plan = {"weights": {"B": {}, "C": {}}, "case_ids": ["x", "y", "z"],
                "rounds": [{"round": 1}]}
        rows = [self.row("B", "x", 1, '{"b":2,"a":1}'),
                self.row("C", "x", 1, '{"a":1,"b":2}'),
                self.row("B", "y", 1, "0"),
                {"model": "C", "case_id": "y", "round": 1, "status": "failed"},
                self.row("C", "z", 1, "0")]
        total = paired(plan, rows)[0]
        self.assertEqual(total["planned_pairs"], 3)
        self.assertEqual(total["terminal_pairs"], 2)
        self.assertEqual(total["answer_pairs"], 1)
        self.assertEqual(total["changed_answers"], 0)
        self.assertEqual(total["accuracy_delta_pp"], 50)
        self.assertEqual(total["median_delta_peak_rss_gib"], 0)

    def test_offline_reconstruction_keeps_original_files(self):
        plan = build_plan(load_dataset(), "quick", catalog())
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            path, manifest = open_run(root / "run-01/manifest.json", plan, False)
            journal = Journal(path.with_name("requests.jsonl"), manifest["run_id"])
            for label in plan["weights"]:
                for case in plan["case_ids"]:
                    row = self.row(label, case, 1, '{"wrong":true}', False)
                    if label == "A" and case == "E1":
                        journal.append({**row, "status": "retry"})
                        row["attempt"] = 2
                    journal.append(row)
            manifest["complete"] = True
            save(manifest, path)
            sampling = root / "run-03/manifest.json"
            open_run(sampling, {**plan, "experiment": "sampling"}, False)
            sample_manifest = json.loads(sampling.read_text())
            save({**sample_manifest, "complete": True}, sampling)
            open_run(root / "run-04/manifest.json", plan, False)
            self.assertEqual(latest_run(root), path.parent)
            before = {source: source.read_bytes() for source in (path, journal.path)}
            out = root / "out"
            with patch("sys.argv", ["bench", "report", "--latest", "--runs-root", str(root),
                                    "--out", str(out)]), patch("bench.__main__.httpx.Client") as client:
                self.assertEqual(main(), 0)
                client.assert_not_called()
            with (out / "summary.csv").open(newline="") as file:
                first = next(csv.DictReader(file))
            self.assertEqual(first["first_attempt_failures"], "1")
            self.assertEqual(first["retries_recovered"], "1")
            self.assertEqual(first["agreement"], "N/A")
            self.assertEqual(first["p95_first_text_ms"], "N/A")
            self.assertEqual({source: source.read_bytes() for source in before}, before)

    def test_incomplete_read_never_truncates_and_schedule_is_checked(self):
        plan = build_plan(load_dataset(), "quick", catalog())
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path, manifest = open_run(Path(tmp) / "run-01/manifest.json", plan, False)
            log = path.with_name("requests.jsonl")
            log.write_bytes(b'{"unfinished":')
            reconstruct(path.parent)
            self.assertEqual(log.read_bytes(), b'{"unfinished":')
            save({**manifest, "complete": True}, path)
            with self.assertRaisesRegex(ValueError, "frozen schedule"):
                read_run(path.parent)

    def test_run_lock_excludes_a_second_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            with lock_run(path), self.assertRaisesRegex(RuntimeError, "Run in progress"):
                with lock_run(path):
                    self.fail("Second writer was admitted")
            with lock_run(path):
                self.assertTrue(path.with_suffix(".lock").exists())

    def test_sampling_selection_and_options_are_independent(self):
        config = sampling_config(Path("configs/sampling.yaml"))
        dataset = load_dataset()
        full = build_plan(dataset, "full", catalog())
        sample = build_plan(dataset, "full", catalog(), config)
        self.assertEqual((sample["preset"], sample["experiment"], sample["planned"]),
                         ("full", "sampling", 80))
        self.assertEqual(sample["options"]["temperature"], 0.7)
        self.assertEqual(full["options"]["temperature"], 0)
        self.assertEqual(sample["case_ids"], ["T1", "T2", "H1", "H2"])
        self.assertEqual(full["planned"], 240)

    def test_sampling_comparison_uses_only_matching_full_subset(self):
        dataset = load_dataset()
        models = catalog()
        full = build_plan(dataset, "full", models)
        sampling = build_plan(dataset, "full", models, sampling_config(Path("configs/sampling.yaml")))
        rows = [self.row("A", "T1", 1, "{}"), self.row("A", "E1", 1, "[]")]
        baseline = {"plan": full, "complete": True}
        comparison = sampling_comparison({"plan": sampling}, rows, baseline, rows)
        self.assertEqual([(r["temperature"], r["planned"], r["correct"]) for r in comparison[:2]],
                         [(0, 20, 1), (0.7, 20, 1)])
        for different in ({"system_prompt": "changed"}, {"context": 2048}):
            with self.assertRaisesRegex(ValueError, "matching completed"):
                sampling_comparison({"plan": sampling}, rows,
                                    {**baseline, "plan": {**full, **different}}, rows)

    def test_eta_requires_samples_and_includes_future_switches(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = Journal(Path(tmp) / "requests.jsonl", "run")
            plan = {"weights": {"A": {}}, "case_ids": ["x", "y", "z"], "rounds": [{}]}
            progress = Progress(plan, journal, 0, 1)
            progress.observe({"model": "A", "wall_seconds": 2})
            self.assertEqual(progress.eta(), "pending more samples")
            progress.observe({"model": "A", "wall_seconds": 4})
            self.assertEqual(progress.eta(), "pending more samples")
            progress.switch_times.append(5)
            self.assertEqual(progress.eta(), "8s")
