import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from bench.agent import initial_state, run_plain
from tests.test_agent import SCRIPTS, scripted

HAS_GRAPH = importlib.util.find_spec("langgraph") is not None


@unittest.skipUnless(HAS_GRAPH, "Install the graph extra")
class GraphTests(unittest.TestCase):
    def test_graph_and_python_have_equivalent_business_transitions(self):
        from bench.graph_agent import run_graph

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "checkpoint.sqlite3"
            for case, actions in SCRIPTS.items():
                with self.subTest(case=case):
                    reference = run_plain(initial_state(case), scripted(actions))
                    seen = []
                    graph = run_graph(initial_state(case), scripted(actions), db, case, seen.append)
                    self.assertEqual(graph["reason"], reference["reason"])
                    self.assertEqual(graph["observations"], reference["observations"])
                    self.assertEqual(graph["evidence"], reference["evidence"])
                    self.assertEqual(graph["final"], reference["final"])
                    self.assertEqual([row["step"] for row in seen],
                                     list(range(1, len(actions) + 1)))

    def test_sqlite_resume_across_separate_processes(self):
        child = """
import json
import sys
from unittest.mock import patch
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from bench.agent import initial_state
from bench.graph_agent import advance, compile_graph, inspection, thread_config
from tests.test_agent import SCRIPTS, scripted

db, stage = sys.argv[1:]
with SqliteSaver.from_conn_string(db) as checkpointer:
    config = thread_config("restart-test")
    actions = SCRIPTS["correct-id"]
    if stage == "start":
        graph = compile_graph(scripted(actions[:3]), checkpointer)
        snapshot = advance(graph, {"task": initial_state("correct-id")}, config)
    else:
        graph = compile_graph(scripted(actions[3:]), checkpointer)
        previous = graph.get_state(config)
        assert previous.values["task"]["evidence"] == {"J101": 2}
        assert len(previous.values["task"]["steps"]) == 2
        assert previous.values["pending"]["action"]["tool"] == "ask_user"
        from bench.jobs import lookup_job

        with patch("bench.agent.lookup_job", wraps=lookup_job) as lookup, \
             patch("bench.agent.compare_jobs", side_effect=AssertionError("Repeated comparison")):
            snapshot = advance(graph, Command(resume="J206"), config)
            lookup.assert_called_once_with("J206")
    print(json.dumps(inspection(snapshot)))
"""
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "checkpoint.sqlite3"
            results = []
            for stage in ("start", "resume"):
                result = subprocess.run([sys.executable, "-c", child, str(db), stage],
                                        capture_output=True, text=True, check=True)
                results.append(json.loads(result.stdout))
        before, after = results
        self.assertEqual(before["next_nodes"], ["clarification"])
        self.assertEqual(before["interrupt"]["field"], "corrected_job_id")
        self.assertEqual(after["status"], "passed")
        self.assertEqual(after["observations"][:2], before["observations"])
        self.assertEqual(sum(r.get("job_id") == "J101" for r in after["observations"]), 1)
        self.assertEqual(after["final"]["recommended_job_id"], "J101")
        self.assertEqual(after["steps"], 5)

    def test_resume_rejects_completed_thread_before_contacting_studio(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from bench.catalog import catalog
        from bench.graph_agent import interactive_graph, run_graph

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "checkpoint.sqlite3"
            case = "compare-two-jobs"
            run_graph(initial_state(case), scripted(SCRIPTS[case]), db, "finished")
            args = SimpleNamespace(checkpoint=db, thread_id="finished", graph_command="resume")
            studio = Mock()
            with self.assertRaisesRegex(ValueError, "terminal result"):
                interactive_graph(studio, args, catalog())
            self.assertFalse(studio.mock_calls)

    def test_validation_and_step_limit_are_shared(self):
        from bench.graph_agent import run_graph

        actions = [{"tool": "lookup_job", "job_id": "J999"}] * 6
        with tempfile.TemporaryDirectory() as tmp:
            state = run_graph(initial_state("missing-id"), scripted(actions),
                              Path(tmp) / "checkpoint.sqlite3", "step-limit")
        self.assertEqual(state["reason"], "STEP_LIMIT")
        self.assertFalse(state["evidence"])
        self.assertTrue(all(step["validation"] == "INVALID_SCHEMA" for step in state["steps"]))


class ComparisonTests(unittest.TestCase):
    def test_comparison_only_pairs_matching_protocols(self):
        import csv
        import io
        from contextlib import redirect_stdout

        from bench.agent_compare import compare_evaluations
        from bench.agent_eval import append, evaluation_plan, identity, summarize_task
        from bench.catalog import catalog
        from bench.journal import save

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            for engine, duration in (("python", 2.0), ("langgraph", 7.0)):
                plan = evaluation_plan(catalog(), engine=engine)
                source = root / engine
                source.mkdir()
                save({"run_id": engine, "plan": plan, "complete": True}, source / "manifest.json")
                for task in plan["schedule"]:
                    case = task["scenario"]
                    task_id = identity(task)
                    state = run_plain(initial_state(case), scripted(SCRIPTS[case]))
                    result = summarize_task(state, task, task_id, duration)
                    append(source / "tasks.jsonl", result)
                    for step in state["steps"]:
                        append(source / "traces.jsonl", {"task_id": task_id, "attempt_id": task_id, **step})
            compare_evaluations(root / "python", root / "langgraph", root / "comparison")
            with (root / "comparison/comparison.csv").open() as file:
                row = next(csv.DictReader(file))
            self.assertEqual(row["matching_trajectories"], "48")
            self.assertEqual((row["pairs"], row["changed_outcomes"], row["median_delta_ms"]),
                             ("48", "0", "5.0"))
            manifest_path = root / "langgraph/manifest.json"
            altered = json.loads(manifest_path.read_text())
            altered["plan"]["system_prompt"] += " Different."
            save(altered, manifest_path)
            with self.assertRaisesRegex(ValueError, "matched protocols"):
                compare_evaluations(root / "python", root / "langgraph", root / "comparison")
