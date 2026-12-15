import json
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from bench.agent import initial_state, live_decider, run_plain
from bench.agent_eval import contextual_calls, evaluation_plan, summarize_task
from bench.catalog import catalog
from tests.test_stream import DELTA, END, START, wire


def action(tool, **arguments):
    return {"tool": tool, "arguments": arguments}


def compare(second="J205"):
    return action("compare_jobs", job_ids=["J101", second])


def final(second="J205", days=0, recommendation="J205"):
    return action("final", office_days_per_week={"J101": 2, second: days},
                  recommended_job_id=recommendation)


SCRIPTS = {
    "compare-two-jobs": [compare(), final()],
    "missing-id": [action("ask_user", missing_field="second_job_id"), compare(), final()],
    "correct-id": [action("lookup_job", job_id="J101"), compare(),
                   action("ask_user", missing_field="corrected_job_id"),
                   action("lookup_job", job_id="J206"), final("J206", 5, "J101")],
    "timeout-once": [compare(), compare(), final()],
}


def scripted(actions):
    source = iter(actions)

    def decide(prompt):
        return {"text": json.dumps(next(source))}

    return decide


class AgentTests(unittest.TestCase):
    def test_four_success_paths(self):
        for case, actions in SCRIPTS.items():
            with self.subTest(case=case):
                state = run_plain(initial_state(case), scripted(actions))
                self.assertEqual(state["reason"], "SUCCESS")
                self.assertEqual(len(state["steps"]), len(actions))
                state_prompts = [json.loads(s["prompt"]) for s in state["steps"]]
                self.assertTrue(all("expected" not in s for s in state_prompts))
        timeout = run_plain(initial_state("timeout-once"), scripted(SCRIPTS["timeout-once"]))
        self.assertEqual(timeout["steps"][0]["observation"]["error"], "TIMEOUT")
        self.assertTrue(timeout["steps"][0]["tool_correct"])
        self.assertEqual(timeout["steps"][1]["state_after"]["evidence"], {"J101": 2, "J205": 0})

    def test_same_timed_out_tool_can_be_retried_once(self):
        state = run_plain(initial_state("timeout-once"), scripted(
            [compare(), compare(), compare(), final()]))
        self.assertEqual(state["steps"][0]["observation"]["error"], "TIMEOUT")
        self.assertIsNone(state["steps"][1]["validation"])
        self.assertEqual(state["steps"][2]["validation"], "TOOL_RETRY_LIMIT")
        self.assertEqual(state["reason"], "SUCCESS")

    def test_unconfirmed_id_and_lucky_final_rejected(self):
        state = run_plain(initial_state("missing-id"), scripted([compare(), final()]))
        self.assertEqual(state["steps"][0]["validation"], "UNCONFIRMED_ID")
        self.assertEqual(state["steps"][0]["state_after"]["evidence"], {})
        self.assertEqual(state["reason"], "CLARIFICATION_REQUIRED")
        lucky = run_plain(initial_state("compare-two-jobs"), scripted([final()]))
        self.assertEqual(lucky["reason"], "MISSING_EVIDENCE")

    def test_step_limit_and_schema(self):
        state = run_plain(initial_state("compare-two-jobs"), scripted(
            [action("compare_jobs", job_ids=["J101", "J205"], extra=True)] * 6))
        self.assertEqual(state["reason"], "STEP_LIMIT")
        self.assertEqual(len(state["steps"]), 6)
        self.assertTrue(all(s["validation"] == "INVALID_SCHEMA" for s in state["steps"]))
        metrics = summarize_task(state, {"model": "A", "scenario": state["case"], "round": 1}, "test", 1.0)
        self.assertEqual((metrics["tool_calls"], metrics["correct_tool_calls"]), (6, 0))
        self.assertEqual(metrics["invalid_actions"], 6)

    def test_missing_correction_cannot_hide_behind_correct_recommendation(self):
        state = run_plain(initial_state("correct-id"), scripted([compare(), final("J206", 5, "J101")]))
        self.assertEqual(state["reason"], "CLARIFICATION_REQUIRED")
        self.assertEqual(state["fault_triggered"], "JOB_NOT_FOUND")
        self.assertFalse(state["evidence"])

    def test_native_transport_retries_and_does_not_change_step_count(self):
        requests = []
        text = json.dumps(compare())
        final_event = {**END, "result": {**END["result"], "output": [{"type": "message", "content": text}]}}

        def respond(req):
            requests.append(json.loads(req.content))
            if len(requests) == 1:
                raise httpx.ReadTimeout("injected transport timeout")
            return httpx.Response(200, text=wire(START, {**DELTA, "content": text}, final_event))

        with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(respond)) as client:
            state = run_plain(initial_state("timeout-once", max_steps=1), live_decider(client, "demo", None))
        self.assertEqual(len(state["steps"]), 1)
        self.assertEqual(len(state["steps"][0]["transport"]), 2)
        self.assertEqual(state["fault_triggered"], "TIMEOUT")
        self.assertEqual(requests[0], requests[1])

    def test_context_overflow_is_terminal_without_a_second_request(self):
        def respond(req):
            return httpx.Response(400, text="Requested context length exceeds limit")

        with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(respond)) as client:
            state = run_plain(initial_state("compare-two-jobs"), live_decider(client, "demo", None))
        self.assertEqual(state["reason"], "CONTEXT_LIMIT")
        self.assertEqual(len(state["steps"]), 1)
        self.assertEqual(len(state["steps"][0]["transport"]), 1)

    def test_final_transport_error_is_saved(self):
        def respond(req):
            raise httpx.ReadTimeout("injected transport timeout")

        with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(respond)) as client:
            state = run_plain(initial_state("compare-two-jobs"), live_decider(client, "demo", None))
        self.assertEqual(state["reason"], "MODEL_TRANSPORT")
        self.assertEqual(len(state["steps"][0]["transport"]), 2)

    def test_contextual_calls_distinguish_recovery_from_redundant_reads(self):
        timeout = run_plain(initial_state("timeout-once"), scripted(SCRIPTS["timeout-once"]))
        self.assertEqual(contextual_calls(timeout["steps"]), 2)
        normal = run_plain(initial_state("compare-two-jobs"), scripted([compare(), compare(), final()]))
        self.assertEqual(contextual_calls(normal["steps"]), 1)
        correction = [compare(), action("lookup_job", job_id="J205"),
                      action("ask_user", missing_field="corrected_job_id"),
                      compare("J206"), final("J206", 5, "J101")]
        task = run_plain(initial_state("correct-id"), scripted(correction))
        self.assertEqual(contextual_calls(task["steps"]), 3)
        self.assertEqual(sum(s["tool_correct"] for s in task["steps"]), 4)

    def test_eval_plan_has_48_unique_tasks(self):
        plan = evaluation_plan(catalog(), Path("configs/agent.yaml"))
        self.assertEqual(plan["planned"], 48)
        self.assertEqual(len({tuple(t.values()) for t in plan["schedule"]}), 48)
        with patch("sys.argv", ["bench", "agent", "eval", "--dry-run"]), patch("bench.__main__.httpx.Client") as client:
            from bench.__main__ import main

            self.assertEqual(main(), 0)
            client.assert_not_called()

    def test_resume_preserves_completed_tasks_and_abandoned_trace(self):
        import io
        import tempfile
        from contextlib import contextmanager, redirect_stdout
        from types import SimpleNamespace
        from unittest.mock import Mock

        from bench.agent_eval import append, evaluate, load_evaluation

        models = catalog()
        plan = evaluation_plan(models)

        @contextmanager
        def loaded(*args):
            yield "fake"

        studio = Mock(loaded=loaded)
        turns = []
        interrupted = False

        def reply(studio, instance, worker, task, root, *, engine="python"):
            nonlocal interrupted
            case = task["scenario"]
            key = f"{task['model']}/{case}/{task['round']}"
            turns.append(key)
            attempt = f"attempt-{len(turns)}"

            def event(step):
                append(root / "traces.jsonl", {**task, "task_id": key, "attempt_id": attempt, **step})

            if len(turns) == 2 and not interrupted:
                interrupted = True
                event({"step": 1})
                raise KeyboardInterrupt
            state = run_plain(initial_state(case), scripted(SCRIPTS[case]), on_step=event)
            result = summarize_task(state, task, attempt, 1.0)
            append(root / "tasks.jsonl", result)
            return result

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            path = root / "agent-eval-01/manifest.json"
            args = SimpleNamespace(resume=False, models_dir=root)
            with patch("bench.agent_eval.preflight_run", side_effect=lambda *a: {"loads": []}), \
                 patch("bench.agent_eval.find_worker"), patch("bench.agent_eval.chat", return_value={}), \
                 patch("bench.agent_eval.run_task", side_effect=reply):
                with self.assertRaises(KeyboardInterrupt):
                    evaluate(studio, args, path, models, plan)
                args.resume = True
                evaluate(studio, args, root / "agent-eval-02/manifest.json", models, plan)
                evaluate(studio, args, root / "agent-eval-03/manifest.json", models, plan)
            manifest, rows, traces = load_evaluation(path.parent)
        self.assertTrue(manifest["complete"])
        self.assertEqual(len(rows), 48)
        self.assertEqual(len(traces), 49)
        self.assertEqual(turns.count("A/compare-two-jobs/1"), 1)
        self.assertEqual(turns.count("A/missing-id/1"), 2)
        self.assertTrue(all(row["success"] for row in rows.values()))
