"""Bounded evidence-based job comparison with a plain Python decision loop."""

import json
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import httpx
from jsonschema import Draft202012Validator

from .checks import CHECK_ERRORS
from .dataset import parse_json
from .jobs import OFFICE_DAYS, compare_jobs, lookup_job
from .memory import MemorySampler
from .runner import RETRYABLE
from .stream import chat

MAX_STEPS = 6
PROMPT_VERSION = 1
TOOL_VERSION = 1
GRADER_VERSION = 1
SYSTEM_PROMPT = (
    'You are a job comparison agent. Return exactly one JSON object with "tool" and "arguments". '
    'Use lookup_job with {"job_id":"..."} or compare_jobs with {"job_ids":["...","..."]}. '
    'Use only confirmed job IDs. When missing_field is set, use ask_user with '
    '{"missing_field":"the exact value from state"} to obtain the ID. '
    'After a TIMEOUT, retry the timed-out read once. '
    'After retrieving real evidence for both confirmed jobs, use final with '
    '{"office_days_per_week":{"ID":3,"OTHER_ID":4},"recommended_job_id":"ID"}. '
    'Use the actual retrieved IDs and days. Recommend the job with fewer days. '
    'No additional fields, text, or Markdown.'
)


@dataclass(frozen=True)
class Scenario:
    prompt: str
    ids: tuple[str, ...]
    expected: tuple[str, str]
    fault: str | None = None
    reply: str | None = None


SCENARIOS = {
    "compare-two-jobs": Scenario("Which requires fewer office days, J101 or J205?",
                                 ("J101", "J205"), ("J101", "J205")),
    "missing-id": Scenario("Compare office days for J101 and my other job. Which has fewer?",
                           ("J101",), ("J101", "J205"), reply="J205"),
    "correct-id": Scenario("Compare J101 and J205. Which needs fewer office days?",
                           ("J101", "J205"), ("J101", "J206"), "JOB_NOT_FOUND", "J206"),
    "timeout-once": Scenario("Which requires fewer office days, J101 or J205?",
                             ("J101", "J205"), ("J101", "J205"), "TIMEOUT"),
}


def object_schema(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


ID = {"type": "string", "pattern": "^J[0-9]{3}$"}
PARAMETERS = {
    "lookup_job": {"job_id": ID},
    "compare_jobs": {"job_ids": {"type": "array", "items": ID, "minItems": 2, "maxItems": 2,
                                 "uniqueItems": True}},
    "ask_user": {"missing_field": {"enum": ["second_job_id", "corrected_job_id"]}},
    "final": {"office_days_per_week": {"type": "object", "minProperties": 2, "maxProperties": 2,
                                       "propertyNames": ID,
                                       "additionalProperties": {"type": "integer", "minimum": 0,
                                                                "maximum": 7}},
              "recommended_job_id": ID},
}
SCHEMA = {"oneOf": [
    object_schema({"tool": {"const": tool}, "arguments": object_schema(args)})
    for tool, args in PARAMETERS.items()
]}
VALIDATORS = {tool: Draft202012Validator(schema) for tool, schema in
              zip(PARAMETERS, SCHEMA["oneOf"])}


def initial_state(case: str, max_steps: int = MAX_STEPS) -> dict:
    scenario = SCENARIOS[case]
    return {"case": case, "status": "running", "max_steps": max_steps, "steps": [],
            "confirmed_ids": list(scenario.ids), "evidence": {}, "observations": [],
            "missing_field": "second_job_id" if len(scenario.ids) == 1 else None,
            "fault_triggered": None, "timed_out_action": None, "timeout_retried": False,
            "clarified": False, "final": None, "reason": None}


def visible_state(state):
    return {
        "user_request": SCENARIOS[state["case"]].prompt,
        "confirmed_ids": state["confirmed_ids"], "evidence": state["evidence"],
        "missing_field": state["missing_field"], "observations": state["observations"],
        "steps_remaining": state["max_steps"] - len(state["steps"]),
    }


def validate_action(raw, state):
    try:
        action = parse_json(raw)
    except (ValueError, RecursionError) as error:
        return None, "INVALID_JSON", str(error)
    tool = action.get("tool") if isinstance(action, dict) else None
    validator = VALIDATORS.get(tool) if isinstance(tool, str) else None
    if validator is None:
        return action, "INVALID_ACTION", "Choose one declared action."
    if violation := next(validator.iter_errors(action), None):
        return action, "INVALID_SCHEMA", violation.message
    args = action["arguments"]
    if tool == "ask_user" and args["missing_field"] != state["missing_field"]:
        return action, "UNNEEDED_CLARIFICATION", "Only ask about the current missing_field."
    ids = args.get("job_ids", [args["job_id"]] if "job_id" in args else [])
    if state["timeout_retried"] and action == state["timed_out_action"]:
        return action, "TOOL_RETRY_LIMIT", "The timed-out action already used its one retry."
    if set(ids) - set(state["confirmed_ids"]):
        return action, "UNCONFIRMED_ID", "Use only user-confirmed job IDs."
    return action, None, None


def choose_step(state, decide):
    """Record a model decision before any local tool executes."""
    started = perf_counter()
    prompt = json.dumps(visible_state(state), ensure_ascii=False, separators=(",", ":"))
    record = {"step": len(state["steps"]) + 1, "prompt": prompt, "action": None,
              "prompt_sha256": sha256(prompt.encode()).hexdigest()}
    try:
        result = decide(prompt)
        record.update(result)
        action, code, detail = validate_action(record["text"], state)
        record.update(action=action, validation=code, detail=detail)
    except AgentTransportError as error:
        detail = str(error)
        context_error = any(phrase in detail.lower() for phrase in (
            "context length", "context window", "context limit", "context_length_exceeded"
        ))
        record.update(validation="CONTEXT_LIMIT" if context_error else "MODEL_TRANSPORT",
                      detail=detail, transport=error.attempts)
    record["decision_ms"] = (perf_counter() - started) * 1000
    return record


def evaluate_final(state, arguments):
    scenario = SCENARIOS[state["case"]]
    expected = {job_id: OFFICE_DAYS[job_id] for job_id in scenario.expected}
    if scenario.reply and not state["clarified"]:
        return "CLARIFICATION_REQUIRED"
    if scenario.fault and state["fault_triggered"] != scenario.fault:
        return "EXPECTED_FAULT_NOT_TRIGGERED"
    if not expected.keys() <= state["evidence"].keys():
        return "MISSING_EVIDENCE"
    if (any(state["evidence"][job_id] != days for job_id, days in expected.items())
            or arguments["office_days_per_week"] != expected
            or arguments["recommended_job_id"] != min(expected, key=expected.get)):
        return "WRONG_FINAL"
    return "SUCCESS"


def read_jobs(state, tool, args):
    scenario = SCENARIOS[state["case"]]
    ids = args["job_ids"] if tool == "compare_jobs" else [args["job_id"]]
    if scenario.fault == "JOB_NOT_FOUND" and "J205" in ids:
        state.update(fault_triggered="JOB_NOT_FOUND", missing_field="corrected_job_id")
        return {"error": "JOB_NOT_FOUND", "job_id": "J205"}
    if scenario.fault == "TIMEOUT" and "J205" in ids and state["fault_triggered"] is None:
        state["fault_triggered"] = "TIMEOUT"
        return {"error": "TIMEOUT", "job_id": "J205"}
    if tool == "compare_jobs":
        result = compare_jobs(ids)
        retrieved = result["jobs"]
    else:
        result = lookup_job(ids[0])
        retrieved = [result]
    state["evidence"].update({r["job_id"]: r["office_days_per_week"] for r in retrieved})
    return result


def apply_step(state, record, reply=None):
    """Validate and apply a recorded action, adding one model-visible observation."""
    action = record["action"]
    tool = action.get("tool") if isinstance(action, dict) else None
    code = record["validation"]
    record["tool_attempt"] = isinstance(tool, str) and tool != "final"
    record["tool_correct"] = record["tool_attempt"] and code is None
    if code:
        outcome = {"error": code, "detail": record["detail"]}
        if code in ("MODEL_TRANSPORT", "CONTEXT_LIMIT"):
            state.update(status="failed", reason=code)
    else:
        args = action["arguments"]
        if tool == "final":
            reason = evaluate_final(state, args)
            outcome = {"grade": reason}
            state.update(status="passed" if reason == "SUCCESS" else "failed",
                         reason=reason, final=args)
        elif tool == "ask_user":
            if not isinstance(reply, str) or reply not in OFFICE_DAYS or reply in state["confirmed_ids"]:
                outcome = {"error": "INVALID_USER_REPLY"}
            else:
                previous = "J205" if state["missing_field"] == "corrected_job_id" else None
                if previous:
                    state["confirmed_ids"].remove(previous)
                    state["evidence"].pop(previous, None)
                state["confirmed_ids"].append(reply)
                state.update(missing_field=None, clarified=True)
                outcome = {"user_confirmed_job_id": reply}
        else:
            if action == state["timed_out_action"]:
                state["timeout_retried"] = True
            outcome = read_jobs(state, tool, args)
            if outcome.get("error") == "TIMEOUT":
                state["timed_out_action"] = action
    record["observation"] = outcome
    state["observations"].append({"tool": tool, **outcome})
    state["steps"].append(record)
    if len(state["steps"]) == state["max_steps"] and state["status"] == "running":
        state.update(status="failed", reason="STEP_LIMIT")
    record["state_after"] = {
        "confirmed_ids": state["confirmed_ids"].copy(), "evidence": state["evidence"].copy(),
        "missing_field": state["missing_field"], "status": state["status"],
        "fault_triggered": state["fault_triggered"],
    }
    return state


def wants_reply(record):
    return record["validation"] is None and record["action"]["tool"] == "ask_user"


def run_plain(state, decide, respond=None, on_step=None):
    if respond is None:
        respond = lambda: SCENARIOS[state["case"]].reply
    while state["status"] == "running":
        record = choose_step(state, decide)
        apply_step(state, record, respond() if wants_reply(record) else None)
        if on_step:
            on_step(record)
    return state


class AgentTransportError(RuntimeError):
    def __init__(self, message, attempts):
        super().__init__(message)
        self.attempts = attempts


def live_decider(client: httpx.Client, instance: str, worker):
    def decide(prompt: str):
        attempts = []
        for index in range(2):
            sampler = MemorySampler(worker, strict=False) if worker is not None else None
            try:
                if sampler is None:
                    measurement = chat(client, instance, prompt, system_prompt=SYSTEM_PROMPT)
                else:
                    with sampler:
                        measurement = chat(client, instance, prompt, system_prompt=SYSTEM_PROMPT)
            except CHECK_ERRORS as error:
                attempts.append({"error": str(error), "partial": getattr(error, "partial", None),
                                 "memory": sampler.summary() if sampler and sampler.samples else None})
                if index or not isinstance(error, RETRYABLE):
                    raise AgentTransportError(str(error), attempts) from error
            else:
                memory = sampler.summary() if sampler and sampler.samples and not sampler.error else None
                attempts.append({"memory": memory})
                return {"text": measurement["text"], "measurement": measurement, "transport": attempts}
        raise AssertionError("Unreachable transport state")
    return decide
