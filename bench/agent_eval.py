"""Run and reconstruct a task-level multi-step evaluation."""

import json
import os
from collections import Counter
from dataclasses import asdict
from statistics import mean, median
from time import perf_counter
from uuid import uuid4

import yaml

from .agent import (GRADER_VERSION, MAX_STEPS, PROMPT_VERSION, SCENARIOS, SYSTEM_PROMPT,
                    TOOL_VERSION, initial_state, live_decider, run_plain)
from .checks import preflight, worker_settings
from .jobs import OFFICE_DAYS
from .journal import lock_run, open_run, save
from .memory import find_worker
from .report import table
from .stream import OPTIONS, WARMUP, chat
from .studio import CONTEXT
from .summary import number, write_rows


def evaluation_plan(models, config=None, engine="python"):
    if config is not None:
        source = yaml.safe_load(config.read_text(encoding="utf-8"))
        if source != {"repetitions": 3, "max_steps": MAX_STEPS, "scenarios": list(SCENARIOS)}:
            raise ValueError("Expected the documented 48-task agent configuration")
    labels = list(models)
    schedule = [
        {"model": label, "scenario": case, "round": index + 1}
        for index in range(3) for label in labels[index:] + labels[:index]
        for case in SCENARIOS
    ]
    return {"experiment": "agent", "engine": engine, "planned": len(schedule),
            "schedule": schedule, "max_steps": MAX_STEPS, "system_prompt": SYSTEM_PROMPT,
            "prompt_version": PROMPT_VERSION, "tool_version": TOOL_VERSION,
            "grader_version": GRADER_VERSION, "options": OPTIONS, "context": CONTEXT,
            "weights": {label: asdict(model) for label, model in models.items()},
            "jobs": OFFICE_DAYS,
            "scenarios": {name: {**asdict(s), "ids": list(s.ids), "expected": list(s.expected)}
                          for name, s in SCENARIOS.items()}}


def read_log(path, repair=False):
    if not path.exists():
        return
    with path.open("rb+" if repair else "rb") as file:
        for line in file:
            if not line.endswith(b"\n"):
                if repair:
                    file.truncate(file.tell() - len(line))
                break
            yield json.loads(line)


def append(path, record):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, allow_nan=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def identity(task):
    return f"{task['model']}/{task['scenario']}/{task['round']}"


def summarize_task(state, task, attempt, elapsed_ms):
    steps = state["steps"]
    attempts = [a for s in steps for a in s.get("transport", ())]
    rss = [a["memory"]["peak_rss_bytes"] for a in attempts if a.get("memory")]
    return {**task, "task_id": identity(task), "attempt_id": attempt, "status": state["status"],
            "success": state["status"] == "passed", "reason": state["reason"], "final": state["final"],
            "fault": state["fault_triggered"], "clarified": state["clarified"], "steps": len(steps),
            "invalid_actions": sum(s["validation"] not in (None, "MODEL_TRANSPORT", "CONTEXT_LIMIT") for s in steps),
            "tool_calls": sum(s["tool_attempt"] for s in steps),
            "correct_tool_calls": sum(s["tool_correct"] for s in steps),
            "model_requests": len(attempts),
            "transport_retries": sum(max(len(s.get("transport", ())) - 1, 0) for s in steps),
            "model_ms": sum(s["decision_ms"] for s in steps),
            "elapsed_ms": elapsed_ms, "peak_rss_gib": max(rss) / 2**30 if rss else None}


def run_task(studio, instance, worker, task, root, engine="python"):
    start = perf_counter()
    attempt = uuid4().hex
    trace = root / "traces.jsonl"
    state = initial_state(task["scenario"])

    def on_step(record):
        append(trace, {**task, "task_id": identity(task), "attempt_id": attempt, **record})

    decide = live_decider(studio.client, instance, worker)
    if engine == "langgraph":
        from .graph_agent import run_graph

        state = run_graph(state, decide, root / "checkpoints.sqlite3", attempt, on_step)
    else:
        run_plain(state, decide, on_step=on_step)
    row = summarize_task(state, task, attempt, (perf_counter() - start) * 1000)
    append(root / "tasks.jsonl", row)
    return row


def preflight_run(studio, models, root):
    session = preflight(studio, models, root)
    session["loads"] = []
    errors = session["errors"] + [row["error"] for row in session["models"].values()
                                 if row["status"] == "blocked"]
    if errors:
        raise RuntimeError("Preflight failed: " + " | ".join(errors))
    return session


def load_tasks(path, plan, repair=False):
    planned = {identity(t) for t in plan["schedule"]}
    rows = {}
    for row in read_log(path, repair):
        key = row["task_id"]
        if key != identity(row) or key in rows or key not in planned:
            raise ValueError(f"Inconsistent agent task history for {key}")
        rows[key] = row
    return rows


def evaluate(studio, args, path, models, plan):
    path, _ = open_run(path, plan, args.resume, prefix="agent-eval")
    print(f"Agent run: {path.parent}", flush=True)
    with lock_run(path):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["complete"]:
            agent_report(path.parent)
            return 0
        # Repair only unterminated appends, then validate previously committed tasks.
        for name in ("tasks.jsonl", "traces.jsonl"):
            for _ in read_log(path.with_name(name), repair=True):
                pass
        _, done, _ = load_evaluation(path.parent)
        if len(done) < plan["planned"]:
            start = perf_counter()
            model_root = args.models_dir.expanduser()
            session = preflight_run(studio, models.values(), model_root)
            manifest["sessions"].append(session)
            save(manifest, path)
            try:
                for rnd in range(1, 4):
                    labels = dict.fromkeys(t["model"] for t in plan["schedule"] if t["round"] == rnd)
                    for label in labels:
                        batch = [t for t in plan["schedule"] if t["model"] == label
                                 and t["round"] == rnd and identity(t) not in done]
                        if not batch:
                            continue
                        model = models[label]
                        record = {"model": label, "round": rnd}
                        session["loads"].append(record)
                        with studio.loaded(model, record) as instance:
                            worker = find_worker(model_root / model.relative_path)
                            record["runtime_settings"] = worker_settings(worker)
                            record["warmup"] = chat(studio.client, instance, WARMUP)
                            for task in batch:
                                row = run_task(studio, instance, worker, task, path.parent,
                                               engine=plan["engine"])
                                done[identity(task)] = row
                                print(f"[{len(done)}/{plan['planned']}] {identity(task)} | "
                                      f"{row['reason']} | {row['steps']} steps | "
                                      f"{row['elapsed_ms']/1000:.2f}s", flush=True)
                        save(manifest, path)
            finally:
                session["wall_seconds"] = perf_counter() - start
                manifest["finished"] = len(done)
                save(manifest, path)
        manifest["complete"] = len(done) == plan["planned"]
        save(manifest, path)
        agent_report(path.parent)
        return 0 if manifest["complete"] else 1


def agent_demo(studio, args, path, models):
    model = models[args.model]
    root = args.models_dir.expanduser()
    session = preflight_run(studio, [model], root)
    record = {"model": model.label}
    task = {"model": model.label, "scenario": args.case, "round": 1}
    path.parent.mkdir(parents=True)
    try:
        with studio.loaded(model, record) as instance:
            worker = find_worker(root / model.relative_path)
            record["warmup"] = chat(studio.client, instance, WARMUP)
            result = run_task(studio, instance, worker, task, path.parent)
        for step in read_log(path.with_name("traces.jsonl")):
            print(f"Step {step['step']} | {step['action']} | {step['observation']}")
        print(f"Outcome {result['reason']} | Record: {path.parent}")
        return int(not result["success"])
    finally:
        save({"command": "agent-demo", "environment": session["environment"],
              "model": record, "task": task, "options": OPTIONS}, path)


def contextual_calls(events):
    """Count valid calls that can add evidence or resolve a pending clarification."""
    unavailable = set()
    known = set()
    count = 0
    for event in events:
        if not event["tool_correct"]:
            continue
        action = event["action"]
        args = action["arguments"]
        if action["tool"] == "ask_user":
            count += 1
            continue
        ids = set(args["job_ids"]) if "job_ids" in args else {args["job_id"]}
        if not ids & unavailable and ids - known:
            count += 1
        outcome = event["observation"]
        if outcome.get("error") == "JOB_NOT_FOUND":
            unavailable.add(outcome["job_id"])
        known = set(event["state_after"]["evidence"])
    return count


def load_evaluation(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    plan = manifest["plan"]
    if plan["experiment"] != "agent":
        raise ValueError("Expected an agent evaluation")
    rows = load_tasks(root / "tasks.jsonl", plan)
    traces = {}
    for event in read_log(root / "traces.jsonl"):
        traces.setdefault(event["attempt_id"], []).append(event)
    for task in rows.values():
        events = traces.get(task["attempt_id"], [])
        if (any(e["task_id"] != task["task_id"] for e in events)
                or [e["step"] for e in events] != list(range(1, task["steps"] + 1))):
            raise ValueError(f"Incomplete terminal trace for {task['task_id']}")
        task["contextual_tool_calls"] = contextual_calls(events)
    if manifest["complete"] and len(rows) != plan["planned"]:
        raise ValueError("Agent evaluation is missing terminal tasks")
    return manifest, rows, traces


def latest_agent(root, engine=None):
    for path in sorted(root.glob("agent-eval-*/manifest.json"), reverse=True):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["complete"] and (engine is None or manifest["plan"]["engine"] == engine):
            return path.parent
    raise ValueError(f"No completed agent evaluation under {root}")


def group_metrics(label, plan, rows):
    planned = len(plan)
    fault_scenarios = {"correct-id", "timeout-once"}
    faulted = [r for r in rows if r["fault"]]
    fault_tasks = [r for r in rows if r["scenario"] in fault_scenarios]
    calls = sum(r["tool_calls"] for r in rows)
    correct_calls = sum(r["correct_tool_calls"] for r in rows)
    contextual = sum(r["contextual_tool_calls"] for r in rows)
    success = sum(r["success"] for r in rows)
    recovered = sum(r["success"] for r in faulted)
    stats = {"group": label, "planned": planned, "finished": len(rows), "success": success,
             "success_rate": success / planned if planned else None, "tool_calls": calls,
             "correct_tool_calls": correct_calls, "tool_accuracy": correct_calls / calls if calls else None,
             "contextual_tool_calls": contextual,
             "contextual_tool_accuracy": contextual / calls if calls else None,
             "faulted": len(faulted), "recovered": recovered,
             "recovery_rate": recovered / len(faulted) if faulted else None,
             "fault_not_triggered": len(fault_tasks) - len(faulted),
             "model_requests": sum(r["model_requests"] for r in rows),
             "invalid_actions": sum(r["invalid_actions"] for r in rows),
             "transport_retries": sum(r["transport_retries"] for r in rows)}
    for suffix, subset in (("", rows), ("_passed", [r for r in rows if r["success"]]),
                           ("_failed", [r for r in rows if not r["success"]])):
        stats[f"mean_steps{suffix}"] = mean(r["steps"] for r in subset) if subset else None
        stats[f"median_ms{suffix}"] = median(r["elapsed_ms"] for r in subset) if subset else None
        rss = [r["peak_rss_gib"] for r in subset if r["peak_rss_gib"] is not None]
        stats[f"median_rss_gib{suffix}"] = median(rss) if rss else None
    return stats


def agent_pairs(plan, rows):
    pairs = []
    for left, right in (("A", "C"), ("B", "C"), ("A", "D")):
        for case in (*plan["scenarios"], "all"):
            matches = [(r, rows.get(f"{right}/{r['scenario']}/{r['round']}"))
                       for r in rows.values() if r["model"] == left and
                       case in (r["scenario"], "all")]
            matches = [(a, b) for a, b in matches if b]
            diff = [a["elapsed_ms"] - b["elapsed_ms"] for a, b in matches]
            pairs.append({"pair": f"{left}-{right}", "scenario": case, "matched": len(matches),
                          "success_delta_pp": 100 * mean(int(a["success"]) - int(b["success"])
                                                         for a, b in matches) if matches else None,
                          "median_delta_ms": median(diff) if diff else None})
    return pairs


def agent_report(root, out=None):
    manifest, rows, traces = load_evaluation(root)
    plan = manifest["plan"]
    out = out or root / "report"
    out.mkdir(parents=True, exist_ok=True)

    def grouped(field, labels):
        return [group_metrics(label, [t for t in plan["schedule"] if t[field] == label],
                              [r for r in rows.values() if r[field] == label]) for label in labels]

    total = group_metrics("All", plan["schedule"], list(rows.values()))
    models = grouped("model", plan["weights"])
    scenarios = grouped("scenario", plan["scenarios"])
    breakdown = [group_metrics(f"{label}/{case}", [t for t in plan["schedule"]
                                                   if t["model"] == label and t["scenario"] == case],
                               [r for r in rows.values() if r["model"] == label and r["scenario"] == case])
                 for label in plan["weights"] for case in plan["scenarios"]]
    write_rows(out / "overall.csv", [total])
    write_rows(out / "models.csv", models)
    write_rows(out / "scenarios.csv", scenarios)
    write_rows(out / "model-scenarios.csv", breakdown)
    write_rows(out / "paired.csv", agent_pairs(plan, rows))
    write_rows(out / "outcomes.csv", [{k: v for k, v in r.items() if k != "final"} for r in rows.values()])

    def group_table(groups):
        return table(["Group", "Success", "Valid calls", "Contextual tool accuracy", "Recovery", "Mean steps",
                      "Median task ms", "Median peak GiB"],
                     [(s["group"], f"{s['success']}/{s['planned']}",
                       f"{s['correct_tool_calls']}/{s['tool_calls']}" if s["tool_calls"] else "N/A",
                       f"{s['contextual_tool_calls']}/{s['tool_calls']}" if s["tool_calls"] else "N/A",
                       f"{s['recovered']}/{s['faulted']}"
                       if s["faulted"] else "N/A", number(s["mean_steps"]),
                       number(s["median_ms"]), number(s["median_rss_gib"])) for s in groups])

    lines = ["# Multi-step agent evaluation", "",
             f"Run `{manifest['run_id']}`, engine **{plan['engine']}**. "
             f"{len(rows)}/{plan['planned']} tasks have terminal outcomes. "
             f"{sum(r['model_requests'] for r in rows.values())} model requests included "
             f"{sum(r['transport_retries'] for r in rows.values())} transport retries.", "",
             *group_table([*models, total]), "", *group_table(scenarios), "",
             "Valid calls pass schema and ID checks. Contextual accuracy also excludes re-reading "
             "a known missing job or only facts already in evidence. A valid first read that "
             "triggers a fault and a retry after a timeout are eligible. Both denominators count "
             "named tool proposals, including invalid arguments. Malformed JSON with no parsed "
             "action counts toward the step limit and invalid actions.", "",
             "A tool call can be valid and still encounter a scripted fault. The recovery denominator "
             "includes tasks that encountered the designated fault. Task time includes model decisions "
             "and local tool execution. Peak RSS is the maximum observed across the task's model "
             "requests. The CSVs include fault coverage and performance split by outcome.", "",
             "## Same-scenario Q4/Q8 trace", ""]
    left, right = rows.get("A/correct-id/1"), rows.get("C/correct-id/1")
    if left and right:
        a_trace, c_trace = traces[left["attempt_id"]], traces[right["attempt_id"]]
        first = next((a["step"] for a, c in zip(a_trace, c_trace)
                      if (a["action"], a["observation"]) != (c["action"], c["observation"])), None)
        if first is not None:
            lines += [f"The first different action or observation occurred at step {first}.", ""]
        elif len(a_trace) == len(c_trace):
            lines += ["The two trajectories had the same actions and observations.", ""]
        else:
            lines += [f"The two trajectories matched until step {min(len(a_trace), len(c_trace))}. "
                      "Their step counts then diverged.", ""]
    for task in (left, right):
        if task:
            lines += [f"### {task['task_id']} — {task['reason']}", ""]
            for step in traces[task["attempt_id"]]:
                proposal = json.dumps(step["action"]) if step["action"] else step["validation"]
                lines.append(f"- Step {step['step']} returned `{proposal}`. "
                             f"Observation `{json.dumps(step['observation'])}`.")
            lines.append("")
    failures = Counter((r["scenario"], r["reason"]) for r in rows.values() if not r["success"])
    if failures:
        lines += ["## Failure counts", "",
                  *table(["Scenario", "Reason", "Tasks"],
                         [(case, reason, count) for (case, reason), count in sorted(failures.items())]),
                  ""]
    failed = next((r for r in rows.values() if not r["success"]), None)
    if failed:
        lines += ["## Failure example", "", f"Task `{failed['task_id']}` ended with "
                  f"`{failed['reason']}` at step {failed['steps']}.",
                  f"Replay this scenario with `python -m bench agent demo --case "
                  f"{failed['scenario']} --model {failed['model']}`.", ""]
        for step in traces[failed["attempt_id"]]:
            lines.append(f"- Step {step['step']} recorded `{json.dumps(step['observation'])}`.")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Agent report: {out}", flush=True)
    return out
