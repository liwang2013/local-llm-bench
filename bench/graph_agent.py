"""LangGraph execution with SQLite checkpoints and a resumable clarification node."""

import json
from copy import deepcopy
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from langsmith import tracing_context

from .agent import (GRADER_VERSION, MAX_STEPS, PROMPT_VERSION, SCENARIOS, TOOL_VERSION,
                    apply_step, choose_step, initial_state, live_decider, wants_reply)
from .agent_eval import preflight_run
from .jobs import OFFICE_DAYS
from .journal import lock_run
from .memory import find_worker
from .stream import OPTIONS, WARMUP, chat
from .studio import CONTEXT


class WorkflowState(TypedDict, total=False):
    task: dict
    pending: dict | None
    protocol: dict


def protocol_for(model):
    return {"model": model.label, "sha256": model.sha256, "context": CONTEXT, "options": OPTIONS,
            "prompt_version": PROMPT_VERSION, "tool_version": TOOL_VERSION,
            "grader_version": GRADER_VERSION, "max_steps": MAX_STEPS}


def compile_graph(decide, checkpointer):
    def decision(state):
        return {"pending": choose_step(state["task"], decide)}

    def execute(state):
        task = apply_step(deepcopy(state["task"]), deepcopy(state["pending"]))
        return {"task": task, "pending": None}

    def clarification(state):
        task = deepcopy(state["task"])
        pending = deepcopy(state["pending"])
        reply = interrupt({"field": task["missing_field"], "confirmed_ids": task["confirmed_ids"]})
        return {"task": apply_step(task, pending, reply), "pending": None}

    def choose_edge(state):
        pending = state["pending"]
        if wants_reply(pending):
            return "clarification"
        if pending["validation"] is None and pending["action"]["tool"] == "final":
            return "finish"
        return "tool"

    def continue_edge(state):
        return "decision" if state["task"]["status"] == "running" else END

    graph = StateGraph(WorkflowState)
    graph.add_node("decision", decision)
    graph.add_node("tool", execute)
    graph.add_node("clarification", clarification)
    graph.add_node("finish", execute)
    graph.add_edge(START, "decision")
    graph.add_conditional_edges("decision", choose_edge, ["tool", "clarification", "finish"])
    for node in ("tool", "clarification", "finish"):
        graph.add_conditional_edges(node, continue_edge, ["decision", END])
    return graph.compile(checkpointer=checkpointer)


def thread_config(thread_id):
    if not thread_id.strip():
        raise ValueError("A non-empty thread ID is required")
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": MAX_STEPS * 2 + 5}


def advance(graph, payload, config, *, seen=0, on_step=None):
    with tracing_context(enabled=False):
        for values in graph.stream(payload, config, stream_mode="values", durability="sync"):
            if on_step and "task" in values:
                for step in values["task"]["steps"][seen:]:
                    on_step(step)
                    seen += 1
    return graph.get_state(config)


def pending_interrupt(snapshot):
    return next((item.value for task in snapshot.tasks for item in task.interrupts), None)


def run_graph(state, decide, database, thread_id, on_step=None):
    """Use the same simulated user reply as the plain Python evaluation."""
    with SqliteSaver.from_conn_string(str(database)) as checkpointer:
        graph = compile_graph(decide, checkpointer)
        config = thread_config(thread_id)
        snapshot = advance(graph, {"task": state}, config, on_step=on_step)
        while pending_interrupt(snapshot):
            task = snapshot.values["task"]
            snapshot = advance(graph, Command(resume=SCENARIOS[task["case"]].reply), config,
                               seen=len(task["steps"]), on_step=on_step)
        return snapshot.values["task"]


def inspection(snapshot):
    if not snapshot.values:
        raise ValueError("No checkpoint exists for this thread ID")
    task = snapshot.values["task"]
    return {
        "protocol": snapshot.values.get("protocol"),
        "scenario": task["case"], "status": task["status"], "reason": task["reason"],
        "next_nodes": list(snapshot.next), "interrupt": pending_interrupt(snapshot),
        "steps": len(task["steps"]), "evidence": task["evidence"],
        "confirmed_ids": task["confirmed_ids"], "observations": task["observations"],
        "final": task["final"],
        "checkpoint_id": snapshot.config.get("configurable", {}).get("checkpoint_id"),
    }


def inspect_checkpoint(database: Path, thread_id: str):
    if not database.is_file():
        raise ValueError("Checkpoint database does not exist")
    with SqliteSaver.from_conn_string(str(database)) as checkpointer:
        graph = compile_graph(None, checkpointer)
        return inspection(graph.get_state(thread_config(thread_id)))


def interactive_graph(studio, args, models):
    resume = args.graph_command == "resume"
    database = args.checkpoint.expanduser()
    config = thread_config(args.thread_id)
    if resume and not database.is_file():
        raise ValueError("Checkpoint database does not exist")
    database.parent.mkdir(parents=True, exist_ok=True)

    with lock_run(database.with_name(database.name + ".writer")), \
         SqliteSaver.from_conn_string(str(database)) as checkpointer:
        snapshot = compile_graph(None, checkpointer).get_state(config)
        if resume:
            info = inspection(snapshot)
            if info["status"] != "running" or not info["next_nodes"]:
                raise ValueError("Thread already has a terminal result")
            if info["interrupt"]:
                if args.reply not in OFFICE_DAYS or args.reply in info["confirmed_ids"]:
                    raise ValueError("Enter a different known fictional job ID with --reply")
                payload = Command(resume=args.reply)
            else:
                if args.reply is not None:
                    raise ValueError("This checkpoint can resume without a user reply")
                payload = None
            if not info["protocol"]:
                raise ValueError("Use an interactive thread created by agent graph start")
            model = models[info["protocol"]["model"]]
            if info["protocol"] != protocol_for(model):
                raise ValueError("Checkpoint benchmark protocol does not match the current configuration")
        else:
            if snapshot.values:
                raise ValueError("Thread already exists. Resume it or choose a new thread ID.")
            model = models[args.model]
            payload = {"task": initial_state(args.case), "protocol": protocol_for(model)}

        root = args.models_dir.expanduser()
        preflight_run(studio, [model], root)
        record = {"model": model.label}
        with studio.loaded(model, record) as instance:
            worker = find_worker(root / model.relative_path)
            chat(studio.client, instance, WARMUP)
            graph = compile_graph(live_decider(studio.client, instance, worker), checkpointer)
            finished = advance(graph, payload, config)
        info = inspection(finished)
        print(json.dumps(info, indent=2))
        return int(info["status"] == "failed")
