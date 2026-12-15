"""Command-line interface for local inference checks and benchmarks."""

import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

from .catalog import catalog
from .checks import CHECK_ERRORS, preflight, smoke_one
from .dataset import load_dataset
from .journal import save
from .plan import PRESETS, build_plan, preview, sampling_config
from .runner import benchmark
from .studio import Studio
from .summary import print_result, smoke_summary


def execute(studio, args, path):
    models = catalog()
    selected = [models[args.model]] if args.model else list(models.values())
    root = args.models_dir.expanduser()
    print("Checking LM Studio and hashing selected GGUF files...", flush=True)
    report = preflight(studio, selected, root)
    report["command"] = args.command
    save(report, path)
    env = report["environment"]
    print(f"{env['chip']} | LM Studio {env['lm_studio']} | {env['gguf_engine']}")
    print(f"Server: {report['server']} | Unverified weights: "
          f"{report['unverified_weight_bytes']/1e9:.2f} GB")
    if report["disk_free_bytes"] is not None:
        print(f"Free disk: {report['disk_free_bytes']/1e9:.2f} GB")
    for error in report["errors"]:
        print(f"Blocked: {error}", file=sys.stderr)

    ok = not report["errors"]
    for model in selected:
        row = report["models"][model.label]
        print(f"{model.label} {model.filename}: {row.get('error', row['status'])}", flush=True)
        if row["status"] != "ready":
            ok = False
            continue
        if args.command == "smoke" and not report["errors"]:
            try:
                smoke_one(studio, model, root, row)
                print_result(row)
            except CHECK_ERRORS as error:
                row.update(status="failed", error=str(error))
                print(f"  Failed: {error}", file=sys.stderr)
                ok = False
            finally:
                save(report, path)
    report["success"] = ok
    save(report, path)
    if args.command == "smoke":
        smoke_summary(selected, report, path.with_name("summary.csv"))
    print(f"Record: {path}")
    return 0 if ok else 1


def require_graph():
    try:
        from . import graph_agent
    except ImportError as error:
        raise RuntimeError("Install graph dependencies with pip install '.[graph]'.") from error
    return graph_agent


def main():
    parser = argparse.ArgumentParser(prog="python -m bench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    local = argparse.ArgumentParser(add_help=False)
    local.add_argument("--models-dir", type=Path, default=Path.home()/".lmstudio/models")
    local.add_argument("--port", type=int, default=1234)
    local.add_argument("--lms", default="lms", help="Local lms executable")
    local.add_argument("--out", type=Path, default=Path("runs"))
    for name in ("doctor", "smoke"):
        check = commands.add_parser(name, parents=[local])
        check.add_argument("--model", choices=list("ABCD"), help="Check one configuration only")

    demo = commands.add_parser("demo", parents=[local], help="Execute one validated tool action")
    demo.add_argument("--case", choices=["compare-two-jobs"], required=True)
    demo.add_argument("--model", choices=list("ABCD"), default="D")
    demo.add_argument("--compare-run", type=Path, help="Show available saved T2 answers first")

    validate = commands.add_parser("validate", help="Check a JSONL dataset offline")
    run = commands.add_parser("run", parents=[local], help="Run or preview a benchmark")
    for cmd in (validate, run):
        cmd.add_argument("--dataset", type=Path, help="Use every case in a custom JSONL file")
    run.add_argument("--preset", choices=PRESETS)
    run.add_argument("--config", type=Path, help="Run the independent sampling experiment")
    report = commands.add_parser("report", help="Rebuild a report offline")
    source = report.add_mutually_exclusive_group(required=True)
    source.add_argument("--latest", action="store_true")
    source.add_argument("--run-dir", type=Path)
    report.add_argument("--runs-root", type=Path, default=Path("runs"))
    report.add_argument("--out", type=Path)
    report.add_argument("--compare-full", type=Path, help="Matched Full baseline for a sampling report")
    mode = run.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preview without loading models")
    mode.add_argument("--resume", action="store_true", help="Resume the latest matching plan")
    agent = commands.add_parser("agent", help="Run and score multi-step job comparisons")
    agent_commands = agent.add_subparsers(dest="agent_command", required=True)
    agent_report = agent_commands.add_parser("report", help="Rebuild a saved agent report")
    agent_source = agent_report.add_mutually_exclusive_group(required=True)
    agent_source.add_argument("--latest", action="store_true")
    agent_source.add_argument("--run-dir", type=Path)
    agent_report.add_argument("--runs-root", type=Path, default=Path("runs"))
    agent_report.add_argument("--out", type=Path)
    agent_report.add_argument("--engine", choices=["python", "langgraph"], help="Filter --latest")
    agent_demo = agent_commands.add_parser("demo", parents=[local])
    agent_demo.add_argument("--case", choices=["compare-two-jobs", "missing-id", "correct-id", "timeout-once"],
                            required=True)
    agent_demo.add_argument("--model", choices=list("ABCD"), default="C")
    agent_eval = agent_commands.add_parser("eval", parents=[local])
    agent_eval.add_argument("--config", type=Path)
    agent_eval.add_argument("--engine", choices=["python", "langgraph"], default="python")
    agent_mode = agent_eval.add_mutually_exclusive_group()
    agent_mode.add_argument("--dry-run", action="store_true")
    agent_mode.add_argument("--resume", action="store_true")
    agent_compare = agent_commands.add_parser("compare", help="Compare matched Python and LangGraph runs")
    agent_compare.add_argument("--python-run", type=Path, required=True)
    agent_compare.add_argument("--graph-run", type=Path, required=True)
    agent_compare.add_argument("--out", type=Path, required=True)
    agent_compare.add_argument("--scripted-overhead", action="store_true")
    graph = agent_commands.add_parser("graph", help="Start, inspect or resume a persisted LangGraph task")
    graph_commands = graph.add_subparsers(dest="graph_command", required=True)
    checkpoint = argparse.ArgumentParser(add_help=False)
    checkpoint.add_argument("--checkpoint", type=Path, required=True)
    checkpoint.add_argument("--thread-id", required=True)
    graph_start = graph_commands.add_parser("start", parents=[local, checkpoint])
    graph_start.add_argument("--case", choices=["compare-two-jobs", "missing-id", "correct-id", "timeout-once"],
                             required=True)
    graph_start.add_argument("--model", choices=list("ABCD"), default="C")
    graph_commands.add_parser("inspect", parents=[checkpoint])
    graph_resume = graph_commands.add_parser("resume", parents=[local, checkpoint])
    graph_resume.add_argument("--reply", help="Confirmed fictional job ID when clarification is pending")
    args = parser.parse_args()

    if args.command == "report":
        from .report import reconstruct
        try:
            reconstruct(args.run_dir, args.runs_root, args.out, args.compare_full)
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))
        return 0

    if args.command in ("run", "validate"):
        try:
            dataset = load_dataset(args.dataset)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if args.command == "validate":
            print(f"Valid: {len(dataset.cases)} cases | SHA-256: {dataset.sha256}")
            return 0
        models = catalog()
        try:
            if args.config and (args.preset or args.dataset):
                parser.error("--config cannot be combined with --preset or --dataset")
            config = sampling_config(args.config) if args.config else None
            plan = build_plan(dataset, config["preset"] if config else args.preset or "standard",
                              models, config)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        preview(plan)
        if args.dry_run:
            return 0

    if args.command == "agent":
        from .agent_eval import agent_report, evaluation_plan, latest_agent

        try:
            if args.agent_command == "report":
                agent_report(args.run_dir or latest_agent(args.runs_root, args.engine), args.out)
                return 0
            if args.agent_command == "compare":
                if args.scripted_overhead:
                    require_graph()
                from .agent_compare import compare_evaluations

                compare_evaluations(args.python_run, args.graph_run, args.out, args.scripted_overhead)
                return 0
            graph_requested = (args.agent_command == "graph"
                               or (args.agent_command == "eval" and args.engine == "langgraph"))
            if graph_requested and not getattr(args, "dry_run", False):
                graph_module = require_graph()
                if args.agent_command == "graph" and args.graph_command == "inspect":
                    info = graph_module.inspect_checkpoint(args.checkpoint.expanduser(), args.thread_id)
                    print(json.dumps(info, indent=2))
                    return 0
            models = catalog()
            if args.agent_command == "eval":
                plan = evaluation_plan(models, args.config, engine=args.engine)
                print(f"Agent evaluation | {plan['engine']} | {plan['planned']} planned tasks", flush=True)
                if args.dry_run:
                    return 0
        except (*CHECK_ERRORS, sqlite3.Error) as error:
            parser.error(str(error))

    if not 1 <= args.port <= 65535:
        parser.error("Invalid port")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    kind = f"agent-{args.agent_command}" if args.command == "agent" else args.command
    path = args.out / f"{kind}-{stamp}" / "manifest.json"
    headers = {}
    if token := os.getenv("LM_API_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=90,
                      trust_env=False, headers=headers) as client:
        studio = Studio(client, args.lms)
        if args.command == "run":
            try:
                return benchmark(studio, args, path, models, dataset, plan)
            except KeyboardInterrupt:
                print("Interrupted. Repeat the command with --resume.", file=sys.stderr)
                return 130
            except CHECK_ERRORS as error:
                print(f"Benchmark stopped: {error}", file=sys.stderr)
                return 1
        if args.command == "agent":
            from .agent_eval import agent_demo, evaluate

            try:
                if args.agent_command == "eval":
                    return evaluate(studio, args, path, models, plan)
                if args.agent_command == "graph":
                    return graph_module.interactive_graph(studio, args, models)
                return agent_demo(studio, args, path, models)
            except KeyboardInterrupt:
                if args.agent_command == "graph":
                    print("Interrupted. Inspect the checkpoint before resuming.", file=sys.stderr)
                else:
                    print("Agent interrupted. Repeat an evaluation with --resume.", file=sys.stderr)
                return 130
            except (*CHECK_ERRORS, sqlite3.Error) as error:
                print(f"Agent stopped: {error}", file=sys.stderr)
                return 1
        if args.command == "demo":
            from .demo import demo

            try:
                return demo(studio, args, path, catalog())
            except CHECK_ERRORS as error:
                print(f"Demo stopped: {error}", file=sys.stderr)
                return 1
        path.parent.mkdir(parents=True)
        return execute(studio, args, path)


if __name__ == "__main__":
    raise SystemExit(main())
