"""Compare saved, matched agent results and optionally time a local scripted replay."""

from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from .agent import initial_state, run_plain
from .agent_eval import load_evaluation
from .report import table
from .summary import number, write_rows


def compare_evaluations(python_run, graph_run, out, overhead=False):
    base, plain, traces = load_evaluation(python_run)
    other, graph, graph_traces = load_evaluation(graph_run)
    plan = base["plan"]
    graph_plan = other["plan"]
    changed = {key for key in plan.keys() | graph_plan.keys() if plan.get(key) != graph_plan.get(key)}
    if (plan["engine"] != "python" or other["plan"]["engine"] != "langgraph"
            or changed != {"engine"} or not base["complete"] or not other["complete"]
            or plain.keys() != graph.keys()):
        raise ValueError("Comparison requires complete Python and LangGraph runs with matched protocols")

    out.mkdir(parents=True, exist_ok=True)
    pairs = []

    def trajectory(events):
        return [(step["prompt_sha256"], step.get("text"), step["observation"]) for step in events]

    for key, p in plain.items():
        g = graph[key]
        pp, gp = p["peak_rss_gib"], g["peak_rss_gib"]
        python_trace = trajectory(traces[p["attempt_id"]])
        graph_trace = trajectory(graph_traces[g["attempt_id"]])
        pairs.append({
            "task_id": key, "model": p["model"], "scenario": p["scenario"], "round": p["round"],
            "matching_trajectory": python_trace == graph_trace,
            "python_success": p["success"], "langgraph_success": g["success"],
            "python_steps": p["steps"], "langgraph_steps": g["steps"],
            "python_elapsed_ms": p["elapsed_ms"], "langgraph_elapsed_ms": g["elapsed_ms"],
            "delta_ms": g["elapsed_ms"] - p["elapsed_ms"],
            "delta_rss_gib": gp - pp if None not in (gp, pp) else None,
        })
    write_rows(out / "matched-tasks.csv", pairs)
    summary = []
    for label in ("all", *plan["weights"]):
        group = [r for r in pairs if label in ("all", r["model"])]
        rss = [r["delta_rss_gib"] for r in group if r["delta_rss_gib"] is not None]
        summary.append({
            "group": label, "pairs": len(group), "python_success": sum(p["python_success"] for p in group),
            "langgraph_success": sum(p["langgraph_success"] for p in group),
            "matching_trajectories": sum(p["matching_trajectory"] for p in group),
            "changed_outcomes": sum(p["python_success"] != p["langgraph_success"] for p in group),
            "python_mean_steps": mean(p["python_steps"] for p in group),
            "langgraph_mean_steps": mean(p["langgraph_steps"] for p in group),
            "median_delta_ms": median(r["delta_ms"] for r in group),
            "median_delta_rss_gib": median(rss) if rss else None,
        })
    write_rows(out / "comparison.csv", summary)
    lines = ["# Python versus LangGraph", "",
             f"Matched `{base['run_id']}` with `{other['run_id']}` by model, scenario and round.", "",
             *table(["Group", "Pairs", "Python success", "Graph success", "Changed results",
                     "Python mean decisions", "Graph mean decisions", "Median Δ ms", "Median Δ RSS GiB"],
                    [(s["group"], s["pairs"], s["python_success"], s["langgraph_success"],
                      s["changed_outcomes"], number(s["python_mean_steps"]),
                      number(s["langgraph_mean_steps"]), number(s["median_delta_ms"]),
                      number(s["median_delta_rss_gib"])) for s in summary]),
             "", f"{summary[0]['matching_trajectories']} of {len(pairs)} pairs matched on the full "
             "sequence of prompt hashes, raw model replies and observations.",
             "", "Differences use LangGraph minus Python for each matched pair. Live runtime includes "
             "inference, request timing variation, persistence and tool execution. Worker RSS excludes "
             "language-runtime memory for either scheduler.", ""]
    if overhead:
        data = replay_overhead(plain, traces)
        write_rows(out / "scripted-overhead.csv", data)
        lines += ["## Scripted timing", "",
                  "One recorded successful trajectory per scenario is replayed without LM Studio. "
                  "Each implementation receives the same decisions and produces the same outcome. "
                  "LangGraph timing includes SQLite persistence. The two runs alternate order.", "",
                  *table(["Scenario", "Repeats", "Python median ms", "Graph median ms", "Median Δ ms"],
                         [(r["scenario"], r["repeats"], number(r["python_median_ms"], 3),
                           number(r["langgraph_median_ms"], 3), number(r["median_delta_ms"], 3))
                          for r in data])]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Matched agent comparison: {out / 'report.md'}")


def replay_overhead(rows, traces, repetitions=20):
    from .graph_agent import run_graph

    samples = {}
    for task in rows.values():
        if task["success"] and task["scenario"] not in samples:
            entries = traces[task["attempt_id"]]
            samples[task["scenario"]] = [entry["text"] for entry in entries]
    if set(samples) != {task["scenario"] for task in rows.values()}:
        raise ValueError("Scripted timing requires a successful trajectory for each scenario")

    stats = []
    with TemporaryDirectory() as tmp:
        database = Path(tmp) / "overhead.sqlite3"
        for case, script in samples.items():
            plain, graph = [], []

            def timed(engine, sequence):
                arguments = iter(script)
                task = initial_state(case)

                def decide(prompt):
                    return {"text": next(arguments)}

                start = perf_counter_ns()
                if engine == "graph":
                    state = run_graph(task, decide, database, f"{case}-{sequence}")
                else:
                    state = run_plain(task, decide)
                duration = (perf_counter_ns() - start) / 1e6
                if state["status"] != "passed":
                    raise ValueError(f"Scripted replay did not pass for {case}")
                return duration, state["observations"]

            timed("graph", "warmup")
            timed("python", "warmup")
            for index in range(repetitions):
                order = ("python", "graph") if index % 2 == 0 else ("graph", "python")
                measurements = {engine: timed(engine, index) for engine in order}
                p, p_state = measurements["python"]
                g, g_state = measurements["graph"]
                if p_state != g_state:
                    raise ValueError(f"Scripted transitions diverged for {case}")
                plain.append(p)
                graph.append(g)
            stats.append({"scenario": case, "repeats": repetitions, "python_median_ms": median(plain),
                          "langgraph_median_ms": median(graph),
                          "median_delta_ms": median(g-p for g, p in zip(graph, plain))})
    return stats
