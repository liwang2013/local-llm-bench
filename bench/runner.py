"""Run scheduled cases against one verified local model at a time."""

from datetime import datetime, timezone
from time import perf_counter

import httpx

from .checks import CHECK_ERRORS, preflight, worker_settings
from .grading import grade
from .journal import Journal, open_run, save
from .memory import MemorySampler, find_worker
from .stream import IncompleteStream, WARMUP, chat
from .summary import benchmark_summary, number

RETRYABLE = (IncompleteStream, httpx.TimeoutException, httpx.ReadError, httpx.RemoteProtocolError)


def run_case(client, instance, worker, case, identity, journal, system_prompt):
    label, case_id, round_number = identity
    start = 2 if identity in journal.pending else 1
    for attempt in range(start, 3):
        row = {
            "model": label, "case_id": case_id, "round": round_number,
            "category": case.category, "attempt": attempt, "instance": instance,
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            with MemorySampler(worker) as sampler:
                result = chat(client, instance, case.prompt, system_prompt=system_prompt)
            correct, reason = grade(case, result["text"])
            row.update(status="answered", correct=correct, reason=reason,
                       measurement=result, memory=sampler.summary())
        except CHECK_ERRORS as error:
            retry = isinstance(error, RETRYABLE) and attempt == 1
            row.update(status="retry" if retry else "failed", error=str(error))
        journal.append(row)
        if row["status"] != "retry":
            return row


def print_progress(row, completed, planned):
    prefix = f"[{completed}/{planned}] {row['model']} round {row['round']} {row['case_id']}"
    if row["status"] == "failed":
        print(f"{prefix} | Failed: {row['error']}", flush=True)
        return
    result = row["measurement"]
    tps = number(result["stats"].get("tokens_per_second"))
    e2e = number(result["end_to_end_tokens_per_second"])
    print(f"{prefix} | {row['reason']} | first text {result['first_text_ms']:.1f} ms"
          f" | total {result['elapsed_ms']:.1f} ms | TPS {tps} | E2E TPS {e2e}"
          f" | peak RSS {row['memory']['peak_rss_bytes']/2**30:.2f} GiB", flush=True)


def run_schedule(studio, root, plan, models, dataset, journal, session):
    for batch in plan["rounds"]:
        for label in batch["models"]:
            todo = [(label, case_id, batch["round"]) for case_id in batch["cases"]
                    if (label, case_id, batch["round"]) not in journal.results]
            if not todo:
                continue
            model = models[label]
            record = {"model": label, "round": batch["round"]}
            session["loads"].append(record)
            started = perf_counter()
            with studio.loaded(model, record) as instance:
                worker = find_worker(root / model.relative_path)
                record["runtime_settings"] = worker_settings(worker)
                record["load_seconds"] = perf_counter() - started
                record["warmup"] = chat(studio.client, instance, WARMUP)
                for identity in todo:
                    case = dataset.cases[identity[1]]
                    row = run_case(studio.client, instance, worker, case, identity,
                                   journal, plan["system_prompt"])
                    print_progress(row, len(journal.results), plan["planned"])
                unloading = perf_counter()
            record["unload_seconds"] = perf_counter() - unloading


def benchmark(studio, args, path, models, dataset, plan):
    path, report = open_run(path, plan, args.resume)
    journal = Journal(path.with_name("requests.jsonl"), report["run_id"])
    print(f"Run: {path.parent} | Already finished: {len(journal.results)}", flush=True)
    if len(journal.results) < plan["planned"]:
        root = args.models_dir.expanduser()
        print("Checking LM Studio and verifying weights...", flush=True)
        session = preflight(studio, models.values(), root)
        session["loads"] = []
        report["sessions"].append(session)
        save(report, path)
        errors = session["errors"] + [row["error"] for row in session["models"].values()
                                     if row["status"] == "blocked"]
        if errors:
            raise RuntimeError("Preflight failed: " + " | ".join(errors))
        try:
            run_schedule(studio, root, plan, models, dataset, journal, session)
        finally:
            report["finished"] = len(journal.results)
            report["attempts"] = journal.attempts
            save(report, path)

    report["complete"] = len(journal.results) == plan["planned"]
    report["failed"] = sum(r["status"] == "failed" for r in journal.results.values())
    report["correct"] = sum(r.get("correct", False) for r in journal.results.values())
    save(report, path)
    benchmark_summary(plan, list(journal.results.values()), path.with_name("summary.csv"))
    print(f"Record: {path}")
    return 0 if report["complete"] and not report["failed"] else 1
