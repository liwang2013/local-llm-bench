"""Run scheduled cases against one verified local model at a time."""

import json
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
from statistics import mean
from time import perf_counter

import httpx

from .checks import CHECK_ERRORS, preflight, worker_settings
from .grading import grade
from .journal import Journal, lock_run, open_run, save, verify_schedule
from .memory import MemorySampler, find_worker
from .stream import IncompleteStream, OPTIONS, WARMUP, chat
from .summary import benchmark_summary, number

RETRYABLE = (IncompleteStream, httpx.TimeoutException, httpx.ReadError, httpx.RemoteProtocolError)


def run_case(client, instance, worker, case, identity, journal, system_prompt, options=None):
    label, case_id, round_number = identity
    start = 2 if identity in journal.pending else 1
    for attempt in range(start, 3):
        row = {
            "model": label, "case_id": case_id, "round": round_number,
            "category": case.category, "attempt": attempt, "instance": instance,
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        start_attempt = perf_counter()
        sampler = MemorySampler(worker, strict=False) if worker is not None else None
        try:
            with sampler if sampler is not None else nullcontext():
                result = chat(client, instance, case.prompt, system_prompt=system_prompt,
                              options=options)
            correct, reason = grade(case, result["text"])
            row.update(status="answered", correct=correct, reason=reason,
                       measurement=result)
        except CHECK_ERRORS as error:
            retry = isinstance(error, RETRYABLE) and attempt == 1
            row.update(status="retry" if retry else "failed", error=str(error))
            if partial := getattr(error, "partial", None):
                row["partial_measurement"] = partial
        if sampler is not None:
            if sampler.samples and sampler.error is None:
                row["memory"] = sampler.summary()
            elif sampler.error:
                row["memory_error"] = str(sampler.error)
        if attempt == 2 and identity in journal.pending:
            previous = next(r for r in reversed(journal.history) if
                            (r["model"], r["case_id"], r["round"]) == identity)
            row["wall_seconds"] = perf_counter() - start_attempt + previous.get("wall_seconds", 0)
        else:
            row["wall_seconds"] = perf_counter() - start_attempt
        journal.append(row)
        if row["status"] != "retry":
            return row


class Progress:
    """Estimate remaining request and model switch time from observed samples."""

    def __init__(self, plan, journal, started, loads):
        per_model = len(plan["case_ids"]) * len(plan["rounds"])
        self.pending = Counter({label: per_model for label in plan["weights"]})
        self.wall = defaultdict(list)
        self.started = started
        self.switches = loads
        self.switch_times = []
        for row in journal.results.values():
            self.observe(row)

    def observe(self, row):
        self.pending[row["model"]] -= 1
        if "wall_seconds" in row:
            self.wall[row["model"]].append(row["wall_seconds"])

    def eta(self):
        pending = +self.pending
        if any(len(self.wall[k]) < 2 for k in pending) or (self.switches and not self.switch_times):
            return "pending more samples"
        seconds = sum(mean(self.wall[k]) * count for k, count in pending.items())
        if self.switch_times:
            seconds += mean(self.switch_times) * self.switches
        return f"{seconds:.0f}s"


def print_progress(row, plan, journal, progress):
    prefix = (f"{plan['experiment']}/{plan['preset']} [{len(journal.results)}/{plan['planned']}] "
              f"{row['model']} round {row['round']} {row['case_id']} | "
              f"elapsed {perf_counter()-progress.started:.0f}s | ETA {progress.eta()}")
    if row["status"] == "failed":
        print(f"{prefix} | Failed: {row['error']}", flush=True)
        return
    result = row["measurement"]
    tps = number(result["stats"].get("tokens_per_second"))
    e2e = number(result["end_to_end_tokens_per_second"])
    peak = row.get("memory", {}).get("peak_rss_bytes")
    rss = number(peak / 2**30 if peak is not None else None)
    print(f"{prefix} | {row['reason']} | first text {result['first_text_ms']:.1f} ms"
          f" | total {result['elapsed_ms']:.1f} ms | TPS {tps} | E2E TPS {e2e}"
          f" | peak RSS {rss} GiB", flush=True)


def run_schedule(studio, root, plan, models, dataset, journal, session, started, persist):
    remaining_loads = sum(
        any((label, case_id, batch["round"]) not in journal.results for case_id in batch["cases"])
        for batch in plan["rounds"] for label in batch["models"]
    )
    progress = Progress(plan, journal, started, remaining_loads)
    for batch in plan["rounds"]:
        for label in batch["models"]:
            todo = [(label, case_id, batch["round"]) for case_id in batch["cases"]
                    if (label, case_id, batch["round"]) not in journal.results]
            if not todo:
                continue
            model = models[label]
            record = {"model": label, "round": batch["round"]}
            session["loads"].append(record)
            load_started = perf_counter()
            progress.switches -= 1
            unloading = None
            try:
                with studio.loaded(model, record) as instance:
                    record["load_seconds"] = perf_counter() - load_started
                    try:
                        try:
                            worker = find_worker(root / model.relative_path)
                        except CHECK_ERRORS as error:
                            worker = None
                            record["memory_error"] = str(error)
                        record["runtime_settings"] = worker_settings(worker) if worker else None
                        warmup_started = perf_counter()
                        record["warmup"] = chat(studio.client, instance, WARMUP)
                        record["warmup_seconds"] = perf_counter() - warmup_started
                        persist()
                        for identity in todo:
                            case = dataset.cases[identity[1]]
                            row = run_case(studio.client, instance, worker, case, identity,
                                           journal, plan["system_prompt"], plan.get("options", OPTIONS))
                            progress.observe(row)
                            print_progress(row, plan, journal, progress)
                    finally:
                        unloading = perf_counter()
            finally:
                if unloading is not None:
                    record["unload_seconds"] = perf_counter() - unloading
                    if "warmup_seconds" in record:
                        progress.switch_times.append(record["load_seconds"] + record["warmup_seconds"]
                                                     + record["unload_seconds"])
                persist()


def benchmark(studio, args, path, models, dataset, plan):
    path, _ = open_run(path, plan, args.resume)
    with lock_run(path):
        return run_locked(studio, args, path, models, dataset, plan)


def run_locked(studio, args, path, models, dataset, plan):
    # Reload after taking the lock in case the previous writer just finished.
    report = json.loads(path.read_text(encoding="utf-8"))
    complete = report.get("complete", False)
    journal = Journal(path.with_name("requests.jsonl"), report["run_id"], repair=not complete)
    verify_schedule(plan, journal, complete)
    summary_path = path.with_name("summary.csv")
    print(f"Run: {path.parent} | Already finished: {len(journal.results)}", flush=True)
    if complete and summary_path.exists():
        print(f"Already complete. Rebuild any report with: python -m bench report --run-dir "
              f"{path.parent}", flush=True)
        return int(bool(report["failed"]))
    if len(journal.results) < plan["planned"]:
        started = perf_counter()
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
            run_schedule(studio, root, plan, models, dataset, journal, session,
                         started, lambda: save(report, path))
        finally:
            session["wall_seconds"] = perf_counter() - started
            report["wall_seconds"] = sum(s.get("wall_seconds", 0) for s in report["sessions"])
            report["finished"] = len(journal.results)
            report["attempts"] = journal.attempts
            save(report, path)

    report["complete"] = len(journal.results) == plan["planned"]
    report["failed"] = sum(r["status"] == "failed" for r in journal.results.values())
    report["correct"] = sum(r.get("correct", False) for r in journal.results.values())
    save(report, path)
    benchmark_summary(plan, list(journal.results.values()), summary_path, journal.history)
    print(f"Record: {path}")
    return 0 if report["complete"] and not report["failed"] else 1
