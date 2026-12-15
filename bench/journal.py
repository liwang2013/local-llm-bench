"""Persist each attempt and reconstruct unique results for a matching run."""

import json
import os
from contextlib import contextmanager


def save(report, path):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def open_run(path, plan, resume, prefix="run"):
    # Phase 2 manifests predate additive metadata but use the same frozen protocol.
    metadata = {"experiment", "schedule_seed", "inference_seed", "prompt_version", "cases"}

    def matches(previous):
        return previous == plan or (
            plan.get("experiment") == "benchmark" and "experiment" not in previous
            and previous == {k: v for k, v in plan.items() if k not in metadata}
        )

    if resume:
        for previous in sorted(path.parent.parent.glob(f"{prefix}-*/manifest.json"), reverse=True):
            report = json.loads(previous.read_text(encoding="utf-8"))
            if matches(report["plan"]):
                return previous, report
        print("No matching plan. Starting a new run.")
    path.parent.mkdir(parents=True)
    report = {"run_id": path.parent.name, "plan": plan, "sessions": [], "complete": False}
    save(report, path)
    return path, report


def key(row):
    return row["model"], row["case_id"], row["round"]


def verify_schedule(plan, journal, complete=False):
    planned = {(label, case, batch["round"])
               for batch in plan["rounds"] for label in batch["models"] for case in batch["cases"]}
    existing = set(journal.results)
    if (len(planned) != plan["planned"] or (existing | journal.pending) - planned
            or (complete and existing != planned)):
        raise ValueError("Request history does not match the frozen schedule")


class Journal:
    """Each attempt is either retryable or terminal. Never grade a retry twice."""

    def __init__(self, path, run_id, *, repair=True):
        self.path = path
        self.run_id = run_id
        self.results = {}
        self.pending = set()
        self.attempts = 0
        self.history = []
        if path.exists():
            with path.open("rb+" if repair else "rb") as file:
                for line in file:
                    if not line.endswith(b"\n"):
                        # A crash can leave only the last append incomplete.
                        if repair:
                            file.truncate(file.tell() - len(line))
                        break
                    self._apply(json.loads(line))

    def _apply(self, row):
        identity = key(row)
        expected = 2 if identity in self.pending else 1
        if (row["run_id"] != self.run_id or identity in self.results
                or row["attempt"] != expected):
            raise ValueError(f"Inconsistent request history for {identity}")
        if row["status"] == "retry" and expected == 1:
            self.pending.add(identity)
        elif row["status"] in ("answered", "failed"):
            self.pending.discard(identity)
            self.results[identity] = row
        else:
            raise ValueError(f"Invalid attempt status for {identity}")
        self.attempts += 1
        self.history.append(row)

    def append(self, row):
        row["run_id"] = self.run_id
        data = json.dumps(row, allow_nan=False) + "\n"
        self._apply(row)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())


@contextmanager
def lock_run(path):
    """Prevent overlapping writers, with release on process exit."""
    import fcntl

    with path.with_suffix(".lock").open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Run in progress: {path.parent}") from error
        yield
