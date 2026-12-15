"""Persist each attempt and reconstruct unique results for a matching run."""

import json
import os


def save(report, path):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def open_run(path, plan, resume):
    if resume:
        for previous in sorted(path.parent.parent.glob("run-*/manifest.json"), reverse=True):
            report = json.loads(previous.read_text(encoding="utf-8"))
            if report["plan"] == plan:
                return previous, report
        print("No matching plan. Starting a new run.")
    path.parent.mkdir(parents=True)
    report = {"run_id": path.parent.name, "plan": plan, "sessions": [], "complete": False}
    save(report, path)
    return path, report


def key(row):
    return row["model"], row["case_id"], row["round"]


class Journal:
    """Each attempt is either retryable or terminal. Never grade a retry twice."""

    def __init__(self, path, run_id):
        self.path = path
        self.run_id = run_id
        self.results = {}
        self.pending = set()
        self.attempts = 0
        if path.exists():
            with path.open("rb+") as file:
                for line in file:
                    if not line.endswith(b"\n"):
                        # A crash can leave only the last append incomplete.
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

    def append(self, row):
        row["run_id"] = self.run_id
        data = json.dumps(row, allow_nan=False) + "\n"
        self._apply(row)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
