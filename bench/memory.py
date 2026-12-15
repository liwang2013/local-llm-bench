"""Sample only a llama-server process mapping the exact verified GGUF."""

import os
import shutil
from pathlib import Path
from threading import Event, Thread
from time import perf_counter_ns

import psutil

from .studio import command


def find_worker(path: Path) -> psutil.Process:
    # On macOS mmap'ed files can appear as txt entries only in lsof.
    if not shutil.which("lsof"):
        raise RuntimeError("Install lsof to identify the inference worker")
    output = command("lsof", "-nP", "-t", str(path))
    matches = []
    for pid in set(output.splitlines()):
        try:
            process = psutil.Process(int(pid))
            if process.name() == "llama-server":
                matches.append(process)
        except psutil.NoSuchProcess:
            continue
    if len(matches) != 1:
        raise RuntimeError("Cannot attribute this GGUF to a unique llama-server")
    return matches[0]


def probe():
    return {
        "psutil": psutil.__version__,
        "rss_access": psutil.Process(os.getpid()).memory_info().rss > 0,
        "lsof": bool(shutil.which("lsof")),
    }


class MemorySampler:
    def __init__(self, worker, interval=0.1, *, strict=True):
        self.worker = worker
        self.interval = interval
        self.samples = []
        self.done = Event()
        self.thread = Thread(target=self._poll, daemon=True)
        self.error = None
        self.strict = strict

    def _sample(self):
        if not self.worker.is_running():
            raise RuntimeError("Inference worker exited")
        self.samples.append({"time_ns": perf_counter_ns(),
                             "rss_bytes": self.worker.memory_info().rss})

    def _poll(self):
        while not self.done.wait(self.interval):
            try:
                self._sample()
            except (RuntimeError, psutil.Error) as error:
                self.error = error
                return

    def __enter__(self):
        try:
            self._sample()
        except (RuntimeError, psutil.Error) as error:
            self.error = error
            if self.strict:
                raise
        else:
            self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.done.set()
        if self.thread.ident is not None:
            self.thread.join()
        if self.error is None:
            try:
                self._sample()
            except (RuntimeError, psutil.Error) as error:
                self.error = error
        if self.strict and self.error and exc_type is None:
            raise self.error

    def summary(self):
        return {
            "pid": self.worker.pid,
            "role": "llama-server",
            "interval_ms": self.interval * 1000,
            "peak_rss_bytes": max(s["rss_bytes"] for s in self.samples),
            "samples": self.samples,
        }
