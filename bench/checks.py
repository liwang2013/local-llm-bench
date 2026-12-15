"""Preflight diagnostics and the four-configuration smoke run."""

import platform
import plistlib
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import httpx
import psutil

from .memory import MemorySampler, find_worker, probe
from .stream import OPTIONS, PROMPT, WARMUP, chat
from .studio import command

CHECK_ERRORS = (OSError, ValueError, RuntimeError, subprocess.SubprocessError,
                httpx.HTTPError, psutil.Error, KeyError, TypeError)


def optional(*args):
    try:
        return command(*args)
    except CHECK_ERRORS:
        return None


def environment(studio):
    version = None
    plist = Path("/Applications/LM Studio.app/Contents/Info.plist")
    if plist.exists():
        with plist.open("rb") as stream:
            version = plistlib.load(stream).get("CFBundleShortVersionString")
    runtime = optional(studio.executable, "runtime", "ls") or ""
    return {
        "os": platform.platform(),
        "macos": platform.mac_ver()[0] or None,
        "chip": optional("sysctl", "-n", "machdep.cpu.brand_string") or platform.machine(),
        "ram_bytes": psutil.virtual_memory().total,
        "power": optional("pmset", "-g", "batt"),
        "lm_studio": version,
        "lms": optional(studio.executable, "--version"),
        "gguf_engine": next((line.split()[0] for line in runtime.splitlines()
                             if "llama.cpp" in line and "✓" in line), None),
    }


def preflight(studio, models, root):
    report = {"server": str(studio.client.base_url), "errors": [], "models": {},
              "environment": environment(studio), "memory": probe()}
    errors = report["errors"]
    if not all(report["memory"].values()):
        errors.append("RSS sampling requires lsof and process memory access")
    if not report["environment"]["gguf_engine"]:
        errors.append("No selected llama.cpp runtime found in lms runtime ls")
    if not root.is_dir():
        errors.append("Model directory not found. Set --models-dir.")
    free = shutil.disk_usage(root).free if root.is_dir() else None
    report["disk_free_bytes"] = free
    try:
        studio.models()
    except CHECK_ERRORS as error:
        errors.append(f"LM Studio API unavailable: {error}")
    try:
        inventory = studio.listing("ls")
        report["loaded_count"] = len(studio.listing("ps"))
        if report["loaded_count"]:
            errors.append("Unload existing models before smoke testing")
    except CHECK_ERRORS as error:
        errors.append(f"Cannot query lms: {error}")
        inventory = []

    missing = 0
    for model in models:
        row = {**asdict(model), "verified": False}
        report["models"][model.label] = row
        try:
            model.verify(root)
            row["verified"] = True
            row["model_key"] = model.key(inventory)
            row["status"] = "ready"
        except CHECK_ERRORS as error:
            row.update(status="blocked", error=str(error))
            if not row["verified"]:
                missing += model.bytes
    report["unverified_weight_bytes"] = missing
    report["disk_sufficient_for_full_replacements"] = free >= missing if free is not None else None
    return report


def worker_settings(worker):
    """Keep only explicit engine flags, never the full process command line."""
    flags = {
        "gpu_layers": ("--gpu-layers", "-ngl", "--n-gpu-layers"),
        "kv_precision_k": ("--cache-type-k", "-ctk"),
        "kv_precision_v": ("--cache-type-v", "-ctv"),
        "chat_template": ("--chat-template",),
        "stop_sequences": ("--reverse-prompt", "-r"),
        "prompt_cache": ("--cache-reuse",),
    }
    try:
        args = worker.cmdline()
    except psutil.Error:
        args = []
    return {field: next((args[i+1] for i, arg in enumerate(args[:-1]) if arg in options), None)
            for field, options in flags.items()}


def smoke_one(studio, model, root, row):
    row["status"] = "running"
    row["options"] = OPTIONS
    row["prompt"] = PROMPT
    with studio.loaded(model, row) as instance:
        worker = find_worker(root / model.relative_path)
        row["runtime_settings"] = worker_settings(worker)
        row["warmup"] = chat(studio.client, instance, WARMUP)
        with MemorySampler(worker) as sampler:
            row["measurement"] = chat(studio.client, instance, PROMPT)
        row["memory"] = sampler.summary()
        if row["measurement"]["text"].strip() != "OK":
            raise ValueError("Expected the single word OK")
    row["status"] = "passed"
