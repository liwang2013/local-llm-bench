"""Control local instances with lms, and verify them through the native API."""

import json
import re
import subprocess
import uuid
from contextlib import contextmanager

import httpx

from .catalog import Model

CONTEXT = 4096


def command(*args, timeout=20):
    result = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True,
                            text=True, timeout=timeout)
    # lms writes a successful --estimate-only result to stderr on macOS.
    output = re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", result.stdout.strip() or result.stderr).strip()
    if result.returncode:
        raise RuntimeError((result.stderr.strip() or output or "Command failed")[-500:])
    return output


class Studio:
    def __init__(self, client: httpx.Client, executable="lms"):
        self.client = client
        self.executable = executable

    def cli(self, *args, timeout=20):
        return command(self.executable, *args, timeout=timeout)

    def listing(self, action):
        return json.loads(self.cli(action, "--json"))

    def models(self):
        response = self.client.get("/api/v1/models", timeout=5)
        response.raise_for_status()
        return response.json()["models"]

    def inspect(self, model: Model, instance: str):
        rows = self.listing("ps")
        if len(rows) != 1 or rows[0].get("identifier") != instance:
            raise ValueError("Expected only the requested instance in lms ps")
        model.key(rows)
        configs = [item["config"] for row in self.models()
                   for item in row.get("loaded_instances", []) if item["id"] == instance]
        if len(configs) != 1:
            raise ValueError("Local CLI and HTTP server disagree about the instance")
        config = configs[0]
        if config.get("context_length") != CONTEXT or config.get("parallel") != 1:
            raise ValueError("Unexpected context or parallelism")
        if (config.get("speculative_draft_mtp") is not False
                or config.get("speculative_draft_simple") is not False
                or config.get("speculative_draft_model")):
            raise ValueError("Cannot verify disabled speculative decoding")
        return config

    @contextmanager
    def loaded(self, model: Model, record: dict):
        if self.listing("ps"):
            raise RuntimeError("Another instance is loaded. Unload it before smoke testing.")
        # LM Studio may change model keys when another quantization finishes downloading.
        key = model.key(self.listing("ls"))
        record["model_key"] = key
        flags = ("--context-length", str(CONTEXT), "--parallel", "1",
                 "--no-speculative-draft-mtp", "--yes")
        estimate = self.cli("load", key, *flags, "--estimate-only", timeout=60)
        record["estimate"] = estimate
        if "Estimated Total Memory" not in estimate or "cannot be loaded" in estimate.lower():
            raise ValueError("Memory estimate unavailable or load blocked")
        instance = f"bench-{model.label.lower()}-{uuid.uuid4().hex[:12]}"
        record["instance_id"] = instance
        try:
            self.cli("load", key, *flags, "--identifier", instance, "--ttl", "300", timeout=180)
            record["effective_config"] = self.inspect(model, instance)
            yield instance
        finally:
            # Never unload by family key or use --all, even if loading timed out.
            if any(m.get("identifier") == instance for m in self.listing("ps")):
                self.cli("unload", instance, timeout=60)
                if any(m.get("identifier") == instance for m in self.listing("ps")):
                    raise RuntimeError(f"Could not unload {instance}")
            record["released"] = True
