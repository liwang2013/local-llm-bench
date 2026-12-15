"""Build an offline, reproducible schedule before contacting LM Studio."""

import random
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import yaml

from .dataset import Dataset
from .grading import GRADER_VERSION
from .stream import OPTIONS
from .studio import CONTEXT

SYSTEM_PROMPT = (
    "Answer the user request exactly in the requested format. "
    "Do not add explanations or Markdown fences. Never execute a tool."
)
PRESETS = {
    "quick": (1, ["E1", "R1", "T2"]),
    "standard": (3, ["E1", "E2", "R1", "R2", "T1", "T2", "H1", "H2"]),
    "full": (5, None),
}


SAMPLING = {
    "experiment": "sampling",
    "preset": "full",
    "case_ids": ["T1", "T2", "H1", "H2"],
    "temperature": 0.7,
}


def sampling_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if config != SAMPLING:
        raise ValueError("Expected the documented sampling experiment configuration")
    return config


def build_plan(dataset: Dataset, preset: str, models: dict, config=None) -> dict:
    repeats, subset = PRESETS[preset]
    ids = list(dataset.cases) if not dataset.builtin or subset is None else list(subset)
    if config:
        ids = config["case_ids"]
    if missing := set(ids) - dataset.cases.keys():
        raise ValueError(f"Missing built-in cases: {sorted(missing)}")
    labels = list(models)
    rng = random.Random(42)
    rounds = []
    for index in range(repeats):
        order = ids.copy()
        rng.shuffle(order)
        offset = index % len(labels)
        rounds.append({"round": index + 1, "cases": order,
                       "models": labels[offset:] + labels[:offset]})
    return {
        "preset": preset,
        "dataset": {"name": dataset.name, "sha256": dataset.sha256, "builtin": dataset.builtin},
        "grader_version": GRADER_VERSION,
        "system_prompt": SYSTEM_PROMPT,
        "options": {**OPTIONS, "temperature": config["temperature"]} if config else OPTIONS,
        "experiment": config["experiment"] if config else "benchmark",
        "schedule_seed": 42,
        "inference_seed": None,
        "prompt_version": 1,
        "cases": {case_id: {
            "category": dataset.cases[case_id].category,
            "prompt_sha256": sha256(dataset.cases[case_id].prompt.encode()).hexdigest(),
        } for case_id in ids},
        "context": CONTEXT,
        "weights": {k: asdict(m) for k, m in models.items()},
        "case_ids": ids,
        "rounds": rounds,
        "planned": len(labels) * len(ids) * repeats,
    }


def preview(plan):
    print(f"Dataset: {plan['dataset']['name']} | SHA-256: {plan['dataset']['sha256']}")
    print(f"Experiment: {plan['experiment']}")
    print(f"Preset: {plan['preset']} | Cases: {', '.join(plan['case_ids'])}")
    for label, model in plan["weights"].items():
        print(f"  {label}  {model['filename']}")
    print(f"Repeats: {len(plan['rounds'])} | Planned requests: {plan['planned']}", flush=True)
