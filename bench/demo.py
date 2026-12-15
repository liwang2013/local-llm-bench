"""Run one validated tool action outside all benchmark schedules."""

import json
from time import perf_counter

from .checks import CHECK_ERRORS, preflight, worker_settings
from .dataset import load_dataset, parse_json
from .grading import grade
from .jobs import compare_jobs
from .journal import save
from .memory import MemorySampler, find_worker
from .plan import SYSTEM_PROMPT
from .report import read_run
from .stream import WARMUP, chat


def demo(studio, args, path, models):
    dataset = load_dataset()
    case = dataset.cases["T2"]
    if args.compare_run:
        manifest, journal = read_run(args.compare_run)
        if manifest["plan"]["dataset"]["sha256"] != dataset.sha256 or "T2" not in manifest["plan"]["case_ids"]:
            raise ValueError("Expected a saved run containing built-in T2")
        print(f"Saved T2 results from {manifest['run_id']}")
        for row in journal.results.values():
            if row["case_id"] == "T2" and row["status"] == "answered":
                print(f"{row['model']} round {row['round']} | {row['reason']} | {row['measurement']['text']}")
    root = args.models_dir.expanduser()
    model = models[args.model]
    start = perf_counter()
    session = preflight(studio, [model], root)
    record = session["models"][model.label]
    artifact = {"command": "demo", "case_id": case.id, "dataset_sha256": dataset.sha256,
                "environment": session["environment"], "model": record}
    path.parent.mkdir(parents=True)
    try:
        if session["errors"] or record["status"] != "ready":
            raise ValueError(" | ".join([*session["errors"], record.get("error", "")]).strip(" |"))
        with studio.loaded(model, record) as instance:
            worker = find_worker(root / model.relative_path)
            record["runtime_settings"] = worker_settings(worker)
            artifact["warmup"] = chat(studio.client, instance, WARMUP)
            with MemorySampler(worker) as sampler:
                artifact["measurement"] = chat(studio.client, instance, case.prompt,
                                               system_prompt=SYSTEM_PROMPT)
            artifact["memory"] = sampler.summary()
            text = artifact["measurement"]["text"]
            print(f"Model proposal: {text}")
            correct, reason = grade(case, text)
            if not correct:
                raise ValueError(f"{reason}. Expected compare_jobs with only job_ids [J101, J205].")
            action = parse_json(text)
            artifact["result"] = compare_jobs(action["arguments"]["job_ids"])
            print(json.dumps(artifact["result"], indent=2))
    except CHECK_ERRORS as error:
        artifact.update(status="failed", error=str(error))
        print(f"Demo failed: {error}")
        return 1
    else:
        artifact["status"] = "passed"
        return 0
    finally:
        artifact["wall_seconds"] = perf_counter() - start
        save(artifact, path)
        print(f"Demo record: {path}")
