"""Command-line interface for local preflight and smoke tests."""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

from .catalog import catalog
from .checks import CHECK_ERRORS, preflight, smoke_one
from .studio import Studio


def save(report, path):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def execute(studio, args, path):
    models = catalog()
    selected = [models[args.model]] if args.model else list(models.values())
    root = args.models_dir.expanduser()
    print("Checking LM Studio and hashing selected GGUF files...", flush=True)
    report = preflight(studio, selected, root)
    report["command"] = args.command
    save(report, path)
    env = report["environment"]
    print(f"{env['chip']} | LM Studio {env['lm_studio']} | {env['gguf_engine']}")
    print(f"Server: {report['server']} | Unverified weights: "
          f"{report['unverified_weight_bytes']/1e9:.2f} GB")
    if report["disk_free_bytes"] is not None:
        print(f"Free disk: {report['disk_free_bytes']/1e9:.2f} GB")
    for error in report["errors"]:
        print(f"Blocked: {error}", file=sys.stderr)

    ok = not report["errors"]
    for model in selected:
        row = report["models"][model.label]
        print(f"{model.label} {model.filename}: {row.get('error', row['status'])}", flush=True)
        if row["status"] != "ready":
            ok = False
            continue
        if args.command == "smoke" and not report["errors"]:
            try:
                smoke_one(studio, model, root, row)
                result = row["measurement"]
                print(f"  {result['text'].strip()} | first text {result['first_text_ms']:.1f} ms"
                      f" | total {result['elapsed_ms']:.1f} ms"
                      f" | peak RSS {row['memory']['peak_rss_bytes'] / 2**30:.2f} GiB")
            except CHECK_ERRORS as error:
                row.update(status="failed", error=str(error))
                print(f"  Failed: {error}", file=sys.stderr)
                ok = False
            finally:
                save(report, path)
    report["success"] = ok
    save(report, path)
    print(f"Record: {path}")
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(prog="python -m bench", description=__doc__)
    parser.add_argument("command", choices=["doctor", "smoke"])
    parser.add_argument("--model", choices=list("ABCD"), help="Check one configuration only")
    parser.add_argument("--models-dir", type=Path, default=Path.home()/".lmstudio/models")
    parser.add_argument("--port", type=int, default=1234)
    parser.add_argument("--lms", default="lms", help="Local lms executable")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Invalid port")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = args.out / f"{args.command}-{stamp}" / "manifest.json"
    headers = {}
    if token := os.getenv("LM_API_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    path.parent.mkdir(parents=True)
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=90,
                      trust_env=False, headers=headers) as client:
        return execute(Studio(client, args.lms), args, path)


if __name__ == "__main__":
    raise SystemExit(main())
