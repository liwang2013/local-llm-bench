"""Display smoke and benchmark results and save the same metrics to CSV."""

import csv
from math import isfinite
from statistics import median


def number(value, digits=2):
    if type(value) not in (int, float) or not isfinite(value):
        return "N/A"
    return f"{value:.{digits}f}"


def metrics(row):
    """Exclude warm-ups and incomplete measurements, even after a late failure."""
    if row["status"] != "passed":
        return ("N/A",) * 5
    result = row["measurement"]
    return (
        number(result["first_text_ms"], 1),
        number(result["elapsed_ms"], 1),
        number(result["stats"].get("tokens_per_second")),
        number(result.get("end_to_end_tokens_per_second")),
        number(row["memory"]["peak_rss_bytes"] / 2**30),
    )


def print_result(row):
    first, total, tps, e2e, peak = metrics(row)
    print(f"  {row['measurement']['text'].strip()} | first text {first} ms"
          f" | total {total} ms | TPS {tps} | E2E TPS {e2e} | peak RSS {peak} GiB",
          flush=True)


def smoke_summary(models, report, path):
    print("\nSmoke summary")
    layout = "{:<2} {:<12} {:<7} {:>9} {:>9} {:>8} {:>8} {:>8}"
    print(layout.format("ID", "Model", "Status", "First ms", "Total ms", "TPS", "E2E TPS", "RSS GiB"))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "filename", "status", "first_text_ms", "elapsed_ms",
                         "tokens_per_second", "end_to_end_tokens_per_second", "peak_rss_gib"])
        for model in models:
            row = report["models"][model.label]
            status = "blocked" if row["status"] == "ready" else row["status"]
            values = metrics(row)
            name = model.filename.removeprefix("gemma-4-").removesuffix(".gguf")
            name = name.replace("-it-", " ").upper()
            print(layout.format(model.label, name, status, *values))
            writer.writerow([model.label, model.filename, status, *values])
    print(f"Summary: {path}")


def benchmark_summary(plan, results, path):
    """Summarize terminal attempts only, keeping incorrect answers in latency samples."""

    def middle(values, digits=2):
        valid = [v for v in values if v is not None]
        return number(median(valid), digits) if valid else "N/A"

    planned = len(plan["case_ids"]) * len(plan["rounds"])
    print(f"\n{plan['preset'].title()} summary (median timings and rates)")
    layout = "{:<3} {:>8} {:>6} {:>9} {:>9} {:>8} {:>8} {:>8}"
    print(layout.format("ID", "Correct", "Failed", "First ms", "Total ms", "TPS", "E2E TPS", "RSS GiB"))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "filename", "planned", "answered", "correct", "accuracy",
                         "failed", "retries", "median_first_text_ms", "median_elapsed_ms",
                         "median_tokens_per_second", "median_end_to_end_tokens_per_second",
                         "median_peak_rss_gib"])
        for label, model in plan["weights"].items():
            rows = [r for r in results if r["model"] == label]
            answered = [r for r in rows if r["status"] == "answered"]
            correct = sum(r["correct"] for r in answered)
            failed = len(rows) - len(answered)
            retries = sum(r["attempt"] - 1 for r in rows)
            measurements = [r["measurement"] for r in answered]
            values = (
                middle([m["first_text_ms"] for m in measurements], 1),
                middle([m["elapsed_ms"] for m in measurements], 1),
                middle([m["stats"].get("tokens_per_second") for m in measurements]),
                middle([m["end_to_end_tokens_per_second"] for m in measurements]),
                middle([r["memory"]["peak_rss_bytes"] / 2**30 for r in answered]),
            )
            writer.writerow([label, model["filename"], planned, len(answered), correct,
                             correct/planned, failed, retries, *values])
            print(layout.format(label, f"{correct}/{planned}", failed, *values))
    print(f"Summary: {path}")
