"""Display smoke and benchmark results and save the same metrics to CSV."""

import csv
from math import isfinite
from .analytics import model_stats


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


def write_rows(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: "N/A" if value is None else value for key, value in row.items()}
                         for row in rows)


def benchmark_summary(plan, results, path, history=None):
    """Write terminal scores and performance, including complete incorrect answers."""
    if history is None:
        # Older callers passed terminal rows alone. Reconstruct consumed retries.
        history = results + [{**r, "attempt": 1, "status": "retry"}
                             for r in results if r["attempt"] == 2]
    rows = [model_stats(plan, results, history, label) for label in plan["weights"]]
    formatted = []
    for row in rows:
        formatted.append({
            k: (number(v, 1 if k.endswith("_ms") else 2)
                if k.startswith(("median_", "p95_", "max_")) else v)
            for k, v in row.items()
        })
    write_rows(path, formatted)
    print(f"\n{plan['preset'].title()} summary: {path}")
    for row in formatted:
        print(f"{row['id']} | {row['correct']}/{row['planned']} correct | {row['failed']} failed"
              f" | TTFT {row['median_first_text_ms']} ms | TPS {row['median_tokens_per_second']}"
              f" | RSS {row['median_peak_rss_gib']} GiB")
    return rows
