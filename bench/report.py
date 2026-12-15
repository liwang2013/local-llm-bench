"""Rebuild inference reports from saved files without a model server."""

import json
from pathlib import Path

from .analytics import categories, paired, paired_cases, sampling_comparison
from .journal import Journal, verify_schedule
from .summary import benchmark_summary, number, write_rows


def manifest_at(path):
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))


def latest_run(root):
    for path in sorted(root.glob("run-*/manifest.json"), reverse=True):
        manifest = manifest_at(path.parent)
        if manifest.get("complete") and manifest["plan"].get("experiment", "benchmark") == "benchmark":
            return path.parent
    raise ValueError(f"No completed regular benchmark under {root}")


def read_run(path):
    manifest = manifest_at(path)
    plan = manifest["plan"]
    journal_path = path / "requests.jsonl"
    if manifest.get("complete") and not journal_path.is_file():
        raise ValueError("Completed run is missing requests.jsonl")
    journal = Journal(journal_path, manifest["run_id"], repair=False)
    verify_schedule(plan, journal, manifest.get("complete", False))
    return manifest, journal


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        fields = [str(item).replace("|", "&#124;").replace("\n", " ") for item in row]
        lines.append("| " + " | ".join(fields) + " |")
    return lines


def reconstruct(run_dir, root=Path("runs"), out=None, compare_full=None):
    run_dir = run_dir or latest_run(root)
    manifest, journal = read_run(run_dir)
    plan = manifest["plan"]
    out = out or run_dir / "report"
    results = list(journal.results.values())
    category_rows = categories(plan, results)
    details = paired_cases(plan, results)
    pairs = paired(plan, results, cases=details)
    sampling = None
    if compare_full:
        baseline, baseline_journal = read_run(compare_full)
        sampling = sampling_comparison(manifest, results, baseline,
                                       list(baseline_journal.results.values()))

    out.mkdir(parents=True, exist_ok=True)
    overview = benchmark_summary(plan, results, out / "summary.csv", journal.history)
    write_rows(out / "categories.csv", category_rows)
    write_rows(out / "paired.csv", pairs)
    write_rows(out / "paired-cases.csv", details)
    if sampling:
        write_rows(out / "sampling-comparison.csv", sampling)

    lines = [
        "# Local inference report", "",
        f"Run `{manifest['run_id']}`. Dataset `{plan['dataset']['name']}`, "
        f"SHA-256 `{plan['dataset']['sha256']}`.",
        f"Experiment **{plan.get('experiment', 'benchmark')}**, preset **{plan['preset']}**, "
        f"temperature **{plan['options']['temperature']}**.",
        f"Data source **{manifest.get('source', 'local run')}**. "
        f"{len(plan['case_ids'])} distinct questions, {len(plan['rounds'])} measurements per "
        f"question and configuration, {len(results)}/{plan['planned']} terminal requests, "
        f"{journal.attempts} recorded attempts.",
        f"Active session wall time {number(manifest.get('wall_seconds'))} s.",
        "",
        *table(["ID", "Correct / planned", "Wrong", "Failed", "Retries", "Truncated",
                "Unknown stop", "TTFT med / P95 (ms)", "TPS", "E2E TPS", "Peak RSS med / max (GiB)",
                "Agreement", "Questions / pairs"],
               [(r["id"], f"{r['correct']}/{r['planned']}", r["wrong"], r["failed"], r["retries"],
                 r["truncated"], r["unknown_stop"],
                 f"{number(r['median_first_text_ms'])} / {number(r['p95_first_text_ms'])}",
                 number(r["median_tokens_per_second"]), number(r["median_end_to_end_tokens_per_second"]),
                 f"{number(r['median_peak_rss_gib'])} / {number(r['max_peak_rss_gib'])}",
                 number(r["agreement"]), f"{r['agreement_cases']} / {r['agreement_pairs']}")
                for r in overview]),
        "", "## Accuracy by category", "",
        *table(["ID", "Category", "Correct", "Planned", "Answered", "Transport failures"],
               [(r["id"], r["category"], r["correct"], r["planned"], r["answered"], r["failed"])
                for r in category_rows]),
        "", "## Paired differences", "",
        "Each pair uses the same question and round from this run. A−C and B−C compare 12B "
        "quantizations. A−D changes both model and quantization. Timing and RSS differences "
        "are medians of paired differences. Accuracy includes matched terminal failures. "
        "See [paired.csv](paired.csv) for per-round results and [paired-cases.csv](paired-cases.csv) "
        "for case IDs, changes and timing differences.", "",
        *table(["Pair", "Terminal", "Answers", "Changed", "TTFT Δ ms (n)", "RSS Δ GiB (n)",
                "Accuracy Δ pp"],
               [(f"{r['left']}−{r['right']}", r["terminal_pairs"], r["answer_pairs"], r["changed_answers"],
                 f"{number(r['median_delta_first_text_ms'])} ({r['n_first_text_ms']})",
                 f"{number(r['median_delta_peak_rss_gib'])} ({r['n_peak_rss_gib']})",
                 number(r["accuracy_delta_pp"])) for r in pairs if r["round"] == "all"]),
        "", "## Measurement limits", "",
        "Timing covers complete streamed requests after warm-up. TTFT starts at request dispatch "
        "and ends at the first visible text. Generation TPS comes from the server. End-to-end TPS "
        "uses output tokens and total client time. P95 uses linear interpolation between sorted "
        "observations and is unavailable for Quick. [summary.csv](summary.csv) includes valid and "
        "missing counts, server TTFT, token counts and other percentiles.", "",
        "RSS is sampled from the inference worker. Sampling may miss transient peaks and some "
        "Metal allocations. A token count at the cap with an unknown stop reason is tracked "
        "separately from confirmed truncation. Agreement averages comparable questions equally "
        "and can be high even when answers are wrong. Repeats on this small question set are "
        "correlated. Differences are descriptive for this workload and machine.",
    ]
    environments = [s["environment"] for s in manifest.get("sessions", []) if "environment" in s]
    if environments:
        lines += ["", "## Recorded environment", "",
                  *table(["Chip", "Unified memory (GiB)", "macOS", "LM Studio", "GGUF engine"],
                         [(e.get("chip"), number((e.get("ram_bytes") or 0) / 2**30)
                           if e.get("ram_bytes") else "N/A", e.get("macos"), e.get("lm_studio"),
                           e.get("gguf_engine")) for e in environments])]
    if sampling:
        lines += ["", "## Matched sampling subset", "",
                  f"Full baseline `{baseline['run_id']}` restricted to "
                  f"{', '.join(plan['case_ids'])}.", "",
                  *table(["ID", "Temperature", "Correct / planned", "Agreement", "Comparable pairs"],
                         [(r["id"], r["temperature"], f"{r['correct']}/{r['planned']}",
                           number(r["agreement"]), r["agreement_pairs"]) for r in sampling])]
    from .charts import draw_report

    charts = draw_report(out, overview, category_rows)
    if charts:
        lines += ["", "## Performance charts", "",
                  *[f"![Performance comparison]({chart})" for chart in charts]]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Run {manifest['run_id']} ({plan['dataset']['name']}, {plan['preset']}) | Report: {out}")
    return out
