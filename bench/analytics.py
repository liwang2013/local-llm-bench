"""Summarize a frozen inference schedule and its append-only request history."""

from math import floor, isfinite
from statistics import mean, median

from .grading import agreement, response_key


def finite(value):
    return type(value) in (int, float) and isfinite(value)


def scaled(value, factor):
    return value * factor if finite(value) else None


def values(row):
    measurement = row.get("measurement", {})
    stats = measurement.get("stats", {})
    memory = row.get("memory", {})
    samples = [s["rss_bytes"] for s in memory.get("samples", []) if finite(s.get("rss_bytes"))]
    peak = max(samples, default=memory.get("peak_rss_bytes"))
    return {
        "first_text_ms": measurement.get("first_text_ms"),
        "elapsed_ms": measurement.get("elapsed_ms"),
        "server_ttft_ms": scaled(stats.get("time_to_first_token_seconds"), 1000),
        "tokens_per_second": stats.get("tokens_per_second"),
        "end_to_end_tokens_per_second": measurement.get("end_to_end_tokens_per_second"),
        "input_tokens": stats.get("input_tokens"),
        "output_tokens": stats.get("total_output_tokens"),
        "peak_rss_gib": scaled(peak, 1 / 2**30),
    }


def p95(valid):
    """Linear interpolation at the 95th percentile of the sorted observations."""
    if len(valid) < 2:
        return None
    ordered = sorted(valid)
    position = (len(valid) - 1) * 0.95
    low = floor(position)
    return ordered[low] + (position - low) * (ordered[low + 1] - ordered[low])


def text(row):
    return row["measurement"]["text"]


def answered(row):
    return row.get("status") == "answered"


def correctness(rows, planned):
    valid = [row for row in rows if answered(row)]
    correct = sum(row["correct"] for row in valid)
    return {
        "planned": planned, "answered": len(valid), "correct": correct,
        "accuracy": correct / planned if planned else None,
        "wrong": len(valid) - correct, "failed": len(rows) - len(valid),
        "unfinished": planned - len(rows),
    }


def consistency(rows):
    groups = {}
    for row in rows:
        if answered(row) and "case_id" in row:
            groups.setdefault(row["case_id"], []).append(text(row))
    comparable = [texts for texts in groups.values() if len(texts) > 1]
    return {
        "agreement": mean(map(agreement, comparable)) if comparable else None,
        "agreement_cases": len(comparable),
        "agreement_pairs": sum(len(texts) * (len(texts) - 1) // 2 for texts in comparable),
    }


def model_stats(plan, results, history, label):
    rows = [row for row in results if row["model"] == label]
    valid = [row for row in rows if answered(row)]
    attempts = [row for row in history if row["model"] == label]
    planned = len(plan["case_ids"]) * len(plan["rounds"])
    stops = [row["measurement"].get("stop_reason") for row in valid]
    capped = [row for row in valid if row["measurement"].get("stop_reason") is None
              and values(row)["output_tokens"] == plan.get("options", {}).get("max_output_tokens")
              and values(row)["output_tokens"] is not None]
    row = {
        "id": label, "filename": plan["weights"][label]["filename"],
        **correctness(rows, planned),
        "first_attempt_failures": sum(r["attempt"] == 1 and not answered(r) for r in attempts),
        "retries": sum(r["attempt"] > 1 for r in attempts),
        "retries_recovered": sum(r["attempt"] > 1 and answered(r) for r in attempts),
        "truncated": sum(s in ("length", "max_tokens", "max_output_tokens") for s in stops),
        "unknown_stop": stops.count(None),
        "at_token_cap_unknown_stop": len(capped),
        **consistency(valid),
    }
    observations = [values(r) for r in valid]
    for metric in values({}):
        series = [r[metric] for r in observations if finite(r[metric])]
        row[f"median_{metric}"] = median(series) if series else None
        row[f"p95_{metric}"] = p95(series) if plan["preset"] != "quick" else None
        row[f"n_{metric}"] = len(series)
        row[f"missing_{metric}"] = len(valid) - len(series)
    row["max_peak_rss_gib"] = max((r["peak_rss_gib"] for r in observations
                                   if finite(r["peak_rss_gib"])), default=None)
    return row


def categories(plan, results):
    case_categories = {case_id: row["category"] for case_id, row in plan.get("cases", {}).items()}
    case_categories.update({row["case_id"]: row["category"] for row in results if "category" in row})
    groups = {}
    for case_id in plan["case_ids"]:
        groups.setdefault(case_categories.get(case_id, "unknown"), set()).add(case_id)
    return [
        {"id": label, "category": category, "cases": len(ids),
         **correctness([r for r in results if r["model"] == label and r["case_id"] in ids],
                       len(ids) * len(plan["rounds"]))}
        for label in plan["weights"] for category, ids in sorted(groups.items())
    ]


def matched_requests(plan, results):
    index = {(r["model"], r["case_id"], r["round"]): r for r in results}
    for left, right in (("A", "C"), ("B", "C"), ("A", "D")):
        if not {left, right} <= plan["weights"].keys():
            continue
        for batch in plan["rounds"]:
            rnd = batch["round"]
            for case in plan["case_ids"]:
                yield (left, right, case, rnd, index.get((left, case, rnd)),
                       index.get((right, case, rnd)))


def paired_cases(plan, results):
    rows = []
    for left, right, case, rnd, a, b in matched_requests(plan, results):
        terminal = a is not None and b is not None
        complete = terminal and answered(a) and answered(b)
        row = {
            "left": left, "right": right, "case_id": case, "round": rnd,
            "left_status": a["status"] if a else "unfinished",
            "right_status": b["status"] if b else "unfinished",
            "left_correct": bool(a.get("correct")) if a else None,
            "right_correct": bool(b.get("correct")) if b else None,
            "answer_changed": response_key(text(a)) != response_key(text(b)) if complete else None,
        }
        for metric in ("first_text_ms", "elapsed_ms", "peak_rss_gib"):
            x, y = (values(a)[metric], values(b)[metric]) if complete else (None, None)
            row[f"delta_{metric}"] = x - y if finite(x) and finite(y) else None
        rows.append(row)
    return rows


def paired(plan, results, *, cases=None):
    cases = paired_cases(plan, results) if cases is None else cases
    summaries = []
    for left, right in dict.fromkeys((r["left"], r["right"]) for r in cases):
        group = [r for r in cases if (r["left"], r["right"]) == (left, right)]
        for rnd in ("all", *(r["round"] for r in plan["rounds"])):
            pairs = [r for r in group if rnd == "all" or r["round"] == rnd]
            terminal = [r for r in pairs if None not in (r["left_correct"], r["right_correct"])]
            complete = [r for r in terminal if r["answer_changed"] is not None]
            row = {
                "left": left, "right": right, "round": rnd, "planned_pairs": len(pairs),
                "terminal_pairs": len(terminal), "answer_pairs": len(complete),
                "changed_answers": sum(r["answer_changed"] for r in complete),
                "accuracy_delta_pp": 100 * mean(int(r["left_correct"]) - int(r["right_correct"])
                                                for r in terminal) if terminal else None,
            }
            for metric in ("first_text_ms", "elapsed_ms", "peak_rss_gib"):
                deltas = [r[f"delta_{metric}"] for r in complete if r[f"delta_{metric}"] is not None]
                row[f"median_delta_{metric}"] = median(deltas) if deltas else None
                row[f"n_{metric}"] = len(deltas)
            summaries.append(row)
    return summaries


def sampling_comparison(manifest, results, baseline, baseline_results):
    plan, full = manifest["plan"], baseline["plan"]
    if (plan.get("experiment") != "sampling" or not baseline["complete"]
            or full["preset"] != "full" or full.get("experiment", "benchmark") != "benchmark"
            or not full["dataset"]["builtin"]
            or not set(plan["case_ids"]) <= set(full["case_ids"])
            or len(plan["rounds"]) != len(full["rounds"])
            or any(plan[k] != full[k] for k in ("dataset", "weights", "system_prompt",
                                                "grader_version", "context"))
            or {k: v for k, v in plan["options"].items() if k != "temperature"} !=
               {k: v for k, v in full["options"].items() if k != "temperature"}
            or full["options"]["temperature"] != 0):
        raise ValueError("Sampling comparison requires the matching completed built-in Full baseline")
    return [
        {"id": label, "temperature": current["options"]["temperature"],
         **correctness(rows, len(plan["case_ids"]) * len(plan["rounds"])), **consistency(rows)}
        for label in plan["weights"]
        for current, source in ((full, baseline_results), (plan, results))
        for rows in [[r for r in source if r["model"] == label and r["case_id"] in plan["case_ids"]]]
    ]
