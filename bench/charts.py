"""Render offline inference comparisons as portable SVG figures."""

from matplotlib import rc_context
from matplotlib.figure import Figure

COLORS = {"A": "#236887", "B": "#39888b", "C": "#314c70", "D": "#aa5d32"}


def draw_report(out, overview, categories):
    summaries = {row["id"]: row for row in overview}
    tool_calls = {r["id"]: r for r in categories if r["category"] == "tool_calling"}
    charts = []
    for ids, title, name in [
        ("ABC", "Gemma 4 12B IT quantization comparison", "quantization.svg"),
        ("AD", "Similar weight size: 12B Q4 versus E4B Q6", "similar-size.svg"),
    ]:
        if all(label in summaries for label in ids):
            draw(out / name, [summaries[label] for label in ids], tool_calls, title)
            charts.append(name)
    return charts


def draw(path, rows, tool_calls, title):
    with rc_context({"svg.hashsalt": "local-llm-bench", "svg.fonttype": "none"}):
        fig = Figure(figsize=(10, 2.9), layout="constrained", facecolor="white")
        rss, ttft, scores = fig.subplots(ncols=3, gridspec_kw={"width_ratios": [1, 1, 0.73]})
        labels = [r["filename"].removeprefix("gemma-4-").removesuffix(".gguf")
                  .replace("-it-", " ").upper() for r in rows]
        positions = range(len(rows))
        for axis, field, label, digits in [
            (rss, "median_peak_rss_gib", "Median peak RSS (GiB)", 2),
            (ttft, "median_first_text_ms", "Median TTFT (ms)", 0),
        ]:
            maximum = max((r[field] for r in rows if r[field] is not None), default=1)
            axis.set_xlim(0, max(maximum, 1)*1.28)
            axis.set_title(label, loc="left", fontsize=10, weight="bold")
            axis.set_yticks(list(positions), labels if axis is rss else [""] * len(rows))
            for index, row in enumerate(rows):
                value = row[field]
                if value is not None:
                    axis.barh(index, value, height=0.48, color=COLORS[row["id"]])
                annotation = "N/A" if value is None else f"{value:.{digits}f}"
                axis.annotate(annotation, (value or 0, index), xytext=(5, 0),
                              textcoords="offset points", va="center", fontsize=9)
            axis.set_ylim(len(rows)-0.5, -0.5)
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.tick_params(axis="y", length=0)
            axis.grid(axis="x", alpha=0.2)
            axis.set_axisbelow(True)
        scores.axis("off")
        scores.set_ylim(len(rows)-0.5, -0.5)
        scores.set_title("Tool answers correct", loc="left", fontsize=10, weight="bold")
        for index, row in enumerate(rows):
            score = tool_calls.get(row["id"])
            caption = f"{score['correct']} / {score['planned']}" if score else "N/A"
            scores.text(0.04, index, caption, color=COLORS[row["id"]], weight="bold", va="center")
        fig.suptitle(title, x=0.06, ha="left", fontsize=13, weight="bold")
        fig.savefig(path, format="svg", metadata={"Date": None, "Title": title})
    svg = path.read_text(encoding="utf-8")
    path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n",
                    encoding="utf-8")
