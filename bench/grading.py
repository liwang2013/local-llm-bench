"""Deterministic scoring. A tool selection is data and is never executed."""

import json
from collections import Counter

from .dataset import Case, check_shape, parse_json

GRADER_VERSION = 1


def canonical(value) -> str:
    # Python considers True == 1. JSON serialization keeps those types distinct.
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def grade(case: Case, text: str) -> tuple[bool, str]:
    if case.grader == "exact":
        correct = text.strip() == case.expected.strip()
    else:
        try:
            answer = parse_json(text)
            check_shape(case.grader, answer)
            if case.grader == "numeric":
                correct = answer == case.expected
            else:
                correct = canonical(answer) == canonical(case.expected)
        except (ValueError, RecursionError) as error:
            return False, f"Invalid answer: {error}"
    return (True, "Correct") if correct else (False, "Answer mismatch")


def agreement(texts: list[str]) -> float | None:
    """Return the fraction of equal unordered pairs, independent of correctness."""
    if len(texts) < 2:
        return None
    counts = Counter()
    for text in texts:
        try:
            key = ("json", canonical(parse_json(text)))
        except (ValueError, RecursionError):
            key = ("raw", text)
        counts[key] += 1
    return sum(n * (n - 1) for n in counts.values()) / (len(texts) * (len(texts) - 1))
