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


def response_key(text: str) -> tuple[str, str]:
    try:
        return "json", canonical(parse_json(text))
    except (ValueError, RecursionError):
        return "raw", text


def agreement(texts: list[str]) -> float | None:
    """Return the fraction of equal unordered pairs, independent of correctness."""
    if len(texts) < 2:
        return None
    counts = Counter(map(response_key, texts))
    return sum(n * (n - 1) for n in counts.values()) / (len(texts) * (len(texts) - 1))
