"""Strict JSONL loading shared by validation, previews and live runs."""

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path


def builtin_path() -> Path:
    path = Path(__file__).resolve().parents[1] / "datasets/builtin.jsonl"
    if path.is_file():
        return path
    return Path(sys.prefix) / "share/local-llm-bench/builtin.jsonl"


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite number")
    return number


def parse_json(text: str):
    return json.loads(text, object_pairs_hook=_unique_object,
                      parse_constant=_finite, parse_float=_finite)


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def check_shape(grader, value):
    if grader == "exact":
        if not isinstance(value, str):
            raise ValueError("exact requires a string")
    elif grader == "numeric":
        if type(value) not in (int, float):
            raise ValueError("numeric requires a finite JSON number")
    elif grader == "json":
        if not isinstance(value, (dict, list)):
            raise ValueError("json requires an object or array")
    elif grader == "tool_call":
        if not (isinstance(value, dict) and set(value) == {"tool", "arguments"}
                and nonempty(value["tool"]) and isinstance(value["arguments"], dict)):
            raise ValueError("tool_call requires only a tool name and an arguments object")
    else:
        raise ValueError(f"unknown grader {grader!r}")


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    prompt: str
    grader: str
    expected: object

    @classmethod
    def from_row(cls, row):
        if not isinstance(row, dict):
            raise ValueError("expected one JSON object")
        fields = ("id", "category", "prompt", "grader", "expected")
        for field in fields:
            if field not in row:
                raise ValueError(f"missing {field}")
            if field != "expected" and not nonempty(row[field]):
                raise ValueError(f"{field} must be a non-empty string")
        check_shape(row["grader"], row["expected"])
        return cls(**{key: row[key] for key in fields})


@dataclass(frozen=True)
class Dataset:
    name: str
    sha256: str
    cases: dict[str, Case]
    builtin: bool


def load_dataset(path: Path | None = None) -> Dataset:
    source = path.expanduser() if path is not None else builtin_path()
    cases = {}
    digest = hashlib.sha256()
    with source.open("rb") as file:
        for lineno, line in enumerate(file, 1):
            digest.update(line)
            try:
                case = Case.from_row(parse_json(line.decode("utf-8")))
                if case.id in cases:
                    raise ValueError(f"duplicate id {case.id!r}")
            except (ValueError, RecursionError) as error:
                raise ValueError(f"{source}: line {lineno}: {error}") from error
            cases[case.id] = case
    if not cases:
        raise ValueError(f"{source}: line 1: empty dataset")
    return Dataset(source.name, digest.hexdigest(), cases, path is None)
