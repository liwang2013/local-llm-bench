"""LM Studio native SSE transport and client-side timing."""

import hashlib
import json
from collections.abc import Iterable
from time import perf_counter_ns

import httpx

WARMUP = "Reply with just the number two."
PROMPT = "Reply with exactly the word OK, without punctuation."
OPTIONS = {
    "stream": True,
    "store": False,
    "temperature": 0,
    "repeat_penalty": 1.0,
    "max_output_tokens": 128,
    "reasoning": "off",
}


class IncompleteStream(ValueError):
    """The connection ended before a complete SSE result arrived."""


def events(lines: Iterable[str]):
    """HTTPX joins byte chunks into lines. Blank lines delimit SSE events."""
    data = []
    for line in lines:
        if line == "":
            if data:
                item = json.loads("\n".join(data))
                if not isinstance(item, dict) or not isinstance(item.get("type"), str):
                    raise ValueError("Invalid SSE payload")
                yield item
                data.clear()
        elif line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
    if data:
        raise IncompleteStream("Unterminated SSE frame")


def read_stream(lines, instance, started_ns, clock=perf_counter_ns):
    pieces = []
    trace = []
    first_ns = end_ns = result = None
    started = False
    try:
        for event in events(lines):
            now = clock()
            kind = event["type"]
            if end_ns is not None:
                raise ValueError("Unexpected event after chat.end")
            if kind == "error":
                raise ValueError(f"Server stream error: {event.get('error')}")
            if kind == "chat.start":
                if started or event.get("model_instance_id") != instance:
                    raise ValueError("Duplicate chat.start or wrong instance")
                started = True
            elif not started:
                raise ValueError("Missing chat.start")
            if kind == "reasoning.delta" and event.get("content", "").strip():
                raise ValueError("Unexpected reasoning with thinking disabled")
            if kind == "message.delta":
                content = event.get("content")
                if not isinstance(content, str):
                    raise ValueError("Invalid message delta")
                if first_ns is None and content.strip():
                    first_ns = now
                pieces.append(content)
            elif kind == "chat.end":
                end_ns = now
                result = event.get("result")
            trace.append({"event": kind, "offset_ms": (now - started_ns) / 1e6})
        if end_ns is None:
            raise IncompleteStream("Stream closed before chat.end")
    except (ValueError, httpx.TransportError) as error:
        error.partial = {"text": "".join(pieces), "started_ns": started_ns,
                         "first_text_ns": first_ns, "ended_ns": end_ns, "events": trace}
        raise
    if not isinstance(result, dict) or result.get("model_instance_id") != instance:
        raise ValueError("Incomplete stream or wrong final instance")
    if first_ns is None:
        raise ValueError("No visible message")
    text = "".join(pieces)
    final = "".join(x["content"] for x in result["output"] if x["type"] == "message")
    if text != final:
        raise ValueError("Streamed message differs from chat.end")
    stats = result["stats"]
    if stats.get("reasoning_output_tokens") != 0:
        raise ValueError("Cannot confirm zero reasoning tokens")
    duration = (end_ns - started_ns) / 1e9
    tokens = stats.get("total_output_tokens")
    return {
        "instance": instance,
        "started_ns": started_ns,
        "first_text_ns": first_ns,
        "ended_ns": end_ns,
        "text": text,
        "first_text_ms": (first_ns - started_ns) / 1e6,
        "elapsed_ms": duration * 1000,
        "end_to_end_tokens_per_second": tokens / duration if tokens is not None and duration else None,
        "stop_reason": result.get("stop_reason") or result.get("finish_reason"),
        "stats": stats,
        "events": trace,
    }


def chat(client: httpx.Client, instance: str, prompt: str, *, system_prompt=None, options=None) -> dict:
    payload = {"model": instance, "input": prompt, **(OPTIONS if options is None else options)}
    if system_prompt is not None:
        payload["system_prompt"] = system_prompt
    start = perf_counter_ns()
    with client.stream("POST", "/api/v1/chat", json=payload) as response:
        if response.is_error:
            response.read()
            raise ValueError(f"Chat HTTP {response.status_code}: {response.text[:350]}")
        response.raise_for_status()
        measurement = read_stream(response.iter_lines(), instance, start)
    measurement["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
    return measurement
