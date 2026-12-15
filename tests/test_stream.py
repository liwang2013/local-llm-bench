import json
import unittest

import httpx

from bench.stream import PROMPT, chat, read_stream

START = {"type": "chat.start", "model_instance_id": "demo"}
DELTA = {"type": "message.delta", "content": "OK"}
END = {"type": "chat.end", "result": {
    "model_instance_id": "demo", "output": [{"type": "message", "content": "OK"}],
    "stats": {"total_output_tokens": 2, "reasoning_output_tokens": 0},
}}


def wire(*events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


class StreamTests(unittest.TestCase):
    def test_first_visible_and_final(self):
        data = ": ping\n\n" + wire(
            START, {"type": "prompt_processing.start"},
            {**DELTA, "content": ""}, {**DELTA, "content": "O"},
            {**DELTA, "content": "K"}, END,
        )
        ticks = iter(n * 1_000_000 for n in (1, 2, 4, 9, 16, 20))
        row = read_stream(data.splitlines(), "demo", 0, lambda: next(ticks))
        self.assertEqual(row["first_text_ms"], 9)
        self.assertEqual(row["elapsed_ms"], 20)
        self.assertEqual(row["end_to_end_tokens_per_second"], 100)
        self.assertEqual(row["text"], "OK")
        self.assertIsNone(row["stop_reason"])

    def test_fragmented_http(self):
        def respond(req):
            self.assertEqual(req.url.path, "/api/v1/chat")
            payload = json.loads(req.content)
            self.assertFalse(payload["store"])
            self.assertEqual(payload["reasoning"], "off")
            self.assertNotIn("previous_response_id", payload)
            body = wire(START, DELTA, END).encode()
            return httpx.Response(200, content=iter(bytes([b]) for b in body))
        with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(respond)) as client:
            self.assertEqual(chat(client, "demo", PROMPT)["text"], "OK")

    def test_invalid_streams(self):
        for data in [
            wire(START, DELTA), wire(START, DELTA, END, END),
            wire(START, DELTA, END).rstrip(), wire(START, END),
            wire({**START, "model_instance_id": "other"}, DELTA, END),
            wire(START, {"type": "error"}), wire(START, {**DELTA, "content": "wrong"}, END),
            wire(START, {"type": "reasoning.delta", "content": "unexpected"}, DELTA, END),
            wire(START) + "data: {broken}\n\n",
        ]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                read_stream(data.splitlines(), "demo", 0)
