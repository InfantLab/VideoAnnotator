"""A fake Ollama over HTTP on 127.0.0.1, for the journeys (spec 032 R1).

The journeys' server points `OLLAMA_BASE_URL` here, so every part of it that
talks to Ollama (Ask AI's tries and runs, the pipeline's readiness, model
servers) meets the same fake. It answers `/api/tags` and `/api/chat`, and can be
told to answer slowly, in turn from a list, or to hold one run call until
released, so "answers as they come" can be seen rather than assumed.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MODEL = "qwen3.5:9b"


@dataclass
class State:
    delay_s: float = 0.0
    answers: list[str] = field(default_factory=list)
    hold_call: int | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)
    release: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def configure(
        self,
        delay_s: float = 0.0,
        answers: list[str] | None = None,
        hold_call: int | None = None,
    ) -> None:
        with self.lock:
            self.delay_s = delay_s
            self.answers = list(answers or [])
            self.hold_call = hold_call
            self.calls = []
            self.release = threading.Event()

    def answer(self, prompt: str) -> str:
        with self.lock:
            self.calls.append({"prompt": prompt, "t": time.time()})
            n = len(self.calls)
            delay, hold, release = self.delay_s, self.hold_call, self.release
            text = (
                self.answers[(n - 1) % len(self.answers)]
                if self.answers
                else ("A room with two people: an adult and an infant.")
            )
        if hold == n:
            release.wait(30)
        if delay:
            time.sleep(delay)
        return text


STATE = State()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args: Any) -> None:
        pass

    def _send(self, status: int, body: dict[str, Any]) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path.startswith("/api/tags"):
            self._send(
                200,
                {
                    "models": [
                        {
                            "name": MODEL,
                            "model": MODEL,
                            "digest": "d" * 64,
                            "size": 6_000_000_000,
                            "details": {
                                "family": "qwen3",
                                "quantization_level": "Q4_K_M",
                            },
                        }
                    ]
                },
            )
        elif self.path.startswith("/api/version"):
            self._send(200, {"version": "0.0.0-fake"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path.startswith("/api/chat"):
            messages = body.get("messages") or [{}]
            text = STATE.answer(str(messages[-1].get("content", "")))
            self._send(
                200,
                {
                    "model": body.get("model", MODEL),
                    "created_at": "2026-12-10T00:00:00Z",
                    "message": {"role": "assistant", "content": text},
                    "done": True,
                    "total_duration": 100_000_000,
                    "load_duration": 0,
                    "prompt_eval_count": 10,
                    "eval_count": 10,
                    "eval_duration": 100_000_000,
                },
            )
        elif self.path.startswith("/api/show"):
            self._send(
                200,
                {
                    "details": {"family": "qwen3"},
                    "capabilities": ["completion", "vision"],
                },
            )
        else:
            self._send(404, {"error": "not found"})


def start(port: int = 0) -> ThreadingHTTPServer:
    """Serve in a daemon thread; the server's address says the port."""
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    threading.Thread(
        target=server.serve_forever, name="fake-ollama", daemon=True
    ).start()
    return server
