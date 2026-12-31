from __future__ import annotations

import itertools
import json
import threading
import time
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from echochain.settings import JUDGE_MODEL, ROTATING_MODELS

MODELS = (*ROTATING_MODELS, JUDGE_MODEL)
_TRANSFORM = "Redis uses a single-threaded event loop with epoll for I/O multiplexing."


class FakeOpenRouter:
    def __init__(self, directory: Path) -> None:
        self.control_path = directory / "fake_ctl.json"
        self.log_path = directory / "fake_log.jsonl"
        self._lock = threading.Lock()
        self._calls = itertools.count(1)
        self.write_control({})
        self.log_path.write_text("", encoding="utf-8")
        self._server = _Server(("127.0.0.1", 0), _handler(self))
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        address = self._server.server_address
        host = address[0]
        port = address[1]
        if not isinstance(host, str) or not isinstance(port, int):
            raise RuntimeError("fake server bound an unexpected address")
        return f"http://{host}:{port}/api/v1"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    def write_control(self, payload: Mapping[str, object]) -> None:
        self.control_path.write_text(json.dumps(dict(payload)), encoding="utf-8")

    def reset(self) -> None:
        with self._lock:
            self._calls = itertools.count(1)
        self.write_control({})
        self.log_path.write_text("", encoding="utf-8")

    def control(self) -> dict[str, object]:
        try:
            loaded: object = json.loads(self.control_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(loaded, dict):
            return {}
        parsed: dict[str, object] = {}
        for key, value in loaded.items():
            if isinstance(key, str):
                parsed[key] = value
        return parsed

    def next_call(self) -> int:
        with self._lock:
            return next(self._calls)

    def append_log(self, record: Mapping[str, object]) -> None:
        with self._lock, self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(record)) + "\n")

    def records(self) -> tuple[dict[str, object], ...]:
        if not self.log_path.is_file():
            return ()
        rows: list[dict[str, object]] = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            loaded: object = json.loads(line)
            if not isinstance(loaded, dict):
                continue
            row: dict[str, object] = {}
            for key, value in loaded.items():
                if isinstance(key, str):
                    row[key] = value
            rows.append(row)
        return tuple(rows)

    def post_count(self) -> int:
        return sum(1 for row in self.records() if row.get("method") == "POST")


class _Server(ThreadingHTTPServer):
    def handle_error(  # noqa: V105
        self, _request: object, _client_address: object
    ) -> None:
        return


def _handler(fake: FakeOpenRouter) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format: str, *args: object) -> None:  # noqa: V105
            return

        def do_GET(self) -> None:  # noqa: V105
            control = fake.control()
            fake.append_log(
                {
                    "method": "GET",
                    "path": self.path,
                    "auth": self.headers.get("Authorization", ""),
                }
            )
            data: list[dict[str, object]] = []
            for model in MODELS:
                pricing: dict[str, object] = {
                    "prompt": _text(control.get("prompt_price"), "0.000001"),
                    "completion": _text(control.get("completion_price"), "0.000002"),
                    "request": "0",
                }
                if control.get("drop_price_for") == model:
                    pricing = {}
                entry: dict[str, object] = {"id": model, "pricing": pricing}
                if control.get("drop_parameters_for") != model:
                    entry["supported_parameters"] = [
                        "response_format",
                        "seed",
                        "temperature",
                        "top_p",
                        "max_tokens",
                    ]
                data.append(entry)
            if control.get("bad_unrelated_entry"):
                data.append({"id": "some/other-model", "pricing": {}})
            _send(self, 200, {"data": data})

        def do_POST(self) -> None:  # noqa: V105
            number = fake.next_call()
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            loaded: object = json.loads(raw or b"{}")
            request = loaded if isinstance(loaded, dict) else {}
            control = fake.control()
            fake.append_log(
                {
                    "n": number,
                    "method": "POST",
                    "path": self.path,
                    "model": request.get("model"),
                }
            )
            delay = control.get("delay")
            if isinstance(delay, int | float) and not isinstance(delay, bool):
                time.sleep(float(delay))
            status = _forced_status(control, number)
            if status is not None:
                headers = control.get("headers")
                extra = headers if isinstance(headers, dict) else None
                sent: dict[str, str] = {}
                if extra is not None:
                    for key, value in extra.items():
                        if isinstance(key, str) and isinstance(value, str):
                            sent[key] = value
                _send(
                    self,
                    status,
                    {"error": {"message": f"forced {status}", "code": status}},
                    sent,
                )
                return
            if "response_format" in request:
                text = _judge_text(request, control)
            else:
                text = _text(control.get("transform_text"), _TRANSFORM)
            usage: dict[str, object] = {
                "prompt_tokens": 50,
                "completion_tokens": 20,
                "total_tokens": 70,
            }
            if not control.get("omit_cost"):
                usage["cost"] = _cost(control.get("cost"))
            body: dict[str, object] = {
                "id": f"gen-{number}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": request.get("model"),
                "provider": "Fake",
                "usage": usage,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": text},
                    }
                ],
            }
            seed = request.get("seed")
            if isinstance(seed, int) and not isinstance(seed, bool):
                body["seed"] = seed
            _send(self, 200, body)

    return Handler


def _claim_ids(user: str) -> list[str]:
    marker = "<claims>\n"
    closer = "\n</claims>"
    start = user.find(marker)
    if start < 0:
        return []
    rest = user[start + len(marker) :]
    end = rest.find(closer)
    if end < 0:
        return []
    return [line.split(":", 1)[0].strip() for line in rest[:end].splitlines()]


def _forced_status(control: Mapping[str, object], number: int) -> int | None:
    mapped = control.get("status_for_call")
    if isinstance(mapped, dict):
        raw = mapped.get(str(number))
        if isinstance(raw, int) and not isinstance(raw, bool):
            return raw
    always = control.get("always_status")
    if isinstance(always, int) and not isinstance(always, bool):
        return always
    return None


def _judge_text(request: Mapping[object, object], control: Mapping[str, object]) -> str:
    forced = control.get("judge_text")
    if isinstance(forced, str) and forced:
        return forced
    messages = request.get("messages")
    user = ""
    if isinstance(messages, list) and messages:
        last = messages[-1]
        if isinstance(last, dict):
            content = last.get("content")
            if isinstance(content, str):
                user = content
    ids = _claim_ids(user)
    payload: dict[str, object] = {
        "rationale": "fake",
        "score": _whole(control.get("judge_score"), 8),
        "anchored": _whole(control.get("judge_anchored"), 4),
    }
    if ids:
        payload["claims"] = [{"id": claim, "verdict": "supported"} for claim in ids]
    return json.dumps(payload)


def _send(
    handler: BaseHTTPRequestHandler,
    code: int,
    payload: Mapping[str, object],
    headers: Mapping[str, str] | None = None,
) -> None:
    body = json.dumps(payload).encode()
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    for key, value in (headers or {}).items():
        handler.send_header(key, value)
    try:
        handler.end_headers()
        handler.wfile.write(body)
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
        return


def _text(value: object, default: str) -> str:
    return value if isinstance(value, str) else default


def _whole(value: object, default: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return value


def _cost(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0001
    return float(value)
