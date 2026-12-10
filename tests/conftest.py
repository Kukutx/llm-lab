from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from llmlab.config import load_settings


class FakeServer:
    """Minimal LM Studio stand-in: /api/v1/models, /api/v0/chat/completions, /v1/embeddings.

    `answer(model, messages) -> str | dict` decides each reply; a dict may set content/finish_reason/tool_calls.
    """

    def __init__(self, answer):
        self.answer = answer
        self.requests: list[dict] = []
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj, code=200):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                if self.path in ("/api/v1/models", "/v1/models"):
                    self._send({"models": [{"key": "m", "type": "llm", "loaded_instances": [{"id": "m"}]}], "data": [{"id": "m"}]})
                else:
                    self._send({"error": "nope"}, 404)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append({"path": self.path, "body": body})
                if self.path.endswith("/embeddings"):
                    vecs = [[float(len(t)), float(sum(map(ord, t)) % 97), 1.0] for t in body["input"]]
                    self._send({"data": [{"index": i, "embedding": v} for i, v in enumerate(vecs)]})
                    return
                r = fake.answer(body["model"], body["messages"])
                r = r if isinstance(r, dict) else {"content": r}
                self._send({
                    "choices": [{"message": {"role": "assistant", "content": r.get("content", ""), "tool_calls": r.get("tool_calls", [])},
                                 "finish_reason": r.get("finish_reason", "stop")}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3},
                    "stats": {"tokens_per_second": 50.0, "time_to_first_token": 0.1},
                })

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


@pytest.fixture
def lab(tmp_path: Path, monkeypatch):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "lab.toml").write_text('[paths]\nworkspace = "ws"\n', encoding="utf-8")
    monkeypatch.delenv("LLMLAB_BASE_URL", raising=False)
    return tmp_path


@pytest.fixture
def fake_server(lab, monkeypatch):
    servers = []

    def make(answer):
        srv = FakeServer(answer)
        servers.append(srv)
        monkeypatch.setenv("LLMLAB_BASE_URL", srv.url)
        return srv, load_settings(lab)

    yield make
    for s in servers:
        s.close()
