"""OllamaClient against a throwaway HTTP server on 127.0.0.1 (no outside network)."""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from experimentlab.config import ConfigError, validate_config
from experimentlab.llm.client import OllamaClient, OllamaError, resolve_loopback

LOCAL_MODEL = {
    "name": "qwen2.5:7b",
    "size": 4_683_087_332,
    "digest": "845dbda0ea48" + "0" * 52,
    "details": {"parameter_size": "7.6B", "quantization_level": "Q4_K_M", "family": "qwen2"},
}


class FakeOllama:
    """Routes: path -> (status, body dict | bytes, delay seconds). Records every request."""

    def __init__(self):
        self.routes: dict[str, tuple[int, object, float]] = {}
        self.requests: list[tuple[str, str, dict | None]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _serve(self, method):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n)) if n else None
                outer.requests.append((method, self.path, body))
                status, payload, delay = outer.routes.get(self.path, (404, {"error": "nope"}, 0))
                time.sleep(delay)
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(status)
                if 300 <= status < 400:
                    self.send_header("Location", "http://example.com/api/chat")
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._serve("GET")

            def do_POST(self):
                self._serve("POST")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def ollama():
    srv = FakeOllama()
    yield srv
    srv.close()


def chat_reply(content: str, **kw) -> dict:
    return {
        "model": "qwen2.5:7b",
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": kw.get("done_reason", "stop"),
        "prompt_eval_count": 120,
        "eval_count": 30,
        "load_duration": 5_000_000,
        "prompt_eval_duration": 100_000_000,
        "eval_duration": 2_000_000_000,
        "total_duration": 2_200_000_000,
    }


def client(srv, read_timeout=5.0) -> OllamaClient:
    return OllamaClient(srv.url, connect_timeout=1.0, read_timeout=read_timeout)


def test_chat_sends_native_request_and_reports_metadata(ollama):
    ollama.routes["/api/chat"] = (200, chat_reply('{"a": 1}'), 0)
    res = client(ollama).chat(
        "qwen2.5:7b",
        [{"role": "user", "content": "hi"}],
        {"type": "object"},
        options={"temperature": 0.0, "seed": 42, "num_ctx": 4096, "num_predict": 64},
        keep_alive="10m",
    )
    method, path, body = ollama.requests[-1]
    assert (method, path) == ("POST", "/api/chat")
    assert body["stream"] is False and body["format"] == {"type": "object"}
    assert body["options"]["num_ctx"] == 4096 and body["keep_alive"] == "10m"
    assert res.content == '{"a": 1}' and res.done_reason == "stop"
    assert (res.prompt_tokens, res.output_tokens) == (120, 30)
    assert res.eval_ms == 2000.0 and res.load_ms == 5.0


def test_missing_counts_stay_none_never_estimated(ollama):
    reply = chat_reply("{}")
    for k in ("prompt_eval_count", "eval_count", "eval_duration"):
        reply.pop(k)
    ollama.routes["/api/chat"] = (200, reply, 0)
    res = client(ollama).chat("m:1", [], {}, options={}, keep_alive="1m")
    assert res.prompt_tokens is None and res.output_tokens is None and res.eval_ms is None


def test_redirects_are_refused_not_followed(ollama):
    ollama.routes["/api/chat"] = (307, {}, 0)
    with pytest.raises(OllamaError) as exc:
        client(ollama).chat("m:1", [], {}, options={}, keep_alive="1m")
    assert exc.value.category == "http_error" and "redirect" in exc.value.detail
    assert len(ollama.requests) == 1  # nothing was fetched from the Location header


def test_http_error_and_missing_model(ollama):
    ollama.routes["/api/chat"] = (500, {"error": "model runner has unexpectedly stopped"}, 0)
    with pytest.raises(OllamaError) as exc:
        client(ollama).chat("m:1", [], {}, options={}, keep_alive="1m")
    assert exc.value.category == "http_error" and "unexpectedly" in exc.value.detail
    ollama.routes["/api/chat"] = (404, {"error": "model 'm:1' not found"}, 0)
    with pytest.raises(OllamaError) as exc:
        client(ollama).chat("m:1", [], {}, options={}, keep_alive="1m")
    assert exc.value.category == "model_unavailable"


def test_read_timeout_is_explicit(ollama):
    ollama.routes["/api/chat"] = (200, chat_reply("{}"), 1.0)
    with pytest.raises(OllamaError) as exc:
        client(ollama, read_timeout=0.2).chat("m:1", [], {}, options={}, keep_alive="1m")
    assert exc.value.category == "timeout"


def test_service_down_is_unavailable():
    with socket.socket() as s:  # a port with nothing listening
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with pytest.raises(OllamaError) as exc:
        OllamaClient(f"http://127.0.0.1:{port}", connect_timeout=0.5).version()
    assert exc.value.category == "unavailable"


def test_non_json_reply_is_invalid_response(ollama):
    ollama.routes["/api/version"] = (200, b"<html>proxy login</html>", 0)
    with pytest.raises(OllamaError) as exc:
        client(ollama).version()
    assert exc.value.category == "invalid_response"


def test_proxy_environment_is_ignored(ollama, monkeypatch):
    ollama.routes["/api/version"] = (200, {"version": "0.13.5"}, 0)
    for var in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(var, "http://10.255.255.1:3128")
    assert client(ollama).version() == "0.13.5"  # direct to loopback, never via the proxy


@pytest.mark.parametrize(
    "url",
    [
        "http://10.0.0.5:11434",
        "http://example.com:11434",
        "https://127.0.0.1:11434",
        "http://user:pw@127.0.0.1:11434",
        "http://127.0.0.1:11434/v1",
    ],
)
def test_non_loopback_or_odd_urls_refused(url):
    with pytest.raises(OllamaError) as exc:
        OllamaClient(url)
    assert exc.value.category == "refused"


def test_localhost_resolving_elsewhere_is_refused(monkeypatch):
    def fake_getaddrinfo(host, port, *a, **k):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.20", port))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    with pytest.raises(OllamaError) as exc:
        resolve_loopback("localhost", 11434)
    assert exc.value.category == "refused" and "192.168.1.20" in exc.value.detail


def test_check_model_accepts_only_installed_local_weights(ollama):
    cloud = {"name": "gpt-oss:20b-cloud", "size": 384, "remote_host": "https://ollama.com:443"}
    stub = {"name": "tiny:1b", "size": 512}
    # plain-looking tag and a realistic size, but served remotely: only remote_host tells
    remote = {
        "name": "big:70b",
        "size": 40_000_000_000,
        "remote_model": "big:70b",
        "remote_host": "https://ollama.com:443",
    }
    ollama.routes["/api/tags"] = (200, {"models": [LOCAL_MODEL, cloud, stub, remote]}, 0)
    c = client(ollama)
    info = c.check_model("qwen2.5:7b")
    assert info["digest"].startswith("845dbda0ea48") and info["quantization"] == "Q4_K_M"
    for model, category in (
        ("gpt-oss:20b-cloud", "refused"),
        ("tiny:1b", "refused"),
        ("big:70b", "refused"),
        ("llama3:8b", "model_unavailable"),
        ("registry.example.com/x:1", "refused"),
    ):
        with pytest.raises(OllamaError) as exc:
            c.check_model(model)
        assert exc.value.category == category, model
    assert not any(path == "/api/pull" for _, path, _ in ollama.requests)  # never downloads


def test_config_rejects_cloud_and_namespaced_tags():
    for model in ("gpt-oss:120b-cloud", "library/qwen2.5:7b", "ollama.com/x:1"):
        with pytest.raises(ConfigError):
            validate_config({"mode": "local", "ollama": {"model": model}})
    cfg = validate_config({"mode": "local", "ollama": {"model": "qwen2.5:7b"}})
    assert cfg.ollama.temperature == 0.0 and cfg.ollama.num_ctx == 4096
