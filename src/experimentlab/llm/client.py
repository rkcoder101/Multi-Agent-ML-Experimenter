"""Loopback-only HTTP client for a local Ollama server (native ``/api/chat``).

Network rules, enforced on every request (not only at config load):

* the host must be loopback, and *every* address it resolves to must be loopback; the
  connection goes to the resolved IP literal, so a later DNS change cannot redirect it;
* ``http.client`` is used directly: it never reads proxy environment variables and never
  follows redirects (a 3xx is an error);
* cloud model tags are refused, and ``check_model`` accepts only a model that is already
  present locally. Nothing here can pull or download a model (there is no ``/api/pull`` call);
* responses are size-capped and parsed as JSON. Model text is returned as data only.

Separate connect and read timeouts: with ``stream: false`` the server sends nothing until
generation ends, so the read timeout bounds the whole inference.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import socket
import time
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlsplit

from experimentlab.config import LOCAL_TAG, is_cloud_tag, is_loopback_host

MAX_BODY_BYTES = 2_000_000
MIN_LOCAL_MODEL_BYTES = 50_000_000  # a cloud stub in /api/tags is a few hundred bytes

# Failure categories (all are transport/model problems, never "invalid decision"):
#   refused            destination or model tag violates the local-only rules
#   unavailable        cannot connect (service not running, connection reset)
#   timeout            connect or inference exceeded its timeout
#   http_error         non-2xx status (including any redirect)
#   model_unavailable  the model is not installed locally (never auto-downloaded)
#   invalid_response   the server reply is not the expected JSON envelope


class OllamaError(Exception):
    def __init__(self, category: str, detail: str):
        super().__init__(f"{category}: {detail}")
        self.category = category
        self.detail = detail[:300]


@dataclass(frozen=True)
class ChatResult:
    content: str
    done_reason: str | None
    model: str
    wall_ms: float
    # As reported by Ollama; None when the server did not report them (never estimated).
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    load_ms: float | None = None
    prompt_eval_ms: float | None = None
    eval_ms: float | None = None
    total_ms: float | None = None

    def metadata(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("content")
        return d


def _ns_to_ms(value: Any) -> float | None:
    return round(value / 1e6, 1) if isinstance(value, int | float) else None


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def resolve_loopback(host: str, port: int) -> str:
    """Resolve ``host`` and return a loopback IP literal, or raise ``refused``."""
    if not is_loopback_host(host):
        raise OllamaError("refused", f"{host!r} is not a loopback host")
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise OllamaError("unavailable", f"cannot resolve {host!r}: {exc}") from None
    addrs = sorted({info[4][0] for info in infos})
    if not addrs:
        raise OllamaError("refused", f"{host!r} resolved to no address")
    for a in addrs:
        if not ipaddress.ip_address(a.split("%", 1)[0]).is_loopback:
            raise OllamaError("refused", f"{host!r} resolves to non-loopback address {a}")
    return next((a for a in addrs if a.startswith("127.")), addrs[0])


class OllamaClient:
    def __init__(
        self, base_url: str, *, connect_timeout: float = 5.0, read_timeout: float = 120.0
    ) -> None:
        parts = urlsplit(base_url)
        if parts.scheme != "http" or parts.username or parts.password:
            raise OllamaError("refused", "base_url must be plain http:// without credentials")
        if parts.path not in ("", "/") or parts.query or parts.fragment:
            raise OllamaError("refused", "base_url must not include a path, query or fragment")
        if not is_loopback_host(parts.hostname):
            raise OllamaError("refused", f"{parts.hostname!r} is not a loopback host")
        self.host = parts.hostname
        self.port = parts.port or 11434
        self.base_url = base_url.rstrip("/")
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout

    # ------------------------------------------------------------------ transport
    def _request(self, method: str, path: str, body: dict | None, read_timeout: float) -> dict:
        ip = resolve_loopback(self.host, self.port)
        conn = http.client.HTTPConnection(ip, self.port, timeout=self.connect_timeout)
        try:
            try:
                conn.connect()
            except TimeoutError:
                raise OllamaError(
                    "timeout", f"connect to {self.base_url} exceeded {self.connect_timeout}s"
                ) from None
            except OSError as exc:
                raise OllamaError(
                    "unavailable",
                    f"cannot connect to {self.base_url} ({exc.strerror or exc}); "
                    "is the Ollama service running?",
                ) from None
            conn.sock.settimeout(read_timeout)
            host = f"[{self.host}]" if ":" in self.host else self.host
            headers = {
                "Host": f"{host}:{self.port}",
                "Accept": "application/json",
                "Content-Type": "application/json",
            }
            data = json.dumps(body).encode("utf-8") if body is not None else None
            conn.request(method, path, body=data, headers=headers)
            resp = conn.getresponse()
            raw = resp.read(MAX_BODY_BYTES + 1)
            status = resp.status
        except OllamaError:
            raise
        except TimeoutError:
            raise OllamaError(
                "timeout", f"{method} {path} exceeded the {read_timeout:g}s read timeout"
            ) from None
        except (OSError, http.client.HTTPException) as exc:
            raise OllamaError("unavailable", f"{method} {path} failed: {exc}") from None
        finally:
            conn.close()
        if len(raw) > MAX_BODY_BYTES:
            raise OllamaError("invalid_response", f"response larger than {MAX_BODY_BYTES} bytes")
        if 300 <= status < 400:
            raise OllamaError("http_error", f"HTTP {status}: redirects are refused")
        if status >= 400:
            message = _error_message(raw)
            if status == 404 and "not found" in message.lower():
                raise OllamaError("model_unavailable", f"HTTP 404: {message}")
            raise OllamaError("http_error", f"HTTP {status}: {message}")
        try:
            out = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise OllamaError("invalid_response", "server reply is not JSON") from None
        if not isinstance(out, dict):
            raise OllamaError("invalid_response", "server reply is not a JSON object")
        return out

    # ------------------------------------------------------------------ endpoints
    def version(self) -> str:
        out = self._request("GET", "/api/version", None, self.connect_timeout)
        return str(out.get("version", "unknown"))

    def tags(self) -> list[dict]:
        out = self._request("GET", "/api/tags", None, max(self.connect_timeout, 10.0))
        models = out.get("models")
        if not isinstance(models, list):
            raise OllamaError("invalid_response", "/api/tags has no 'models' list")
        return [m for m in models if isinstance(m, dict)]

    def ps(self) -> list[dict]:
        """Models currently loaded (``ollama ps``): size and the part held in GPU memory."""
        out = self._request("GET", "/api/ps", None, max(self.connect_timeout, 10.0))
        models = out.get("models")
        return [m for m in models if isinstance(m, dict)] if isinstance(models, list) else []

    def check_model(self, model: str) -> dict:
        """Confirm ``model`` is a local, already-downloaded model. Never downloads anything."""
        if is_cloud_tag(model) or not LOCAL_TAG.fullmatch(model):
            raise OllamaError("refused", f"model {model!r} is not a plain local tag")
        wanted = {model, f"{model}:latest"} if ":" not in model else {model}
        entry = next((m for m in self.tags() if m.get("name") in wanted), None)
        if entry is None:
            raise OllamaError(
                "model_unavailable",
                f"model {model!r} is not installed locally (see `ollama list`); "
                "ExperimentLab never downloads models",
            )
        if entry.get("remote_host") or entry.get("remote_model"):
            raise OllamaError("refused", f"model {model!r} is a remote (cloud) model")
        size = entry.get("size")
        if not isinstance(size, int) or size < MIN_LOCAL_MODEL_BYTES:
            raise OllamaError("refused", f"model {model!r} has no local weights (size={size})")
        details = entry.get("details") if isinstance(entry.get("details"), dict) else {}
        return {
            "model": entry.get("name"),
            "digest": entry.get("digest"),
            "size_bytes": size,
            "parameter_size": details.get("parameter_size"),
            "quantization": details.get("quantization_level"),
            "family": details.get("family"),
        }

    def chat(
        self,
        model: str,
        messages: list[dict],
        schema: dict,
        *,
        options: dict,
        keep_alive: str,
    ) -> ChatResult:
        if is_cloud_tag(model):
            raise OllamaError("refused", f"cloud model tag {model!r} is not allowed")
        body = {
            "model": model,
            "messages": messages,
            "format": schema,
            "stream": False,
            "options": options,
            "keep_alive": keep_alive,
        }
        t0 = time.monotonic()
        out = self._request("POST", "/api/chat", body, self.read_timeout)
        wall_ms = round((time.monotonic() - t0) * 1000, 1)
        msg = out.get("message")
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
            raise OllamaError("invalid_response", "/api/chat reply has no message content")
        if out.get("done") is not True:
            raise OllamaError("invalid_response", "/api/chat reply is not marked done")
        return ChatResult(
            content=msg["content"],
            done_reason=out.get("done_reason") if isinstance(out.get("done_reason"), str) else None,
            model=str(out.get("model", model)),
            wall_ms=wall_ms,
            prompt_tokens=_int_or_none(out.get("prompt_eval_count")),
            output_tokens=_int_or_none(out.get("eval_count")),
            load_ms=_ns_to_ms(out.get("load_duration")),
            prompt_eval_ms=_ns_to_ms(out.get("prompt_eval_duration")),
            eval_ms=_ns_to_ms(out.get("eval_duration")),
            total_ms=_ns_to_ms(out.get("total_duration")),
        )


def _error_message(raw: bytes) -> str:
    try:
        body = json.loads(raw.decode("utf-8"))
        msg = body.get("error") if isinstance(body, dict) else None
    except (UnicodeDecodeError, json.JSONDecodeError):
        msg = None
    text = msg if isinstance(msg, str) else raw[:200].decode("utf-8", "replace")
    return " ".join(text.split())[:200]
