import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from experimentlab.cli import main
from experimentlab.config import validate_config
from experimentlab.doctor import check_ollama, probe_ollama

# Port 9 (discard) on loopback is closed on normal machines: a stand-in for "no Ollama".
CLOSED_URL = "http://127.0.0.1:9"


def test_help_lists_phase1_commands(capsys):
    with pytest.raises(SystemExit) as info:
        main(["--help"])
    assert info.value.code == 0
    out = capsys.readouterr().out
    for cmd in ("doctor", "config", "fixture"):
        assert cmd in out


def test_doctor_without_ollama_passes_in_scripted_mode(capsys):
    assert main(["doctor", "--no-ollama", "--json"]) == 0
    results = {r["name"]: r for r in json.loads(capsys.readouterr().out)}
    assert results["ollama"]["status"] == "SKIP"
    assert not any(r["status"] == "FAIL" for r in results.values())


def test_unreachable_ollama_is_info_in_scripted_but_fail_in_local():
    scripted = validate_config({"ollama": {"base_url": CLOSED_URL}})
    assert check_ollama(scripted).status == "INFO"
    local = validate_config(
        {"mode": "local", "ollama": {"base_url": CLOSED_URL, "model": "qwen3:4b"}}
    )
    assert check_ollama(local).status == "FAIL"


def test_doctor_local_mode_unreachable_exits_1(tmp_path, capsys):
    cfg = tmp_path / "local.toml"
    cfg.write_text(f'mode = "local"\n[ollama]\nbase_url = "{CLOSED_URL}"\nmodel = "qwen3:4b"\n')
    assert main(["doctor", "--config", str(cfg)]) == 1
    assert "doctor: FAILED" in capsys.readouterr().out


def test_config_validate_rejects_invalid_file(tmp_path, capsys):
    cfg = tmp_path / "bad.toml"
    cfg.write_text('[ollama]\nbase_url = "http://example.com:11434"\n')
    assert main(["config", "validate", str(cfg)]) == 2
    err = capsys.readouterr().err
    assert "ollama.base_url" in err and "not loopback" in err


def test_fixture_command_is_reproducible(tmp_path, capsys):
    assert main(["fixture", "--out", str(tmp_path / "a")]) == 0
    first = capsys.readouterr().out
    assert main(["fixture", "--out", str(tmp_path / "b")]) == 0
    second = capsys.readouterr().out
    sha = [line for line in first.splitlines() if line.startswith("sha256")]
    assert sha and sha == [line for line in second.splitlines() if line.startswith("sha256")]


def test_probe_refuses_to_follow_redirects():
    """A loopback server that redirects elsewhere must not be followed."""
    hits = []

    class Redirector(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            self.send_response(302)
            self.send_header("Location", f"{CLOSED_URL}/api/version")  # loopback, closed
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Redirector)
    thread = threading.Thread(target=server.handle_request, daemon=True)
    thread.start()
    try:
        ok, detail = probe_ollama(f"http://127.0.0.1:{server.server_port}")
    finally:
        thread.join(timeout=5)
        server.server_close()
    assert ok is False
    assert "HTTP 302" in detail
    assert hits == ["/api/version"]


def test_probe_refuses_non_loopback_without_network():
    ok, detail = probe_ollama("http://203.0.113.1:11434")
    assert ok is False and "not a loopback host" in detail
