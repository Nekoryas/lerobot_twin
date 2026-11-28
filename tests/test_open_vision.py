"""The double-click guard (``open-vision.py``, run by ``start-vision-gpu.bat``): started again while a station
runs, it must not make a second station (several stations share the same ports on Windows), only open the one that
runs. Without a station on record it starts one on the GPU, passing extra arguments on."""

import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def guard():
    spec = importlib.util.spec_from_file_location("open_vision", ROOT / "open-vision.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def record(tmp_path, monkeypatch):
    """A station on record in a private endpoint file, a list of the stations the guard tries to start, no browser."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - BaseHTTPRequestHandler entry point
            accepted = self.path == "/state" and self.headers.get("X-Pair") == "desk-token"
            self.send_response(200 if accepted else 403)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    endpoint = tmp_path / "endpoint.json"
    endpoint.write_text(json.dumps([server.server_port, "desk-token"]), encoding="utf-8")
    module = guard()
    monkeypatch.setattr(module.workcell_link, "ENDPOINT", endpoint)
    monkeypatch.setenv("TWIN_NO_BROWSER", "1")
    started = []
    monkeypatch.setattr(module.subprocess, "call", lambda command: started.append(command) or 0)
    yield module, started, server
    server.shutdown()
    server.server_close()


def test_started_again_it_opens_the_station_that_runs_and_starts_nothing(record, monkeypatch, capsys):
    module, started, _ = record
    monkeypatch.setattr(sys, "argv", ["open-vision.py"])
    assert module.main() == 0
    assert started == []
    assert "已经在运行" in capsys.readouterr().out


def test_without_a_station_on_record_it_starts_one_on_the_gpu(record, monkeypatch, capsys):
    module, started, server = record
    endpoint = module.workcell_link.ENDPOINT
    endpoint.write_text(json.dumps([server.server_port, "another-desk-token"]), encoding="utf-8")  # stale record
    monkeypatch.setattr(sys, "argv", ["open-vision.py"])
    assert module.main() == 0
    assert started == [["cmd", "/c", str(ROOT / "twin.bat"), "workcell", "--device", "cuda"]]
    assert "不要重复双击" in capsys.readouterr().out


def test_extra_arguments_are_passed_on(record, monkeypatch):
    module, started, server = record
    module.workcell_link.ENDPOINT.unlink()
    monkeypatch.setattr(sys, "argv", ["open-vision.py", "--local-camera", "--ip", "10.0.0.5"])
    assert module.main() == 0
    assert started[0][3:] == ["workcell", "--device", "cuda", "--local-camera", "--ip", "10.0.0.5"]
