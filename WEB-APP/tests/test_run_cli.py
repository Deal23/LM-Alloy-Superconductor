"""Launcher checks: ephemeral loopback ports, fake browser and no production models."""

from contextlib import contextmanager
import errno
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import webbrowser

import pytest

import run


@contextmanager
def local_server(reply):
    paths = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            reply(self)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer((run.LOOPBACK, 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield server.server_port, paths
        finally:
            server.shutdown()
            thread.join()


def health(**updates):
    return {"app_id": run.APP_ID, "checkout_id": run.checkout_id(), "status": "healthy",
            "model_loaded": True, **updates}


def reply(body, status=200, mime="application/json", **headers):
    body = body if isinstance(body, bytes) else json.dumps(body).encode()

    def send(handler):
        handler.send_response(status)
        for name, value in {"Content-Type": mime, "Content-Length": str(len(body)), **headers}.items():
            handler.send_header(name, value)
        handler.end_headers()
        handler.wfile.write(body)

    return send


@pytest.fixture(autouse=True)
def browser(monkeypatch):
    urls = []
    monkeypatch.setattr(webbrowser, "open", urls.append)
    monkeypatch.delenv("LMSC_SUPERVISED", raising=False)
    return urls


def no_deps_cli(tmp_path, *args, **env):
    # -I -S excludes installed dependencies and the user's Python configuration.
    return subprocess.run([sys.executable, "-I", "-S", "-B", "-X", "utf8", run.__file__, *args],
                          env={**os.environ, **env}, cwd=tmp_path, timeout=5,
                          capture_output=True, encoding="utf-8")


def test_help_without_dependencies_or_valid_environment_port(tmp_path):
    result = no_deps_cli(tmp_path, "--help", PORT="invalid")
    assert result.returncode == 0, result.stderr
    for flag in ("--host", "--port", "--debug", "--no-browser", "lmsc --port 8080"):
        assert flag in result.stdout


@pytest.mark.parametrize("value", ["0", "-1", "65536", "abc", ""])
@pytest.mark.parametrize("source", ["flag", "env"])
def test_bad_ports_fail_cleanly(monkeypatch, capsys, browser, value, source):
    monkeypatch.setenv("PORT", value if source == "env" else "invalid")
    with pytest.raises(SystemExit) as error:
        run.main(["--port", value] if source == "flag" else [])
    assert error.value.code == 2
    assert "65535" in capsys.readouterr().err
    assert not browser


def test_default_and_port_limits_without_binding(monkeypatch):
    monkeypatch.delenv("PORT", raising=False)
    assert run._parse_args([]).port == 5050  # parse only; never probe the user's port
    monkeypatch.setenv("PORT", "65535")
    assert run._parse_args([]).port == 65535
    assert run._parse_args(["--port", "1"]).port == 1


@pytest.mark.parametrize("state, by_port, no_browser", [
    ("healthy", False, False), ("degraded", True, False), ("degraded", False, True),
])
def test_reuses_local_instance(monkeypatch, capsys, browser, state, by_port, no_browser):
    payload = health(status=state, model_loaded=state == "healthy", url="https://do-not-open.invalid")
    with local_server(reply(payload)) as (port, paths):
        monkeypatch.setenv("PORT", "invalid" if by_port else str(port))
        monkeypatch.setattr(run, "_supervise", lambda *_: pytest.fail("reuse must not spawn a worker"))
        flags = ["--port", str(port)] if by_port else []
        assert run.main(flags + (["--no-browser"] if no_browser else [])) == 0
        assert paths == ["/api/health"]
    url = f"http://127.0.0.1:{port}"
    assert url in capsys.readouterr().out
    assert browser == ([] if no_browser else [url])


def test_reuse_without_dependencies_bypasses_proxy(tmp_path):
    with local_server(reply({})) as (proxy, proxy_hits), local_server(reply(health())) as (port, hits):
        proxy_url = f"http://127.0.0.1:{proxy}"
        result = no_deps_cli(tmp_path, "--no-browser", PORT=str(port), http_proxy=proxy_url,
                             HTTP_PROXY=proxy_url, ALL_PROXY=proxy_url, NO_PROXY="", no_proxy="")
        assert result.returncode == 0, result.stderr
        assert f"http://127.0.0.1:{port}" in result.stdout
        assert hits == ["/api/health"] and not proxy_hits


@pytest.mark.parametrize("response", [
    reply({"status": "healthy"}), reply(health(app_id="other")), reply(health(checkout_id="another-checkout")),
    reply(health(status="error")), reply(health(model_loaded="unknown")),
    reply(b"not JSON"), reply([]), reply(health(), status=503), reply(health(), mime="text/html"),
    reply(health(), **{"Content-Length": "3000"}),  # valid-looking but truncated message
    reply(json.dumps(health()).encode() + b" " * run.MAX_HEALTH_BYTES),
])
def test_occupied_port_requires_positive_identity(capsys, browser, response):
    with local_server(response) as (port, paths):
        assert run.main(["--port", str(port)]) == 1
        assert paths == ["/api/health"]
    assert "lmsc --port 8080" in capsys.readouterr().err
    assert not browser


def test_redirect_is_a_dependency_free_conflict(tmp_path):
    with local_server(reply(health())) as (target, target_hits):
        redirect = reply(health(), status=302, Location=f"http://127.0.0.1:{target}/api/health")
        with local_server(redirect) as (port, hits):
            result = no_deps_cli(tmp_path, "--no-browser", PORT=str(port))
            assert result.returncode == 1
            assert "lmsc --port 8080" in result.stderr
            assert hits == ["/api/health"] and not target_hits


def test_probe_has_a_deadline_even_if_bytes_keep_arriving(monkeypatch):
    monkeypatch.setattr(run, "PROBE_TIMEOUT", 0.15)

    def slow(handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.end_headers()
        try:
            for byte in json.dumps(health()).encode():
                handler.wfile.write(bytes([byte]))
                time.sleep(0.025)
        except OSError:
            pass  # Client closed the probe.

    with local_server(slow) as (port, _):
        start = time.monotonic()
        assert not run._same_local_instance(port)
        assert time.monotonic() - start < 1.5


def test_existing_checkout_can_open_to_fix_missing_data(browser):
    with local_server(reply(health(status="degraded", data_files=False))) as (port, _):
        assert run.main(["--port", str(port), "--no-browser"]) == 0
    assert not browser


@pytest.mark.parametrize("flags", [["--host", "0.0.0.0"], ["--host", run.LOOPBACK], ["--debug"]])
def test_explicit_bind_or_debug_never_reuses(flags, browser):
    with local_server(reply(health())) as (port, paths):
        assert run.main(["--port", str(port), *flags]) == 1
        assert not paths and not browser


def test_arbitrary_host_is_only_a_bind_target(monkeypatch, browser):
    def bind(sock, address):
        assert address == ("192.0.2.123", 8088)
        raise OSError(errno.EADDRINUSE, "occupied")

    monkeypatch.setattr(socket.socket, "bind", bind)
    monkeypatch.setattr(socket.socket, "connect_ex", lambda *_: pytest.fail("outbound connection"))
    monkeypatch.setattr(run, "_same_local_instance", lambda *_: pytest.fail("unexpected health probe"))
    assert run.main(["--host", "192.0.2.123", "--port", "8088"]) == 1
    assert not browser


def test_supervisor_relaunches_only_on_update_exit(monkeypatch, browser):
    results = iter([75, 23])
    commands = []
    monkeypatch.setattr(run, "_port_in_use", lambda *_: False)

    def child(command, env):
        assert env["LMSC_SUPERVISED"] == "1"
        commands.append(command)
        return next(results)

    monkeypatch.setattr(subprocess, "call", child)
    argv = ["--host", "localhost", "--port", "8088", "--debug", "--no-browser"]
    assert run.main(argv) == 23
    assert commands == [[sys.executable, "-B", run.__file__, *argv]] * 2
    assert not browser


@pytest.mark.parametrize("no_browser", [False, True])
def test_fresh_worker_serves_its_actual_listener(monkeypatch, browser, no_browser):
    from flask import Flask

    app = Flask("cli-fixture")
    app.add_url_rule("/", view_func=lambda: "ready")
    events = []
    make_server = run._make_server

    def one_request(*args, **kwargs):
        server = make_server(*args, **kwargs)
        events.append("bound")
        server.timeout = 3

        def serve():
            if no_browser:  # Manually visit the URL, just as a headless caller would.
                threading.Thread(target=visit, args=(f"http://127.0.0.1:{port}",), daemon=True).start()
            server.handle_request()

        server.serve_forever = serve
        return server

    def create_app():
        events.append("created")
        return app

    monkeypatch.setitem(sys.modules, "app", SimpleNamespace(create_app=create_app))
    monkeypatch.setattr(run, "_make_server", one_request)
    monkeypatch.setenv("LMSC_SUPERVISED", "1")
    with socket.socket() as reserve:
        reserve.bind((run.LOOPBACK, 0))
        port = reserve.getsockname()[1]
    opened = threading.Event()

    def visit(url):
        conn = http.client.HTTPConnection(run.LOOPBACK, port, timeout=3)
        try:
            conn.request("GET", "/")
            with conn.getresponse() as response:
                events.append((url, response.status, response.read()))
        finally:
            conn.close()
            opened.set()

    flags = ["--host", run.LOOPBACK, "--port", str(port), "--debug"]
    if no_browser:
        flags.append("--no-browser")
    else:
        monkeypatch.setattr(webbrowser, "open", visit)
    assert run.main(flags) == 0
    assert opened.wait(3)
    assert app.debug and not browser
    assert events == ["bound", "created", (f"http://127.0.0.1:{port}", 200, b"ready")]


def test_worker_bind_race_does_not_create_app_or_open_browser(monkeypatch, browser, capsys):
    def bind_failure(*args, **kwargs):
        raise SystemExit(1)

    monkeypatch.setattr(run, "_port_in_use", lambda *_: False)
    monkeypatch.setattr(run, "_make_server", bind_failure)
    monkeypatch.setitem(sys.modules, "app", SimpleNamespace(create_app=lambda: pytest.fail("unexpected app")))
    monkeypatch.setenv("LMSC_SUPERVISED", "1")
    assert run.main(["--port", "8088"]) == 1
    assert "lmsc --port 8080" in capsys.readouterr().err
    assert not browser


def test_checkout_fingerprint_changes_for_another_copy(monkeypatch, tmp_path):
    from scripts import venv_path

    monkeypatch.delenv("LMSC_VENV_DIR", raising=False)
    here = run.checkout_id()
    assert here == venv_path.venv_path().name
    monkeypatch.setattr(venv_path, "__file__", str(tmp_path / "copy" / "scripts" / "venv_path.py"))
    assert run.checkout_id() != here


def test_health_identity_uses_code_location_not_data_root(monkeypatch, tmp_path):
    from flask import Flask
    from app.api import core

    monkeypatch.setattr(core.config, "PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("LMSC_VENV_DIR", str(tmp_path))
    monkeypatch.setattr(core.ModelService, "active", lambda: None)
    app = Flask("health-fixture")
    app.register_blueprint(core.core_bp)
    response = app.test_client().get("/api/health")
    assert response.status_code == 200
    assert response.json == {"app_id": run.APP_ID, "checkout_id": run.checkout_id(), "status": "degraded",
                             "model_loaded": False, "model_files": False, "data_files": False}
    assert str(Path(run.__file__).parent) not in response.get_data(as_text=True)
    assert str(tmp_path) not in response.get_data(as_text=True)
