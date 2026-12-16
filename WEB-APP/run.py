#!/usr/bin/env python3
"""Start the LMSC web app or open the one already running from this checkout."""

import argparse
import errno
import os
import socket
import subprocess
import sys
import threading

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

from scripts.venv_path import APP_ID, checkout_id

LOOPBACK = "127.0.0.1"
PROBE_TIMEOUT = 1.0
MAX_HEALTH_BYTES = 4096
RESTART = 75


def _port_number(value):
    try:
        port = int(value)
        if 1 <= port <= 65535:
            return port
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("--port 或 PORT 必须是 1–65535 之间的整数")


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="lmsc", description="启动 LMSC；同一项目副本已在本机该端口运行时，直接打开页面。",
        epilog="示例：lmsc --port 8080",
    )
    parser.add_argument("--host", help="绑定地址（默认 127.0.0.1）；显式指定时不复用实例")
    # argparse converts string defaults after parsing: help and an explicit override
    # work even when the environment contains an invalid PORT.
    parser.add_argument("--port", type=_port_number, default=os.environ.get("PORT", "5050"),
                        help="绑定端口（默认 5050，可设置环境变量 PORT）")
    parser.add_argument("--debug", action="store_true", help="启用 Flask 调试模式，不复用实例")
    parser.add_argument("--no-browser", action="store_true", help="仅显示地址，不打开浏览器")
    return parser.parse_args(argv)


def _can_bind(family, host, port, reuse=False):
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        if reuse:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE:
                return False
            raise
    return True


def _port_in_use(host, port):
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    if _can_bind(family, host, port):
        return False  # No TCP handshake or HTTP request on a fresh start.
    if os.name == "nt" or not _can_bind(family, host, port, reuse=True):
        return True
    # Allow immediate POSIX restarts after TIME_WAIT. On BSD, SO_REUSEADDR
    # can also overlap a live wildcard listener. Never probe a non-local host.
    local = "::1" if family == socket.AF_INET6 else LOOPBACK
    with socket.socket(family, socket.SOCK_STREAM) as probe:
        probe.settimeout(PROBE_TIMEOUT)
        return probe.connect_ex((local, port)) != errno.ECONNREFUSED


def _same_local_instance(port):
    import http.client
    import json
    import time

    # HTTPConnection talks directly to this literal address. It neither consults
    # proxy settings nor follows a Location header. Never open a server-supplied URL.
    conn = http.client.HTTPConnection(LOOPBACK, port, timeout=PROBE_TIMEOUT)
    deadline = time.monotonic() + PROBE_TIMEOUT
    timer = None
    try:
        conn.connect()
        sock = conn.sock

        def stop_reading():
            # A per-read socket timeout alone wouldn't bound a slow trickle of bytes.
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        timer = threading.Timer(deadline - time.monotonic(), stop_reading)
        timer.daemon = True
        timer.start()
        conn.request("GET", "/api/health", headers={"Accept": "application/json", "Connection": "close"})
        with conn.getresponse() as response:
            if response.status != 200 or response.headers.get_content_type() != "application/json":
                return False
            expected = response.length
            if expected is not None and expected > MAX_HEALTH_BYTES:
                return False
            body = response.read(MAX_HEALTH_BYTES + 1)
        if time.monotonic() >= deadline or len(body) > MAX_HEALTH_BYTES or expected not in (None, len(body)):
            return False
        health = json.loads(body)
        return (isinstance(health, dict) and health.get("app_id") == APP_ID
                and health.get("checkout_id") == checkout_id()
                and health.get("status") in ("healthy", "degraded")
                and isinstance(health.get("model_loaded"), bool))
    except (OSError, http.client.HTTPException, ValueError, RecursionError):
        return False
    finally:
        if timer is not None:
            timer.cancel()
        conn.close()


def _open_browser(url):
    import webbrowser
    try:
        webbrowser.open(url)
    except Exception:
        pass  # The URL is always printed for headless systems.


def _url(host, port):
    host = {"0.0.0.0": LOOPBACK, "::": "::1"}.get(host, host)
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def _port_error(port, reason):
    alternative = 8081 if port == 8080 else 8080
    print(f"[错误] {reason}。如需改用其他端口：lmsc --port {alternative}", file=sys.stderr)
    return 1


def _make_server(host, port, application):
    from werkzeug.serving import ThreadedWSGIServer

    class Server(ThreadedWSGIServer):
        # Never share a listener. On Windows SO_REUSEADDR can steal a live
        # port; unlike POSIX, it isn't needed for an immediate restart.
        allow_reuse_address = os.name != "nt"
        allow_reuse_port = False

    return Server(host, port, application)


def _serve(host, args):
    # Bind for real before constructing the application or announcing a URL. A
    # contender can take the port between the supervisor's check and this worker.
    def dispatch(environ, start_response):
        return app(environ, start_response)

    try:
        server = _make_server(host, args.port, dispatch)
    except (OSError, SystemExit):  # Werkzeug reports a bind failure with SystemExit(1).
        return _port_error(args.port, f"无法监听端口 {args.port}")
    with server:
        from app import create_app
        app = create_app()
        app.debug = args.debug
        if args.debug:
            from werkzeug.debug import DebuggedApplication
            app = DebuggedApplication(app, evalex=True)
            if hasattr(app, "trusted_hosts"):
                app.trusted_hosts.append(host)  # Match Werkzeug's run_simple debugger.
        bound_host, bound_port = server.socket.getsockname()[:2]
        url = _url(bound_host, bound_port)
        if bound_host in {"0.0.0.0", "::"}:
            print(f"注意：当前监听所有网络接口（{bound_host}）。")
        if args.debug:
            print("Flask 调试模式已启用，仅限受信任的开发环境。")
        print(f"LMSC 已启动：{url}\n按 Ctrl+C 停止", flush=True)
        if not args.no_browser:
            threading.Thread(target=_open_browser, args=(url,), daemon=True).start()
        server.serve_forever()
    return 0


def _supervise(argv):
    env = dict(os.environ, LMSC_SUPERVISED="1", PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, "-B", __file__, *argv]
    while True:
        try:
            result = subprocess.call(command, env=env)
        except KeyboardInterrupt:
            return 0
        if result != RESTART:
            return result
        print("更新完成，正在重启服务……", flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = _parse_args(argv)
    host = args.host or LOOPBACK
    try:
        busy = _port_in_use(host, args.port)
    except (OSError, UnicodeError) as exc:
        return _port_error(args.port, f"无法绑定地址 {host}：{exc}")
    if busy:
        if args.host is None and not args.debug and _same_local_instance(args.port):
            url = _url(LOOPBACK, args.port)
            print(f"LMSC 已在运行：{url}", flush=True)
            if not args.no_browser:
                _open_browser(url)
            return 0
        return _port_error(args.port, f"端口 {args.port} 已被占用，不能复用")
    if os.environ.get("LMSC_SUPERVISED") == "1":
        return _serve(host, args)
    return _supervise(argv)


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")  # Redirected Windows terminals may not support Chinese.
    sys.exit(main())
