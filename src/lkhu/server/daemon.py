"""lkhu daemon — a resident HTTP service that exclusively owns the LkhuEngine.

The hooks, MCP server, and CLI all become clients of this daemon and share the same memory
(a single SQLite/FAISS). The APScheduler lifecycle (daily/weekly) also runs inside this process.
Uses only the standard library for HTTP.

It binds to the loopback interface, but any web page the user visits can also send requests there.
Requests carrying a foreign ``Host`` (DNS rebinding) or a foreign ``Origin`` (cross-site POST) are
therefore refused.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from logging.handlers import RotatingFileHandler
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import parse_qs, urlparse

from lkhu import __version__
from lkhu.core.stats import memory_row
from lkhu.server.client import API_VERSION, daemon_host, daemon_port

if TYPE_CHECKING:
    from lkhu.core.engine import LkhuEngine
    from lkhu.platform.paths import LkhuPaths

__all__ = ["DaemonServer", "run_daemon"]

log = logging.getLogger("lkhu.daemon")

Json = dict[str, Any]


def _stats(eng: LkhuEngine, _query: Json) -> Json:
    return {**eng.dashboard_stats(), "data_dir": str(eng.paths.data_dir)}


def _memories(eng: LkhuEngine, query: Json) -> Json:
    return {"memories": eng.dump(include_archived=query.get("archived") == "1")}


_GET: dict[str, Callable[[LkhuEngine, Json], Json]] = {
    "/health": lambda e, _: {
        "ok": True,
        "version": __version__,
        "api": API_VERSION,
        "memories": e.vault.count(),
    },
    "/status": lambda e, _: e.status(),
    "/api/stats": _stats,
    "/api/memories": _memories,
}

_POST: dict[str, Callable[[LkhuEngine, Json], Json]] = {
    "/recall": lambda e, b: e.recall(b["query"], k=b.get("k")),
    "/associate": lambda e, b: e.associate(
        b["prompt"], session_id=b.get("session_id", ""), k=b.get("k", 3)
    ),
    "/wake": lambda e, b: e.wake(session_id=b.get("session_id", ""), n=b.get("n", 6)),
    "/recent": lambda e, b: {"memories": [memory_row(m) for m in e.recent(n=b.get("n", 10))]},
    "/remember": lambda e, b: {
        "id": e.remember(
            b["content"], kind=b.get("kind", "fact"), session_id=b.get("session_id", "")
        ).id
    },
    "/observe": lambda e, b: {
        "id": e.observe(
            b["content"], session_id=b.get("session_id", ""), strength=b.get("strength")
        ).id
    },
    "/forget": lambda e, b: e.forget(b["query"], confirm=b.get("confirm", False)),
    "/recall_session": lambda e, b: {"text": e.recall_session(b["session_id"])},
    "/export": lambda e, b: {"exported": e.export(b["out_path"]), "path": b["out_path"]},
    "/import": lambda e, b: {"imported": e.import_records(b["records"])},
}


class _Server(ThreadingHTTPServer):
    """HTTP server that knows its engine."""

    engine: LkhuEngine
    stop: Callable[[], None]

    def trusts(self, netloc: str) -> bool:
        """Whether a Host/Origin authority names this server."""
        host, port = self.server_address[0], self.server_address[1]
        names = {"127.0.0.1", "localhost", "[::1]", str(host), daemon_host()}
        return netloc in {f"{name}:{port}" for name in names}


class _Handler(BaseHTTPRequestHandler):
    """Daemon request handler. Maps each path to an engine operation."""

    server_version = f"lkhu-daemon/{__version__}"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass  # suppress access logs (avoid polluting stdio)

    @property
    def _srv(self) -> _Server:
        return cast(_Server, self.server)

    def _send(self, code: int, payload: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, code: int, obj: Any) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json")

    def _refused(self) -> bool:
        """Refuse requests that a web page could have caused."""
        origin = self.headers.get("Origin")
        if self._srv.trusts(self.headers.get("Host", "")) and (
            origin is None or self._srv.trusts(urlparse(origin).netloc)
        ):
            return False
        self._send_json(403, {"error": "forbidden"})
        return True

    def _run(self, routes: dict[str, Callable[[LkhuEngine, Json], Json]], path: str) -> None:
        handler = routes.get(path)
        if handler is None:
            self._send_json(404, {"error": "not found"})
            return
        try:
            result = handler(self._srv.engine, self._arguments())
        except Exception as e:  # noqa: BLE001 — reported to the client and logged
            log.exception("%s %s failed", self.command, path)
            self._send_json(500, {"error": str(e)})
            return
        self._send_json(200, result)

    def _arguments(self) -> Json:
        if self.command == "GET":
            return {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
        length = int(self.headers.get("Content-Length", 0))
        body: Json = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        return body

    def do_GET(self) -> None:  # noqa: N802
        if self._refused():
            return
        path = urlparse(self.path).path
        if path in ("/", "/dashboard"):
            from lkhu.server.dashboard import render_dashboard

            self._send(200, render_dashboard().encode("utf-8"), "text/html")
        else:
            self._run(_GET, path)

    def do_POST(self) -> None:  # noqa: N802
        if self._refused():
            return
        if self.path == "/shutdown":
            self._send_json(200, {"ok": True})
            # Off-thread, so that this response is not held up by the work of closing.
            threading.Thread(target=self._srv.stop).start()
        else:
            self._run(_POST, self.path)


class DaemonServer:
    """A daemon that owns the engine and exposes it over HTTP.

    Args:
        engine: The LkhuEngine to own exclusively.
        host: Bind host.
        port: Bind port.
        start_scheduler: Whether to also run the lifecycle scheduler (daily/weekly).
    """

    def __init__(
        self,
        engine: LkhuEngine,
        host: str | None = None,
        port: int | None = None,
        start_scheduler: bool = False,
    ):
        self.engine = engine
        self._httpd = _Server(
            (host or daemon_host(), port if port is not None else daemon_port()), _Handler
        )
        self._httpd.engine = engine
        self._httpd.stop = self.shutdown
        self._closing = threading.Lock()
        self._closed = False
        self.host, self.port = str(self._httpd.server_address[0]), self._httpd.server_address[1]
        self._scheduler = None
        if start_scheduler:
            from lkhu.platform.scheduler import LkhuScheduler

            jobs = engine.lifecycle
            self._scheduler = LkhuScheduler()
            self._scheduler.register_lifecycle(
                # The nightly job runs only what is due, so a catch-up shortly before 03:00
                # is not followed by a second round of forgetting.
                daily_job=lambda: self._safely("daily", jobs.run_due),
                weekly_job=lambda: self._safely("weekly", jobs.run_weekly),
                daily_cron=engine.config["consolidation"]["schedule_cron"],
                weekly_cron=engine.config["cleansing"]["schedule_cron"],
            )
            self._scheduler.start()
            # Catch up on whatever was missed while the daemon was down, without delaying startup.
            threading.Thread(
                target=self._safely, args=("catch-up", jobs.run_due), daemon=True
            ).start()

    @staticmethod
    def _safely(name: str, job: Callable[[], object]) -> None:
        """Run a lifecycle job. A failure is logged and never takes the daemon down."""
        try:
            log.info("lifecycle %s: %s", name, job())
        except Exception:  # noqa: BLE001
            log.exception("lifecycle %s failed", name)

    def serve_forever(self) -> None:
        """Blocking service loop."""
        self._httpd.serve_forever()

    def start_background(self) -> threading.Thread:
        """Start the service in a background thread (for tests/embedded use)."""
        t = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        t.start()
        return t

    def shutdown(self) -> None:
        """Shut down the service and close the engine (safe to call twice).

        The port is released last: once a client finds it closed, the store is free to open.
        """
        with self._closing:
            if self._closed:
                return
            self._closed = True
            if self._scheduler is not None:
                self._scheduler.shutdown(wait=True)
            self._httpd.shutdown()
            self.engine.close()
            self._httpd.server_close()


def _log_to_file(paths: LkhuPaths) -> None:
    paths.logs_dir.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        paths.logs_dir / "daemon.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    root = logging.getLogger("lkhu")
    root.addHandler(handler)
    root.setLevel(logging.INFO)


def run_daemon() -> None:
    """Production daemon entry point (``lkhu daemon``). Exits quietly if already up."""
    from lkhu.core.engine import LkhuEngine
    from lkhu.platform.ollama import configured_embedder
    from lkhu.platform.paths import LkhuPaths
    from lkhu.server.client import LkhuClient

    if LkhuClient().health():
        return  # already running

    _log_to_file(LkhuPaths())
    try:
        server = DaemonServer(LkhuEngine.open(configured_embedder()), start_scheduler=True)
    except Exception:
        log.exception("the daemon could not start")
        raise
    log.info("daemon %s listening on %s:%s", __version__, server.host, server.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
