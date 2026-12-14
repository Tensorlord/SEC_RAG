"""Shared test helpers: a local HTTP service on an ephemeral loopback port and a CLI runner."""

from __future__ import annotations

import io
import json
import os
import re
import socket
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from sec_rag_client.commands import run

TOKEN = "tkn-Zx9_Qw3-8LmN2vB7cD4fG6hJ1kP5rS0tUaYeWiOo"
OK_ENVELOPE = {"version": 1, "status": "ok", "body": {"company": "Example"}, "error_class": None}
SEARCH_ARGV = ["filings", "search", "--output", "json", "--request-json", "-"]
REQUEST = '{"company": "AAPL", "period": "FY2024"}'
COMPANIES_ARGV = ["companies", "search", "--output", "json", "--request-json", "-"]
COMPANIES_REQUEST = '{"query": "acme harbor"}'


# Prose is open text, so a check on it never guesses what a word means. It lists every item that
# has the structure of an address or a path (it holds one of these characters) and the test
# compares that list with the exact set the document may name.
_ITEM_DELIMITERS = re.compile(r"[\s`\"',;()|*\[\]{}]+")
_ITEM_CHARACTERS = frozenset("./\\@~:")


def structured_items(text: str) -> set[str]:
    """Every delimited item of the text that holds one of the characters in _ITEM_CHARACTERS."""
    items = {item.rstrip(".:,") for item in _ITEM_DELIMITERS.split(text)}
    return {
        item
        for item in items
        if any(c.isalnum() for c in item) and not _ITEM_CHARACTERS.isdisjoint(item)
    }


def envelope(status: str, error_class: str | None, **body: Any) -> dict[str, Any]:
    return {"version": 1, "status": status, "body": body, "error_class": error_class}


@dataclass
class Recorded:
    method: str
    path: str
    headers: list[tuple[str, str]]
    body: bytes

    def header(self, name: str) -> str | None:
        values = [v for k, v in self.headers if k.lower() == name.lower()]
        return values[0] if values else None


@dataclass
class Service:
    server: ThreadingHTTPServer
    release: threading.Event
    requests: list[Recorded] = field(default_factory=list)
    behavior: Callable[[BaseHTTPRequestHandler], None] = None  # type: ignore[assignment]

    @property
    def port(self) -> int:
        return self.server.server_address[1]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def reply_json(self, status: int, document: Any) -> None:
        self.behavior = lambda handler: send_body(
            handler, status, json.dumps(document).encode("utf-8")
        )

    def reply_raw(self, status: int, body: bytes, **headers: str) -> None:
        self.behavior = lambda handler: send_body(handler, status, body, headers)

    def reply_for_route(self, route: str, status: int, document: Any) -> None:
        """Answer `route` with `document`; every other route is answered `ok`, as a service
        that has the other commands does."""

        def behavior(handler: BaseHTTPRequestHandler) -> None:
            if handler.path == route:
                send_body(handler, status, json.dumps(document).encode("utf-8"))
            else:
                send_body(handler, 200, json.dumps(OK_ENVELOPE).encode("utf-8"))

        self.behavior = behavior


def send_body(
    handler: BaseHTTPRequestHandler,
    status: int,
    body: bytes,
    headers: dict[str, str] | None = None,
) -> None:
    handler.send_response(status)
    for name, value in (headers or {}).items():
        handler.send_header(name.replace("_", "-"), value)
    if not headers or "Content-Length" not in headers:
        handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


@pytest.fixture
def service():
    release = threading.Event()
    holder: dict[str, Service] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            holder["service"].requests.append(
                Recorded(
                    self.command, self.path, list(self.headers.items()), self.rfile.read(length)
                )
            )
            holder["service"].behavior(self)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    stub = Service(server, release)
    stub.reply_json(200, OK_ENVELOPE)
    holder["service"] = stub
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    yield stub
    release.set()
    server.shutdown()
    server.server_close()


@pytest.fixture(autouse=True)
def isolated_home(tmp_path_factory, monkeypatch) -> Path:
    """A fresh empty home for every test, so a real ~/.config/sec-rag changes no result."""
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("SEC_RAG_CLIENT_CONFIG", raising=False)
    return home


def home_environ(home: Path) -> dict[str, str]:
    """The environment of a process whose home directory is `home` (both systems' variables)."""
    return {"HOME": str(home), "USERPROFILE": str(home)}


CLIENT = Path(__file__).resolve().parents[1]


@pytest.fixture
def run_process(isolated_home):
    """Run `python -m sec_rag_client` as a process whose home is the test's empty home."""

    def run(*args: str, stdin: bytes = b"", environ: dict[str, str] | None = None):
        env = {
            "PYTHONPATH": str(CLIENT / "src"),
            "PYTHONIOENCODING": "utf-8",
            **home_environ(isolated_home),
        }
        for name in ("SYSTEMROOT", "SystemRoot", "TEMP", "TMP"):
            if name in os.environ:
                env[name] = os.environ[name]
        env.update(environ or {})
        return subprocess.run(
            [sys.executable, "-m", "sec_rag_client", *args],
            input=stdin,
            capture_output=True,
            env=env,
            timeout=60,
            check=False,
        )

    return run


def unused_loopback_url() -> str:
    """A URL on a loopback port that nothing listens on."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{probe.getsockname()[1]}"


def valid_config(token_file: Path, base_url: str) -> dict[str, Any]:
    return {
        "version": 1,
        "base_url": base_url,
        "token_file": str(token_file),
        "request_timeout_seconds": 5,
    }


@dataclass
class Setup:
    """A client configuration on disk: the environment to run with and its files."""

    directory: Path
    environ: dict[str, str]
    token_file: Path
    config_file: Path
    config: dict[str, Any]

    def rewrite(self, **changes: Any) -> None:
        """Replace the configuration with the valid one changed by `changes` (None deletes)."""
        config = {**self.config, **changes}
        config = {key: value for key, value in config.items() if value is not None}
        self.config_file.write_text(json.dumps(config), encoding="utf-8")


@pytest.fixture
def setup(tmp_path, service) -> Setup:
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN + "\n", encoding="utf-8")
    config_file = tmp_path / "client.json"
    config = valid_config(token_file, service.url)
    config_file.write_text(json.dumps(config), encoding="utf-8")
    return Setup(
        tmp_path, {"SEC_RAG_CLIENT_CONFIG": str(config_file)}, token_file, config_file, config
    )


@dataclass
class Outcome:
    code: int
    stdout: str
    stderr: str

    @property
    def envelope(self) -> dict[str, Any]:
        assert self.stdout.count("\n") == 1 and self.stdout.endswith("\n"), self.stdout
        return json.loads(self.stdout)


def run_cli(
    environ: dict[str, str], argv: list[str] | None = None, stdin: str | bytes = REQUEST
) -> Outcome:
    stdin_stream = io.BytesIO(stdin if isinstance(stdin, bytes) else stdin.encode("utf-8"))
    stdout, stderr = io.StringIO(), io.StringIO()
    code = run(
        SEARCH_ARGV if argv is None else argv,
        stdin=stdin_stream,
        stdout=stdout,
        stderr=stderr,
        environ=environ,
    )
    return Outcome(code, stdout.getvalue(), stderr.getvalue())
