"""The telemetry of a Codex session, received on a loopback port.

Codex reports there what its event stream lacks: the model and login mode of the session and
its own observation that a skill was used. Under a ChatGPT login the events also name the
account, so only the attributes listed here are kept and the posted data is dropped at once.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

CONVERSATION_STARTS = "codex.conversation_starts"
SKILL_INVOCATION = "codex.skill_invocation"
TOOL_DECISION = "codex.tool_decision"
TOOL_RESULT = "codex.tool_result"
_COMMON = ("event.timestamp", "conversation.id")
_ATTRIBUTES = {
    CONVERSATION_STARTS: (
        *_COMMON, "model", "auth_mode", "approval_policy", "sandbox_policy", "mcp_servers",
        "reasoning_effort",
    ),
    SKILL_INVOCATION: (*_COMMON, "skill.name", "skill.scope", "skill.invocation_type"),
    TOOL_DECISION: (*_COMMON, "call_id"),
    TOOL_RESULT: (*_COMMON, "call_id"),
}
_EVENT_NAME = "event.name"
_LOOPBACK = "127.0.0.1"


class TelemetryCollector:
    """An OTLP/HTTP log receiver that lives as long as its ``with`` block."""

    def __init__(self) -> None:
        self._events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None

    def __enter__(self) -> TelemetryCollector:
        collector = self

        class Receiver(BaseHTTPRequestHandler):
            def log_message(self, *arguments: object) -> None:
                pass

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                collector._keep(body)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

        self._server = ThreadingHTTPServer((_LOOPBACK, 0), Receiver)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *failure: object) -> None:
        self._server.shutdown()
        self._server.server_close()

    def options(self) -> list[str]:
        """The command-line options that send a session's log events here, and nothing else."""
        endpoint = f"http://{_LOOPBACK}:{self._server.server_address[1]}/v1/logs"
        settings = (
            f'otel.exporter={{otlp-http={{endpoint="{endpoint}", protocol="json"}}}}',
            "otel.log_user_prompt=false",
            'otel.metrics_exporter="none"',
            'otel.trace_exporter="none"',
        )
        return [part for setting in settings for part in ("-c", setting)]

    def events(self) -> list[dict[str, Any]]:
        """The events received so far: their name and the attributes that are kept."""
        with self._lock:
            return list(self._events)

    def _keep(self, body: bytes) -> None:
        try:
            records = [
                record
                for resource in json.loads(body)["resourceLogs"]
                for scope in resource["scopeLogs"]
                for record in scope["logRecords"]
            ]
            events = []
            for record in records:
                attributes = {
                    entry["key"]: next(iter(entry["value"].values()), None)
                    for entry in record.get("attributes", [])
                }
                name = attributes.get(_EVENT_NAME)
                if name in _ATTRIBUTES:
                    kept = {key: attributes[key] for key in _ATTRIBUTES[name] if key in attributes}
                    events.append({_EVENT_NAME: name, **kept})
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            return  # not a log export; a missing event is noticed by whoever needs it
        with self._lock:
            self._events += events
