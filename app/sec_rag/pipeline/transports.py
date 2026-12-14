"""Transport adapters for the application command contract."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from typing import Any, TextIO

from sec_rag.pipeline.application import RESPONSE_ENVELOPE_VERSION, RequestContext


@dataclass(frozen=True)
class TransportResult:
    response: dict[str, Any]
    exit_code: int


class InProcessTransport:
    """Exercise application contract without a process or shell boundary."""

    def __init__(self, application, *, caller: str = "test-caller"):
        self.application, self.caller = application, caller

    async def execute(self, command: str, request: dict[str, Any], *, deadline: float):
        return await self.application.execute(
            command, request, RequestContext(self.caller, "in_process", deadline)
        )


class CliTestTransport:
    """Run the CLI JSON boundary in-process on the caller's event loop."""

    def __init__(self, application, *, caller: str = "test-caller"):
        self.application, self.caller = application, caller

    async def execute(self, command: str, request: dict[str, Any], *, deadline: float):
        encoded_request = json.dumps(request, ensure_ascii=False, allow_nan=False)
        decoded_request = json.loads(encoded_request)
        response = await self.application.execute(
            command, decoded_request, RequestContext(self.caller, "cli", deadline)
        )
        return json.loads(json.dumps(response, ensure_ascii=False, allow_nan=False))


def _utf8(stream: TextIO) -> TextIO:
    """The process stream reading and writing UTF-8, as the JSON contract says.

    A Windows pipe otherwise uses the ANSI code page: a passage with a character outside it
    (U+2612) would crash the write, and a UTF-8 request would be misread.
    """
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8")
    return stream


def cli_main(argv=None, *, stdin: TextIO | None = None, stdout: TextIO | None = None,
             stderr: TextIO | None = None, application_factory=None,
             secret_store=None) -> int:
    """Read one JSON request from stdin and write its versioned response to stdout."""
    import argparse
    import asyncio
    import time

    stdin = stdin or _utf8(sys.stdin)
    stdout = stdout or _utf8(sys.stdout)
    stderr = stderr or sys.stderr
    parser = argparse.ArgumentParser(prog="sec-rag")
    sub = parser.add_subparsers(dest="group", required=True)
    for group, actions in (("filings", ("search", "index")), ("catalog", ("refresh",)),
                           ("jobs", ("status",)), ("evidence", ("search",)), ("facts", ("search",)),
                           ("companies", ("search",))):
        action_parser = sub.add_parser(group).add_subparsers(dest="action", required=True)
        for action in actions:
            cmd = action_parser.add_parser(action)
            cmd.add_argument("--output", choices=("json",), required=True)
            cmd.add_argument("--request-json", choices=("-",), required=True)
    try:
        args = parser.parse_args(argv)
        command = f"{args.group} {args.action}"
        try:
            request = json.loads(stdin.read())
        except (json.JSONDecodeError, UnicodeError):
            response = {"version": RESPONSE_ENVELOPE_VERSION, "status": "invalid_request",
                        "body": {"message": "Cannot read one JSON request object"},
                        "error_class": "invalid_request"}
            code = 2
        else:
            from sec_rag.pipeline.application import InvalidRequest, _validate

            try:
                _validate(command, request)
                if application_factory is None:
                    from sec_rag.pipeline.runtime import create_application
                    application = create_application(
                        os.environ.get("SEC_RAG_CONFIG"), secret_store=secret_store)
                else:
                    application = application_factory()
                caller = os.environ.get("SEC_RAG_CALLER", "local-cli")
                context = RequestContext(
                    caller, "cli", time.time() + application.foreground_timeout_seconds
                )
                async def execute_application():
                    initialize = getattr(application.index, "initialize", None)
                    if initialize is not None:
                        await initialize(vector_size=application.embedder.dimensions)
                    return await application.execute(command, request, context)

                if sys.platform == "win32":
                    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
                        response = runner.run(execute_application())
                else:
                    response = asyncio.run(execute_application())
                code = exit_code(response)
            except InvalidRequest as exc:
                response = {"version": RESPONSE_ENVELOPE_VERSION, "status": "invalid_request",
                            "body": {"message": str(exc)}, "error_class": "invalid_request"}
                code = 2
            except Exception as exc:
                from sec_rag.errors import ConfigurationError

                if isinstance(exc, ConfigurationError):
                    response = {"version": RESPONSE_ENVELOPE_VERSION, "status": "configuration_error",
                                "body": {"message": "Application configuration is unavailable or invalid."},
                                "error_class": "configuration_error"}
                    code = 3
                else:
                    stderr.write("sec-rag: internal error\n")
                    response = {"version": RESPONSE_ENVELOPE_VERSION, "status": "internal_error",
                                "body": {"message": "Requested evidence is temporarily unavailable."},
                                "error_class": "internal_error"}
                    code = 4
    except SystemExit as exc:
        return int(exc.code)
    stdout.write(json.dumps(response, ensure_ascii=False, allow_nan=False) + "\n")
    return code


def exit_code(response: dict[str, Any]) -> int:
    return {"invalid_request": 2, "configuration_error": 3,
            "internal_error": 4, "service_unavailable": 7}.get(response.get("error_class"), 0)
