"""The seven sec-rag command lines: stdin handling, envelope output and exit codes."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from contextlib import redirect_stderr, redirect_stdout
from typing import IO, Any

from sec_rag_client import __version__, skill_install
from sec_rag_client.contract import add_schema_parser, print_schema
from sec_rag_client.diagnosis import ROUTE_REJECTION_MESSAGE, add_doctor_parser, print_diagnosis
from sec_rag_client.envelope import client_envelope, exit_code, render_envelope
from sec_rag_client.help_text import help_arguments

COMMANDS = {
    "filings": ("search", "index"),
    "catalog": ("refresh",),
    "jobs": ("status",),
    "evidence": ("search",),
    "facts": ("search",),
    "companies": ("search",),
}

# `setup` is parsed by its own module, which is imported only when the command is run, so the
# other commands do not pay for it; the parser here only lists it in `sec-rag --help`.
SETUP_COMMAND = "setup"
SETUP_SUMMARY = "configure the client and install the skill (run it yourself, in a terminal)"

# `companies search` is the one command an older service lacks: that service answers
# its unknown route with the fixed route-rejection text, which the client replaces by its own
# envelope. Both are fixed strings compared for equality; no other command or envelope is touched.
COMPANIES_SEARCH = ("companies", "search")
OLDER_SERVICE_MESSAGE = (
    "The service does not answer companies search. Its operator may need to update it; "
    "sec-rag doctor checks the base_url path."
)

INVALID_STDIN = "Cannot read one JSON request object"
INTERNAL_ERROR = "The client failed unexpectedly."


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sec-rag")
    parser.add_argument("--version", action="version", version=f"sec-rag-client {__version__}")
    groups = parser.add_subparsers(dest="group", required=True)
    for group, actions in COMMANDS.items():
        action_parsers = groups.add_parser(group).add_subparsers(dest="action", required=True)
        for action in actions:
            command = action_parsers.add_parser(action, **help_arguments(group, action))
            command.add_argument("--output", choices=("json",), required=True)
            command.add_argument("--request-json", choices=("-",), required=True)
    skill_install.add_subcommand(groups)
    groups.add_parser(SETUP_COMMAND, help=SETUP_SUMMARY, add_help=False)
    add_schema_parser(groups, COMMANDS)
    add_doctor_parser(groups)
    return parser


def run(
    argv: Sequence[str] | None = None,
    *,
    stdin: IO[Any],
    stdout: IO[str],
    stderr: IO[str],
    environ: Mapping[str, str],
) -> int:
    """Run one command line; return the process exit code."""
    arguments = sys.argv[1:] if argv is None else list(argv)
    if arguments[:1] == [SETUP_COMMAND]:
        from sec_rag_client import setup

        return setup.run(arguments[1:], stdin=stdin, stdout=stdout, stderr=stderr, environ=environ)

    parser = build_parser()
    try:
        with redirect_stdout(stdout), redirect_stderr(stderr):
            args = parser.parse_args(arguments)
    except SystemExit as exit_request:
        return exit_request.code if isinstance(exit_request.code, int) else 0

    if args.group == skill_install.COMMAND:
        return skill_install.run(args, stdout=stdout, stderr=stderr, environ=environ)
    if args.group == "schema":
        return print_schema(args, stdout)
    if args.group == "doctor":
        return print_diagnosis(stdout, environ)

    # Like the server CLI, a request that is not one JSON object is rejected before the
    # configuration is read.
    request = _read_request(stdin)
    if request is None:
        envelope = client_envelope("invalid_request", INVALID_STDIN)
        return _emit(stdout, envelope, token=None)

    # Deferred: only a request command needs the configuration loader and the HTTP stack.
    from sec_rag_client.config import ConfigurationError, load_config, read_token
    from sec_rag_client.transport import send

    token = None
    try:
        config = load_config(environ)
        token = read_token(config.token_file)
        envelope = send(config, token, args.group, args.action, request)
        if (args.group, args.action) == COMPANIES_SEARCH:
            envelope = _older_service_answer(envelope)
    except ConfigurationError as error:
        envelope = client_envelope("configuration_error", str(error))
    except Exception:
        stderr.write("sec-rag: internal error\n")
        envelope = client_envelope("internal_error", INTERNAL_ERROR)
    return _emit(stdout, envelope, token=token)


def _older_service_answer(envelope: dict[str, Any]) -> dict[str, Any]:
    """The client's own envelope when an older service rejected the route, else `envelope`."""
    if (
        envelope.get("error_class") == "invalid_request"
        and envelope["body"].get("message") == ROUTE_REJECTION_MESSAGE
    ):
        return client_envelope("service_unavailable", OLDER_SERVICE_MESSAGE)
    return envelope


def _read_request(stdin: IO[Any]) -> bytes | None:
    """The stdin text as UTF-8 bytes when it is exactly one JSON object, otherwise None."""
    try:
        data = stdin.read()
        text = data.decode("utf-8-sig") if isinstance(data, bytes) else data
        if not isinstance(json.loads(text), dict):
            return None
        return text.encode("utf-8")
    except (ValueError, OSError):  # includes JSONDecodeError and UnicodeError
        return None


def _emit(stdout: IO[str], envelope: dict[str, Any], *, token: str | None) -> int:
    line = render_envelope(envelope)
    if token is not None and token in line:
        # A service that echoes the credential back must not get it into the output.
        from sec_rag_client.transport import UNEXPECTED_ANSWER

        envelope = client_envelope("service_unavailable", UNEXPECTED_ANSWER)
        line = render_envelope(envelope)
    stdout.write(line + "\n")
    return exit_code(envelope)


def main(argv: Sequence[str] | None = None) -> int:
    stdout = sys.stdout
    reconfigure = getattr(stdout, "reconfigure", None)
    if reconfigure is not None:
        # The envelope is UTF-8 JSON with LF line ends whatever the platform's console is.
        reconfigure(encoding="utf-8", errors="backslashreplace", newline="\n")
    return run(
        sys.argv[1:] if argv is None else argv,
        stdin=sys.stdin.buffer,
        stdout=stdout,
        stderr=sys.stderr,
        environ=os.environ,
    )
