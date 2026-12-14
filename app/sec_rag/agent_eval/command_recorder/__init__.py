"""Record every ``sec-rag`` call of an agent session.

:mod:`~sec_rag.agent_eval.command_recorder.launcher` is the program in front of the client.
This module makes it installable (:func:`write_launcher_project`, :func:`configure_launcher`)
and turns the records of one session into the command records of its trace: the adapter notes
what is recorded as each turn begins (:func:`recorded_calls`), and
:func:`read_command_records` gives every call its turn from that.
"""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Sequence, Set
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import Base64Bytes, BaseModel, ConfigDict, Field

from sec_rag.agent_eval.command_recorder import launcher
from sec_rag.agent_eval.command_recorder.launcher import RECORD_DIRECTORY_VARIABLE
from sec_rag.agent_eval.trace import (
    REQUEST_SUBCOMMANDS,
    CommandRecord,
    JsonRequest,
    RawRequest,
)
from sec_rag.errors import ConfigurationError

__all__ = [
    "RECORD_DIRECTORY_VARIABLE",
    "RecorderError",
    "configure_launcher",
    "read_command_records",
    "recorded_calls",
    "write_launcher_project",
]

_LAUNCHER_PACKAGE = "sec_rag_launcher"
_LAUNCHER_PROJECT = f"""\
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "sec-rag-launcher"
version = "{launcher.RECORD_VERSION}"
requires-python = ">=3.11"
dependencies = []

[project.scripts]
sec-rag = "{_LAUNCHER_PACKAGE}:main"

[tool.hatch.build.targets.wheel]
packages = ["{_LAUNCHER_PACKAGE}"]
"""

# The commands of the client that are one word and read no request.
_ONE_WORD_COMMANDS = ("schema", "doctor", "setup", "install-skill")


class RecorderError(ConfigurationError):
    """The records of a session cannot be used: a fault of the harness, not of the agent."""


def write_launcher_project(directory: Path) -> None:
    """Write the installable project of the launcher into ``directory``, which must be new."""
    package = directory / _LAUNCHER_PACKAGE
    package.mkdir(parents=True)
    shutil.copyfile(launcher.__file__, package / "__init__.py")
    (directory / "pyproject.toml").write_text(_LAUNCHER_PROJECT, encoding="utf-8")


def configure_launcher(environment_directory: Path, client_command: Sequence[str]) -> None:
    """Tell the launcher installed in this virtual environment how to run the client.

    ``client_command`` names the client by full path, so that the launcher never looks it up on
    the search path, where it stands itself.
    """
    settings = {launcher.CLIENT_COMMAND_KEY: list(client_command)}
    (environment_directory / launcher.SETTINGS_FILE).write_text(
        json.dumps(settings), encoding="utf-8"
    )


class _LauncherRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    version: Literal[1]
    argv: list[str]
    cwd: str
    started_ns: int = Field(ge=0)
    finished: bool
    stdin_base64: Base64Bytes | None
    # Written when the call has finished.
    exit_code: int | None = None
    stdout_base64: Base64Bytes | None = None
    stderr_base64: Base64Bytes | None = None
    duration_seconds: float | None = Field(default=None, ge=0)


def recorded_calls(directory: Path) -> frozenset[str]:
    """The calls of the session that are recorded by now.

    An adapter takes this as each turn begins, before the agent gets what begins the turn.
    Raises ``RecorderError`` when the record directory cannot be read.
    """
    return frozenset(path.name for path in _record_paths(directory))


def read_command_records(
    directory: Path, turn_starts: Sequence[Set[str]]
) -> tuple[CommandRecord, ...]:
    """The command records of one session in the order in which the calls started.

    ``turn_starts`` holds, for each turn of the session in turn order, what
    :func:`recorded_calls` gave as the turn began. A call belongs to the last turn that began
    before it was recorded; the launcher records a call before it runs the client. No times
    are compared: Windows moves the wall clock in steps, so a call and the turn that follows
    it can read the same time.

    A call that did not finish, for example one killed with its session, has no exit code,
    envelope or wall time. Raises ``RecorderError`` when a record cannot be read or was there
    before the first turn began.
    """
    records = []
    for path in _record_paths(directory):
        turn = sum(path.name not in earlier for earlier in turn_starts)
        if turn == 0:
            raise RecorderError(f"a command was recorded before the first turn began: {path}")
        records.append(_command_record(path, turn))
    return tuple(records)


def _record_paths(directory: Path) -> list[Path]:
    try:
        return sorted(path for path in directory.iterdir() if path.suffix == ".json")
    except OSError:
        raise RecorderError(f"cannot read the record directory {directory}") from None


def _command_record(path: Path, turn: int) -> CommandRecord:
    try:
        record = _LauncherRecord.model_validate_json(path.read_bytes())
        if record.finished and (record.exit_code is None or record.duration_seconds is None):
            raise ValueError("a finished record is incomplete")
    except (OSError, ValueError):
        raise RecorderError(f"cannot read the command record {path}") from None
    seconds, nanoseconds = divmod(record.started_ns, 1_000_000_000)
    started_at = datetime.fromtimestamp(seconds, UTC) + timedelta(microseconds=nanoseconds // 1000)
    return CommandRecord(
        turn=turn,
        arguments=tuple(record.argv),
        subcommand=_subcommand(record.argv),
        request=_request(record.stdin_base64),
        exit_code=record.exit_code,
        envelope=_envelope(record.stdout_base64),
        started_at=started_at,
        wall_time_seconds=record.duration_seconds,
    )


def _subcommand(arguments: list[str]) -> str | None:
    """The command of the client that the arguments name, by the client's own command line.

    The client accepts an unambiguous beginning of ``--version`` and ``--help``; a call that
    asks for help prints it and runs nothing else.
    """
    if not arguments:
        return None
    if _is_option(arguments[0], "--version"):
        return "--version"
    if any(argument == "-h" or _is_option(argument, "--help") for argument in arguments):
        return "--help"
    if arguments[0] in _ONE_WORD_COMMANDS:
        return arguments[0]
    command = " ".join(arguments[:2])
    return command if len(arguments) >= 2 and command in REQUEST_SUBCOMMANDS else None


def _is_option(argument: str, option: str) -> bool:
    return len(argument) > 2 and option.startswith(argument)


def _request(data: bytes | None) -> JsonRequest | RawRequest | None:
    """What was sent on stdin: parsed when it is JSON, otherwise byte for byte."""
    if not data:
        return None
    try:
        value = _parse_json(data.decode("utf-8-sig"))
        return JsonRequest(value=value)
    except (ValueError, RecursionError):
        return RawRequest(data=data)


def _envelope(output: bytes | None) -> dict[str, Any] | None:
    """The response envelope of the client's protocol that the output holds, if it holds one."""
    if not output:
        return None
    try:
        document = _parse_json(output.decode("utf-8"))
    except (ValueError, RecursionError):
        return None
    if not (
        isinstance(document, dict)
        and type(document.get("version")) is int
        and document["version"] == 1
        and isinstance(document.get("status"), str)
        and isinstance(document.get("body"), dict)
        and "error_class" in document
        and isinstance(document["error_class"], str | None)
    ):
        return None
    return document


def _parse_json(text: str) -> Any:
    """The value of strict JSON text; ``ValueError`` when it cannot be kept in a trace."""
    value = json.loads(text, parse_constant=_reject_number, parse_float=_finite_number)
    # A lone surrogate is accepted by the parser but cannot be written as UTF-8.
    json.dumps(value, ensure_ascii=False).encode("utf-8")
    return value


def _finite_number(text: str) -> float:
    number = float(text)
    if not math.isfinite(number):
        _reject_number(text)
    return number


def _reject_number(_: str):
    raise ValueError("not a JSON number")
