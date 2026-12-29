"""The stage events of a deployed service, read from the journal of its host over SSH.

The command is ``journalctl`` (or what the operator names in its place) run as the SSH user, for
the configured units, as JSON records. A mark is the journal's own cursor of the newest record of
the units, and a reading is what the journal holds after it: no clock of either machine takes
part, so clocks that disagree lose no event. A message may be the event line itself or carry the
``identifier[pid]: `` prefix of the process that relayed it, and a line of a text format such as
``short-iso`` is read the same way. The host key is pinned: the connection uses only a copy of
the known-hosts file of the SSH target.

``journalctl`` answers an unknown unit with exit 0 and no output, so an empty answer proves
nothing. Before the first read each unit is asked for its last record; a unit without any record,
a failed SSH connection, a non-zero exit or a timeout make the source *unavailable* for the whole
run: the readings say so with a warning, which carries the exit status and the last line of the
error output, and the run reports client times only. An SSH target that is missing or unusable
does the same.
"""

from __future__ import annotations

import ipaddress
import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from sec_rag.errors import ConfigurationError
from sec_rag.pipeline_eval.settings import Journal, SshTarget
from sec_rag.pipeline_eval.stage_event_records import (
    EventReading,
    EventSource,
    StageEvent,
    parse_event_line,
)
from sec_rag.validated_json import describe_errors

_JOURNAL_FIELDS = "MESSAGE,_SYSTEMD_UNIT"
# What journalctl puts before a message: in its text formats a time and a host name, then the
# identifier and pid of the process that wrote it (a relay writes another service's lines).
_PROCESS_PREFIX = re.compile(r"^(?:\S+ +\S+ +)?[^\s\[\]{}\"]+\[\d+\]: ")
# The grammar of a journal cursor (``s=...;i=...``); it is put back into the journal command.
_CURSOR = re.compile(r"[A-Za-z0-9=;_-]+")
# The name of the copy of the known-hosts file in the directory ssh runs in. ssh splits the value
# of the option at spaces, and the ssh builds do not agree on how to quote one, so the option
# names this file relative to that directory and no path goes into it.
_KNOWN_HOSTS_COPY = "known_hosts"
_ERROR_LINE_CHARACTERS = 300
# The addresses ssh may print for a host the target names: what may be an IPv6 address (two
# colons or more, with its zone) and a dotted IPv4 address.
_IPV6_CANDIDATE = re.compile(
    r"(?<![\w.:])(?=[0-9A-Fa-f]*:[0-9A-Fa-f]*:)[0-9A-Fa-f:.]+(?:%[\w.-]+)?")
_IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?!\.?\d)")
# The options of every connection: no configuration file of the user, no password, no other host
# key than the pinned one, nothing forwarded.
_SSH_OPTIONS = (
    "BatchMode=yes", "IdentitiesOnly=yes", "PasswordAuthentication=no",
    "KbdInteractiveAuthentication=no", "StrictHostKeyChecking=yes", "GlobalKnownHostsFile=none",
    "UpdateHostKeys=no", "ForwardAgent=no", "ClearAllForwardings=yes", "PermitLocalCommand=no",
)


@dataclass(frozen=True)
class SshResult:
    exit_code: int
    stdout: str
    stderr: str = ""


class SshRunner(Protocol):
    def run(self, command: str, timeout: float) -> SshResult:
        """Run ``command`` on the server; raises ``OSError`` or ``TimeoutError`` when it cannot."""
        ...


def ssh_arguments(target: SshTarget) -> tuple[str, ...]:
    """The arguments of ``ssh`` up to and including the host; ssh must run in a directory that
    holds the copy of the known-hosts file."""
    options = (*_SSH_OPTIONS, f"UserKnownHostsFile={_KNOWN_HOSTS_COPY}")
    return ("-F", "none", "-T", *(part for option in options for part in ("-o", option)),
            "-i", target.identity_file.as_posix(), "-p", str(target.port), "-l", target.user,
            "--", target.host)


def _ipv6(found: re.Match[str]) -> str:
    """``<address>`` for a candidate that is an IPv6 address, the punctuation after it kept."""
    text = found[0]
    end = len(text)
    while end:
        try:
            ipaddress.ip_address(text[:end])
        except ValueError:
            if text[end - 1] not in ".:":
                break
            end -= 1
        else:
            return "<address>" + text[end:]
    return text


def _without_target(text: str, target: SshTarget) -> str:
    """``text`` of ssh with the key file, the host and the account of the target replaced, and
    every IP address, since ssh may print the one a host name resolved to."""
    for value, name in ((target.identity_file.as_posix(), "<identity_file>"),
                        (str(target.identity_file), "<identity_file>"),
                        (target.host, "<host>"),
                        (target.host.lower(), "<host>")):  # ssh writes a host name in lower case
        text = text.replace(value, name)
    text = _IPV4.sub("<address>", _IPV6_CANDIDATE.sub(_ipv6, text))
    # The account as a word of its own, before an ``@`` or anywhere else.
    return re.sub(rf"(?<![\w.-]){re.escape(target.user)}(?![\w-])", "<user>", text)


class SubprocessSsh:
    """``ssh <arguments of the target> <command>``."""

    def __init__(self, target: SshTarget) -> None:
        self._target = target
        self._arguments = ssh_arguments(target)

    def run(self, command: str, timeout: float) -> SshResult:
        with tempfile.TemporaryDirectory() as directory:
            shutil.copyfile(self._target.known_hosts_file, Path(directory) / _KNOWN_HOSTS_COPY)
            try:
                completed = subprocess.run(
                    ["ssh", *self._arguments, command], capture_output=True, text=True,
                    encoding="utf-8", errors="replace", timeout=timeout,
                    stdin=subprocess.DEVNULL, cwd=directory,
                )
            except subprocess.TimeoutExpired:
                raise TimeoutError from None
        return SshResult(completed.returncode, completed.stdout,
                         _without_target(completed.stderr, self._target))


def read_ssh_target(value: Any) -> SshTarget:
    """The SSH target of the deployment file, whose key and known-hosts file exist.

    The messages name fields, never a value: the values hold an address, an account and paths.
    """
    try:
        target = SshTarget.model_validate_json(json.dumps(value), strict=True)
    except ValidationError as failure:
        raise ConfigurationError(
            f"the SSH target cannot be used: {describe_errors(failure, 'journal.ssh')}") from None
    missing = [name for name in ("identity_file", "known_hosts_file")
               if not (getattr(target, name).is_absolute() and getattr(target, name).is_file())]
    if missing:
        raise ConfigurationError(
            f"the SSH target cannot be used: journal.ssh.{', journal.ssh.'.join(missing)} "
            "names no file")
    return target


def journal_command(program: str, units: Sequence[str], cursor: str) -> str:
    """The one remote argument: what the units wrote after ``cursor``. Only single quotes inside it
    (PowerShell 5.1 mangles double ones).

    ``units`` are checked against the closed grammar of a unit name by the settings, ``cursor``
    against the grammar of a cursor by the source.
    """
    selection = " ".join(f"-u {unit}" for unit in units)
    return (f"{program} {selection} --after-cursor='{cursor}' "
            f"-o json --output-fields={_JOURNAL_FIELDS} --no-pager")


def last_record_command(program: str, units: Sequence[str]) -> str:
    """The newest record of ``units``; its cursor is the position up to which they have written."""
    selection = " ".join(f"-u {unit}" for unit in units)
    return f"{program} {selection} -n 1 -o json --output-fields=_SYSTEMD_UNIT --no-pager"


def _cursor(output: str) -> str | None:
    """The cursor of the last record in ``output``, None when no line holds a usable one."""
    for line in reversed(output.splitlines()):
        try:
            record = json.loads(line)
        except ValueError:
            continue
        cursor = record.get("__CURSOR") if isinstance(record, dict) else None
        if isinstance(cursor, str) and _CURSOR.fullmatch(cursor):
            return cursor
    return None


def _message(line: str) -> str:
    """The message of one line of output: of a JSON record, or the line itself in a text format."""
    try:
        record = json.loads(line)
    except ValueError:
        return line
    if not isinstance(record, dict) or "MESSAGE" not in record:
        return line
    message = record["MESSAGE"]
    return message if isinstance(message, str) else ""


def parse_journal(output: str) -> tuple[StageEvent, ...]:
    """The events among the lines of ``journalctl``; every other line is ignored."""
    events = []
    for line in output.splitlines():
        event = parse_event_line(_PROCESS_PREFIX.sub("", _message(line), count=1))
        if event is not None:
            events.append(event)
    return tuple(events)


def _last_error_line(result: SshResult) -> str:
    """``: <the last line of the error output>``, shortened; empty when there is none."""
    lines = [line.strip() for line in result.stderr.splitlines() if line.strip()]
    return f": {lines[-1][:_ERROR_LINE_CHARACTERS]}" if lines else ""


class JournalSource:
    """Events from the journal of the units; one SSH call per mark and per reading, and one check
    of each unit per run."""

    def __init__(self, ssh: SshRunner, program: str, units: Sequence[str],
                 timeout_seconds: float) -> None:
        self._ssh, self._program = ssh, program
        self._units, self._timeout = tuple(units), timeout_seconds
        self._unavailable: str | None = None
        self._checked = False

    def mark(self) -> str | None:
        """The cursor of the newest record of the units; None when the journal is unavailable."""
        if not self._checked:
            self._unavailable = self._check_units()
            self._checked = True
        if self._unavailable is not None:
            return None
        outcome = self._ask(last_record_command(self._program, self._units))
        if isinstance(outcome, str):
            self._unavailable = outcome
            return None
        cursor = _cursor(outcome.stdout)
        if cursor is None:
            self._unavailable = ("the journal of the service's host gave no cursor"
                                 + _last_error_line(outcome))
        return cursor

    def events_since(self, start: str | None) -> EventReading:
        if self._unavailable is not None:
            return EventReading((), False, self._unavailable)
        outcome = self._ask(journal_command(self._program, self._units, start))
        if isinstance(outcome, str):
            self._unavailable = outcome  # one failed read ends the readings of the run
            return EventReading((), False, outcome)
        return EventReading(parse_journal(outcome.stdout))

    def _check_units(self) -> str | None:
        """None when every unit has a record; else the reason the journal cannot be used."""
        for unit in self._units:
            outcome = self._ask(last_record_command(self._program, [unit]))
            if isinstance(outcome, str):
                return outcome
            if not outcome.stdout.strip():
                return (f"the journal of the service's host holds no record of {unit}: the unit "
                        f"does not exist or is not readable by the SSH user"
                        + _last_error_line(outcome))
        return None

    def _ask(self, command: str) -> SshResult | str:
        """The result, or the warning when the call failed."""
        try:
            result = self._ssh.run(command, self._timeout)
        except TimeoutError:
            return "the journal of the service's host did not answer in time"
        except OSError:
            return "the journal of the service's host could not be reached over SSH"
        if result.exit_code != 0:
            return (f"reading the journal of the service's host failed (exit {result.exit_code})"
                    + _last_error_line(result))
        return result


class UnreachableJournal:
    """The source when no SSH connection can be set up: every reading says why."""

    def __init__(self, warning: str) -> None:
        self._warning = warning

    def mark(self) -> None:
        return None

    def events_since(self, start: None) -> EventReading:
        return EventReading((), False, self._warning)


def journal_source(settings: Journal, *, ssh: SshRunner | None = None) -> EventSource:
    """The journal of the deployment file: its units, read from its SSH target.

    A target that cannot be used does not fail the run: the source is unavailable.
    """
    if ssh is None:
        try:
            ssh = SubprocessSsh(read_ssh_target(settings.ssh))
        except ConfigurationError as failure:
            return UnreachableJournal(str(failure))
    return JournalSource(ssh, settings.command, settings.units, settings.timeout_seconds)
