"""The installed Codex program: where it is, what it loads and how a session process runs."""

from __future__ import annotations

import json
import queue
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from sec_rag.agent_eval.agents.process_tree import ProcessTree
from sec_rag.agent_eval.agents.session_types import HarnessFault

# Where the npm package of Codex keeps the native program, below its package directory.
_NATIVE_PACKAGE = Path("@openai/codex-win32-x64/vendor/x86_64-pc-windows-msvc/bin/codex.exe")
_NPM_LAYOUTS = (Path("node_modules/@openai/codex/node_modules"), Path("node_modules"))
_INSPECTION_TIMEOUT_SECONDS = 90


@dataclass(frozen=True)
class ListedSkill:
    name: str
    path: str  # its SKILL.md
    enabled: bool


@dataclass(frozen=True)
class Loadout:
    """What Codex would load for a session with given options."""

    skills: tuple[ListedSkill, ...]
    mcp_servers: tuple[str, ...]


@dataclass(frozen=True)
class OutputLine:
    text: str
    time: datetime  # when it arrived


class CodexProcess(Protocol):
    output_ended: bool

    def read_line(self, wait_seconds: float) -> OutputLine | None:
        """The next line of standard output; None when none arrived in time or it has ended."""

    def exit_code(self) -> int | None:
        """None while the process runs."""

    def close(self) -> None:
        """End the process and everything it started. May be called again."""


class CodexCli(Protocol):
    def loadout(
        self, options: Sequence[str], working_directory: Path, environment: Mapping[str, str]
    ) -> Loadout: ...

    def start(
        self,
        arguments: Sequence[str],
        working_directory: Path,
        environment: Mapping[str, str],
        user_message: str,
        error_log: Path,
    ) -> CodexProcess: ...


def find_codex_executable(search_path: str | None = None) -> Path:
    """The native program on the search path, also behind the command file npm installs.

    The command file itself is not used: it would parse the quotes of the options again.
    """
    native = shutil.which("codex.exe", path=search_path)
    if native:
        return Path(native)
    shim = shutil.which("codex", path=search_path)
    if shim:
        for layout in _NPM_LAYOUTS:
            candidate = Path(shim).parent / layout / _NATIVE_PACKAGE
            if candidate.is_file():
                return candidate
    raise HarnessFault("the Codex program (codex.exe) was not found on the search path")


class _RunningProcess:
    """A process tree whose standard output is read line by line in the background."""

    def __init__(
        self,
        arguments: Sequence[str],
        working_directory: Path,
        environment: Mapping[str, str],
        now: Callable[[], datetime],
        error_log: Path | None,
    ) -> None:
        errors = subprocess.DEVNULL if error_log is None else open(error_log, "ab")  # noqa: SIM115
        try:
            self._tree = ProcessTree(
                arguments,
                cwd=working_directory,
                env=dict(environment),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=errors,
            )
        except OSError as failure:
            raise HarnessFault(f"Codex could not be started ({type(failure).__name__})") from None
        finally:
            if error_log is not None:
                errors.close()
        self._now = now
        self._lines: queue.Queue[OutputLine | None] = queue.Queue()
        self.output_ended = False
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        try:
            for raw in self._tree.process.stdout:
                text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                self._lines.put(OutputLine(text, self._now()))
        finally:
            self._lines.put(None)

    def send(self, data: bytes, *, end: bool) -> None:
        stdin = self._tree.process.stdin
        try:
            stdin.write(data)
            stdin.flush()
            if end:
                stdin.close()
        except OSError:
            pass  # the process has ended; its output and exit code tell why

    def read_line(self, wait_seconds: float) -> OutputLine | None:
        if self.output_ended:
            return None
        try:
            line = self._lines.get(timeout=wait_seconds) if wait_seconds > 0 else (
                self._lines.get_nowait()
            )
        except queue.Empty:
            return None
        if line is None:
            self.output_ended = True
        return line

    def exit_code(self) -> int | None:
        return self._tree.process.poll()

    def close(self) -> None:
        self._tree.close()
        self._reader.join(timeout=5)


class InstalledCodex:
    """Runs the Codex program; ``command`` replaces the program found on the search path."""

    def __init__(
        self,
        command: Sequence[str] | None = None,
        *,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._command = tuple(command) if command else (str(find_codex_executable()),)
        self._now = now

    def loadout(
        self, options: Sequence[str], working_directory: Path, environment: Mapping[str, str]
    ) -> Loadout:
        """Ask ``codex app-server``, which calls no model, for the skills and MCP servers."""
        server = _RunningProcess(
            [*self._command, "app-server", *options], working_directory, environment, self._now,
            None,
        )
        deadline = time.monotonic() + _INSPECTION_TIMEOUT_SECONDS

        def send(message: dict[str, Any]) -> None:
            server.send((json.dumps(message) + "\n").encode("utf-8"), end=False)

        def call(number: int, method: str, parameters: dict[str, Any]) -> Any:
            send({"id": number, "method": method, "params": parameters})
            while time.monotonic() < deadline and not server.output_ended:
                line = server.read_line(0.2)
                if line is None:
                    continue
                answer = json.loads(line.text)
                if answer.get("id") == number and "method" not in answer:
                    return answer["result"]
            raise HarnessFault(f"codex app-server gave no answer to {method}")

        try:
            call(1, "initialize", {"clientInfo": {"name": "session-inspection", "version": "1"}})
            send({"method": "initialized"})
            listed = call(2, "skills/list", {"cwds": [str(working_directory)]})
            servers = call(3, "mcpServerStatus/list", {})
            return Loadout(
                skills=tuple(
                    ListedSkill(skill["name"], skill["path"], skill["enabled"])
                    for entry in listed["data"]
                    for skill in entry["skills"]
                ),
                mcp_servers=tuple(entry["name"] for entry in servers["data"]),
            )
        except (ValueError, KeyError, TypeError, AttributeError):
            raise HarnessFault("codex app-server gave an answer in an unknown form") from None
        finally:
            server.close()

    def start(
        self,
        arguments: Sequence[str],
        working_directory: Path,
        environment: Mapping[str, str],
        user_message: str,
        error_log: Path,
    ) -> CodexProcess:
        process = _RunningProcess(
            [*self._command, *arguments], working_directory, environment, self._now, error_log
        )
        process.send(user_message.encode("utf-8"), end=True)
        return process
