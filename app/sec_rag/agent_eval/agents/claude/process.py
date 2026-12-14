"""The process that runs the Claude Agent SDK, seen from the harness.

The SDK hands its whole process environment to the CLI it starts, so it runs in a process of
its own whose environment is exactly the agent's. Both sides exchange one JSON object per
line (see :mod:`sec_rag.agent_eval.agents.claude.sdk_worker`).
"""

from __future__ import annotations

import collections
import contextlib
import json
import os
import queue
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO, Any

from sec_rag.agent_eval.agents.process_tree import ProcessTree

_WORKER = Path(__file__).resolve().parent / "sdk_worker.py"
# How long a process that was told to close may take to end.
_CLOSE_SECONDS = 15.0
_READER_SECONDS = 2.0
_DIAGNOSTIC_LINES = 20


class AgentProcessEnded(RuntimeError):
    """The process ended, or sent something unreadable, while a message was expected. The
    text holds the end of its error output, which the caller redacts before showing it."""


class WorkerProcess:
    def __init__(
        self,
        command: Sequence[str],
        *,
        environment: Mapping[str, str],
        working_directory: Path,
    ):
        self._tree = ProcessTree(
            command,
            env=dict(environment),  # the whole environment: nothing of the harness's own
            cwd=working_directory,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._process = self._tree.process
        self._received: queue.Queue[bytes | None] = queue.Queue()
        self._errors: collections.deque[bytes] = collections.deque(maxlen=_DIAGNOSTIC_LINES)
        self._output_reader = threading.Thread(target=self._read_output, daemon=True)
        self._error_reader = threading.Thread(target=self._read_errors, daemon=True)
        self._output_reader.start()
        self._error_reader.start()

    @property
    def pid(self) -> int:
        return self._process.pid

    def send(self, message: Mapping[str, Any]) -> None:
        try:
            self._process.stdin.write(json.dumps(message).encode("ascii") + b"\n")
            self._process.stdin.flush()
        except OSError:
            raise self._ended() from None

    def receive(self, timeout_seconds: float) -> Mapping[str, Any]:
        """The next message; ``TimeoutError`` when none comes in time."""
        try:
            line = self._received.get(timeout=timeout_seconds)
        except queue.Empty:
            raise TimeoutError from None
        if line is None:
            self._received.put(None)
            raise self._ended()
        try:
            message = json.loads(line)
            if not isinstance(message, dict):
                raise ValueError
        except ValueError:
            raise AgentProcessEnded("the agent process sent a line that is not a message") from None
        return message

    def close(self, *, finished: bool) -> None:
        """End the process and every process it started. ``finished`` says that the session
        is over, so the process may close it itself first."""
        if finished and self._process.poll() is None:
            try:
                self.send({"type": "close"})
                self._process.wait(_CLOSE_SECONDS)
            except (AgentProcessEnded, subprocess.TimeoutExpired):
                pass
        self._tree.close()
        self._close_stream(self._process.stdin)
        for stream, reader in (
            (self._process.stdout, self._output_reader),
            (self._process.stderr, self._error_reader),
        ):
            reader.join(_READER_SECONDS)
            # A process that the agent left running can still hold the pipe; closing it then
            # would wait for that process, so the reading thread is left to end with it.
            if not reader.is_alive():
                self._close_stream(stream)

    @staticmethod
    def _close_stream(stream: IO[bytes]) -> None:
        with contextlib.suppress(OSError):
            stream.close()

    def _ended(self) -> AgentProcessEnded:
        self._error_reader.join(timeout=1.0)
        tail = b"".join(self._errors).decode("utf-8", "replace").strip()
        return AgentProcessEnded(f"the agent process ended; its last error output: {tail}")

    def _read_output(self) -> None:
        try:
            for line in self._process.stdout:
                self._received.put(line)
        except (OSError, ValueError):
            pass
        self._received.put(None)

    def _read_errors(self) -> None:
        try:
            for line in self._process.stderr:
                self._errors.append(line)
        except (OSError, ValueError):
            pass


def start_sdk_worker(
    environment: Mapping[str, str], working_directory: Path, options: Mapping[str, Any]
) -> WorkerProcess:
    """Start the SDK in a process with exactly ``environment`` and the client ``options``."""
    process = WorkerProcess(
        # -I: no PYTHON* variable and no directory of the script or the user adds a module.
        [sys.executable, "-I", str(_WORKER)],
        environment=environment,
        working_directory=working_directory,
    )
    try:
        # The reduced environment can hide where this interpreter finds its packages.
        paths = [path for path in sys.path if os.path.isabs(path)]
        process.send({"type": "start", "sys_path": paths, "options": dict(options)})
    except BaseException:
        process.close(finished=False)
        raise
    return process
