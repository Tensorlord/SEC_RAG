"""The recording ``sec-rag`` launcher that stands in front of the client on the agent's search path.

It is installed by itself into its own virtual environment, so it imports the standard library
only. It copies stdin, stdout and stderr byte for byte between its caller and the client, returns
the client's exit code, and writes one record per call. It never reads the meaning of the
arguments or of the bytes.

``launcher.json`` in the root of its virtual environment names the command that runs the client;
the environment variable ``SEC_RAG_RECORD_DIR`` names the directory of the session's records.
Without either, or when no record can be written, the client does not run.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

SETTINGS_FILE = "launcher.json"
CLIENT_COMMAND_KEY = "client_command"
RECORD_DIRECTORY_VARIABLE = "SEC_RAG_RECORD_DIR"
RECORD_VERSION = 1
# The call could not be recorded or the client could not be started; no client command uses it.
NOT_RUN_EXIT = 125
_CHUNK_BYTES = 65536
# After the client has exited, how long to wait for a stdin that its caller never closes.
_OPEN_STDIN_GRACE_SECONDS = 0.2


def main() -> None:
    started_ns, started = time.time_ns(), time.perf_counter()
    try:
        settings = json.loads((Path(sys.prefix) / SETTINGS_FILE).read_text(encoding="utf-8"))
        command = [*settings[CLIENT_COMMAND_KEY], *sys.argv[1:]]
        # The name sorts in the order in which the calls started.
        record = _Record(
            Path(os.environ[RECORD_DIRECTORY_VARIABLE]) / f"{started_ns:020d}-{os.getpid()}.json",
            {
                "version": RECORD_VERSION,
                "argv": [_text(argument) for argument in sys.argv[1:]],
                "cwd": _text(os.getcwd()),
                "started_ns": started_ns,
                "finished": False,
                "stdin_base64": None,
            },
        )
        record.save()  # a call that is killed still leaves its record
    except (OSError, ValueError, KeyError, TypeError):
        _give_up("the call cannot be recorded")

    # A terminal (and, on Windows, the null device) is handed to the client instead of copied.
    interactive = sys.stdin is None or sys.stdin.isatty()
    try:
        client = subprocess.Popen(
            command,
            stdin=None if interactive else subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError:
        record.save_if_possible(
            finished=True,
            exit_code=NOT_RUN_EXIT,
            duration_seconds=time.perf_counter() - started,
        )
        _give_up("the client cannot be started")

    received = bytearray()
    copied: dict[int, bytearray] = {1: bytearray(), 2: bytearray()}

    def feed() -> None:
        writable = True
        while True:
            try:
                chunk = os.read(0, _CHUNK_BYTES)
            except OSError:
                break
            if not chunk:
                break
            received.extend(chunk)
            if writable:
                try:
                    _write_all(client.stdin.fileno(), chunk)
                except (OSError, ValueError):  # the client exited or closed its stdin
                    writable = False
        # Recorded before the client sees the end of its input and acts on the request, so a
        # call that is killed while it waits for the service keeps what it sent.
        record.save_if_possible(stdin_base64=_encoded(received))
        with contextlib.suppress(OSError):
            client.stdin.close()

    def pump(stream, descriptor: int) -> None:
        while chunk := os.read(stream.fileno(), _CHUNK_BYTES):
            copied[descriptor].extend(chunk)
            with contextlib.suppress(OSError):  # the caller stopped reading; keep recording
                _write_all(descriptor, chunk)

    feeder = None
    if not interactive:
        feeder = threading.Thread(target=feed, daemon=True)
        feeder.start()
    pumps = [
        threading.Thread(target=pump, args=(client.stdout, 1)),
        threading.Thread(target=pump, args=(client.stderr, 2)),
    ]
    for thread in pumps:
        thread.start()
    code = client.wait()
    for thread in pumps:
        thread.join()
    if feeder is not None:
        feeder.join(_OPEN_STDIN_GRACE_SECONDS)
    if code > 0x7FFFFFFF:  # a Windows status code such as 0xC0000142
        code -= 0x100000000
    record.save_if_possible(
        finished=True,
        exit_code=code,
        stdin_base64=None if interactive else _encoded(received),
        stdout_base64=_encoded(copied[1]),
        stderr_base64=_encoded(copied[2]),
        duration_seconds=time.perf_counter() - started,
    )
    # The feeder may still wait on a stdin that nobody closes; leave without joining it.
    os._exit(code)


class _Record:
    """The record file of one call; each save replaces the file as a whole."""

    def __init__(self, path: Path, content: dict) -> None:
        self._path, self._content = path, content
        self._lock = threading.Lock()

    def save(self, **changes) -> None:
        with self._lock:
            # A finished record is complete; a late save of the feeder must not undo it.
            if self._content["finished"]:
                return
            content = {**self._content, **changes}
            temporary = self._path.with_suffix(".tmp")
            temporary.write_text(json.dumps(content), encoding="ascii")
            os.replace(temporary, self._path)
            self._content = content

    def save_if_possible(self, **changes) -> None:
        """Save after the client has started: a failure must not change what the call does."""
        try:
            self.save(**changes)
        except OSError:
            sys.stderr.write("sec-rag launcher: the record of this call is incomplete\n")
            sys.stderr.flush()


def _text(value: str) -> str:
    """``value`` as valid Unicode; the client still gets the argument as the caller gave it."""
    return value.encode("utf-8", "replace").decode("utf-8")


def _write_all(descriptor: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(descriptor, view) :]


def _encoded(data: bytearray) -> str:
    return base64.b64encode(bytes(data)).decode("ascii")


def _give_up(reason: str):
    sys.stderr.write(f"sec-rag launcher: {reason}\n")
    raise SystemExit(NOT_RUN_EXIT)
