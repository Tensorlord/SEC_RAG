"""The recording ``sec-rag`` launcher and the reader of its records (Windows only).

The launcher runs as installed: from a virtual environment of its own, built here without pip,
with the environment of a session. It stands in front of a stub client, and once in front of the
checkout's client with a stub service on the loopback port.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import venv
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from pathlib import Path

import pytest

from sec_rag.agent_eval.command_recorder import (
    RecorderError,
    configure_launcher,
    read_command_records,
    recorded_calls,
    write_launcher_project,
)
from sec_rag.agent_eval.session_environment import (
    ClaudeCredential,
    InstalledClient,
    ServiceAccess,
    session_environment,
)
from sec_rag.agent_eval.trace import (
    REQUEST_SUBCOMMANDS,
    InitReport,
    JsonRequest,
    RawRequest,
    SessionInfo,
    Trace,
    Turn,
    UserMessage,
    trace_from_json,
    trace_to_json,
)

pytestmark = pytest.mark.skipif(os.name != "nt", reason="the agents run on native Windows")

REPOSITORY = Path(__file__).resolve().parents[2]
PLUGIN = REPOSITORY / "plugins" / "sec-rag"
SEARCH = ["filings", "search", "--output", "json", "--request-json", "-"]
POLISH = '{"company": "Zażółć gęślą jaźń", "period": "FY2024"}'
ENVELOPE = {"version": 1, "status": "ok", "body": {"name": "Łódź"}, "error_class": None}
# One turn, which began when nothing was recorded.
ONE_TURN = (frozenset(),)

# Notes what it received, then answers with the bytes and the exit code the test chose.
STUB_CLIENT = """
import json, os, sys, time
arguments = sys.argv[1:]
data = b"" if arguments == ["--version"] else sys.stdin.buffer.read()
with open(os.environ["STUB_LOG"], "a", encoding="ascii") as log:
    log.write(json.dumps({"arguments": arguments, "stdin": data.hex()}) + "\\n")
if os.environ.get("STUB_HANG"):
    time.sleep(60)
sys.stdout.buffer.write(bytes.fromhex(os.environ.get("STUB_STDOUT", "")))
sys.stderr.buffer.write("błąd\\r\\n".encode())
sys.exit(int(os.environ.get("STUB_EXIT", "0")))
"""


def launcher_environment(directory: Path, client_command: list[str]) -> Path:
    """A virtual environment with the launcher in it, as the pip installation lays it out."""
    environment = directory / "launcher"
    venv.EnvBuilder(with_pip=False).create(environment)
    write_launcher_project(directory / "project")
    shutil.copytree(
        directory / "project" / "sec_rag_launcher",
        environment / "Lib" / "site-packages" / "sec_rag_launcher",
    )
    configure_launcher(environment, client_command)
    return environment


def command_line(environment: Path, arguments: list[str]) -> list[str]:
    # What the console script `sec-rag` does.
    return [str(environment / "Scripts" / "python.exe"), "-c",
            "from sec_rag_launcher import main; main()", *arguments]


@pytest.fixture(scope="module")
def stub_launcher(tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("stub")
    (directory / "client.py").write_text(STUB_CLIENT, encoding="utf-8")
    return launcher_environment(
        directory, [sys.executable, "-I", str(directory / "client.py")]
    )


def start_session(tmp_path: Path, environment: Path, service: ServiceAccess | None = None):
    return session_environment(
        ClaudeCredential("token"),
        client=InstalledClient(environment / "Scripts", "0"),
        plugin_directory=PLUGIN,
        service=service,
        parent_directory=tmp_path / "sessions",
    )


@pytest.fixture
def session(tmp_path, stub_launcher):
    with start_session(tmp_path, stub_launcher) as session:
        yield session


class Stub:
    def __init__(self, environment: Path, session, log: Path) -> None:
        self.environment, self.session, self.log = environment, session, log

    def variables(self, output: bytes = b"", exit_code: int = 0, **more) -> dict[str, str]:
        return self.session.variables | {
            "STUB_LOG": str(self.log), "STUB_STDOUT": output.hex(),
            "STUB_EXIT": str(exit_code),
        } | more

    def call(self, arguments, stdin: bytes = b"", **answer) -> subprocess.CompletedProcess:
        return subprocess.run(
            command_line(self.environment, arguments), input=stdin, capture_output=True,
            env=self.variables(**answer), cwd=self.session.working_directory, timeout=60,
        )

    def received(self) -> list[tuple[list[str], bytes]]:
        if not self.log.exists():
            return []
        lines = self.log.read_text(encoding="ascii").splitlines()
        return [(item["arguments"], bytes.fromhex(item["stdin"]))
                for item in map(json.loads, lines)]


@pytest.fixture
def stub(stub_launcher, session, tmp_path) -> Stub:
    return Stub(stub_launcher, session, tmp_path / "received.jsonl")


def records(session):
    return read_command_records(session.records_directory, ONE_TURN)


# ---------------------------------------------------------------------- the launcher


def test_a_call_passes_through_unchanged_and_is_recorded(stub, session):
    request = b"\xef\xbb\xbf" + POLISH.encode() + b"\r\n"
    output = json.dumps(ENVELOPE, ensure_ascii=False).encode() + b"\n"
    started = datetime.now(UTC)

    result = stub.call(SEARCH, request, output=output, exit_code=6)

    assert (result.returncode, result.stdout) == (6, output)
    assert result.stderr == "błąd\r\n".encode()
    assert stub.received() == [(SEARCH, request)]
    (record,) = records(session)
    assert record.turn == 1
    assert record.arguments == tuple(SEARCH)
    assert record.subcommand == "filings search"
    assert record.request == JsonRequest(value=json.loads(POLISH))
    assert (record.exit_code, record.envelope) == (6, ENVELOPE)
    assert started - timedelta(seconds=1) <= record.started_at <= datetime.now(UTC)
    assert 0 < record.wall_time_seconds < 60


def test_every_call_has_its_own_record_in_the_order_of_the_calls(stub, session):
    stub.call(["--version"], output=b"sec-rag-client 1.0\n")
    stub.call(SEARCH, b'{"n": 1}')
    stub.call(SEARCH, b'{"n": 2}')
    assert [(r.subcommand, r.request and r.request.value, r.envelope) for r in records(session)] == [
        ("--version", None, None),
        ("filings search", {"n": 1}, None),
        ("filings search", {"n": 2}, None),
    ]


@pytest.mark.parametrize(
    "request_bytes",
    [
        b'{"company": "AAPL",}',
        b"za???? g???l??\r\n",
        b"\xff\xfe\x00binary",
        POLISH.encode("cp1250"),
        b" " + b"x" * 200_000,
    ],
    ids=["trailing comma", "mangled by a pipe", "not UTF-8", "another code page", "large"],
)
def test_a_request_that_is_not_json_is_kept_byte_for_byte(stub, session, request_bytes):
    stub.call(SEARCH, request_bytes, exit_code=2)
    (record,) = records(session)
    assert record.request == RawRequest(data=request_bytes)
    assert stub.received()[0][1] == request_bytes


def test_arguments_with_spaces_and_polish_letters_are_passed_and_recorded(stub, session):
    arguments = ["companies", "szukaj", "Zażółć gęślą", 'a "quoted" word', ""]
    stub.call(arguments, exit_code=2)
    assert stub.received()[0][0] == arguments
    assert records(session)[0].arguments == tuple(arguments)


def test_an_argument_that_is_not_valid_unicode_reaches_the_client_and_stays_readable(
    stub, session
):
    stub.call(["doctor", "a\udcffb"])
    assert stub.received()[0][0] == ["doctor", "a\udcffb"]
    assert records(session)[0].arguments == ("doctor", "a?b")


def test_a_call_returns_while_its_stdin_stays_open(stub, session):
    process = subprocess.Popen(
        command_line(stub.environment, ["--version"]), stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=stub.variables(),
    )
    try:
        assert process.wait(timeout=60) == 0
    finally:
        process.kill()
        process.communicate()
    assert records(session)[0].exit_code == 0


def test_a_killed_call_leaves_a_record_with_what_it_sent(stub, session):
    process = subprocess.Popen(
        command_line(stub.environment, SEARCH), stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env=stub.variables(STUB_HANG="1"),
    )
    try:
        process.stdin.write(b'{"company": "AAPL"}')
        process.stdin.close()
        deadline = time.monotonic() + 60
        while not (stub.log.exists() and stub.log.read_text("ascii").endswith("\n")):
            assert time.monotonic() < deadline and process.poll() is None
            time.sleep(0.05)
    finally:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
        process.wait(30)
    (record,) = records(session)
    assert record.subcommand == "filings search"
    assert record.request == JsonRequest(value={"company": "AAPL"})
    assert (record.exit_code, record.envelope, record.wall_time_seconds) == (None, None, None)


@pytest.mark.parametrize("directory", [None, "missing"])
def test_a_call_that_cannot_be_recorded_does_not_run_the_client(stub, tmp_path, directory):
    variables = stub.variables()
    if directory is None:
        del variables["SEC_RAG_RECORD_DIR"]
    else:
        variables["SEC_RAG_RECORD_DIR"] = str(tmp_path / directory)
    result = subprocess.run(
        command_line(stub.environment, SEARCH), input=b"{}", capture_output=True,
        env=variables, timeout=60,
    )
    assert (result.returncode, result.stdout) == (125, b"")
    assert b"cannot be recorded" in result.stderr
    assert stub.received() == []


def test_a_client_that_cannot_be_started_is_recorded_as_a_failed_call(tmp_path):
    environment = launcher_environment(tmp_path, [str(tmp_path / "no-client.exe")])
    with start_session(tmp_path, environment) as session:
        result = call_client(environment, session, SEARCH, b"{}")
        (record,) = records(session)
    assert result.returncode == 125
    assert b"cannot be started" in result.stderr
    assert (record.subcommand, record.exit_code, record.envelope) == ("filings search", 125, None)


# ---------------------------------------------------------------------- with the real client


class StubService(BaseHTTPRequestHandler):
    seen: list[tuple[str, str, bytes]] = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.seen.append((self.path, self.headers["Authorization"], body))
        answer = json.dumps(ENVELOPE, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def client_launcher(tmp_path_factory) -> Path:
    """The launcher in front of the checkout's client."""
    directory = tmp_path_factory.mktemp("real")
    shim = directory / "client.py"
    shim.write_text(
        f"import sys\nsys.path.insert(0, {str(REPOSITORY / 'client' / 'src')!r})\n"
        "from sec_rag_client.commands import main\nsys.exit(main())\n",
        encoding="utf-8",
    )
    return launcher_environment(directory, [sys.executable, "-I", "-B", str(shim)])


def call_client(environment: Path, session, arguments, stdin: bytes):
    return subprocess.run(
        command_line(environment, arguments), input=stdin, capture_output=True,
        env=session.variables, cwd=session.working_directory, timeout=60,
    )


def test_the_client_reaches_the_service_of_the_session(tmp_path, client_launcher):
    server = ThreadingHTTPServer(("127.0.0.1", 0), StubService)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    StubService.seen.clear()
    service = ServiceAccess(f"http://127.0.0.1:{server.server_port}", "caller-token-of-session")
    try:
        with start_session(tmp_path, client_launcher, service) as session:
            arguments = ["companies", "search", "--output", "json", "--request-json", "-"]
            request = '{"query": "Łódź"}'.encode()
            result = call_client(client_launcher, session, arguments, request)
            (record,) = records(session)
    finally:
        server.shutdown()
        server.server_close()
    assert result.returncode == 0, result.stderr
    assert StubService.seen == [
        ("/v2/companies/search", "Bearer caller-token-of-session", request)
    ]
    assert json.loads(result.stdout) == ENVELOPE
    assert (record.subcommand, record.exit_code, record.envelope) == (
        "companies search", 0, ENVELOPE,
    )


def test_without_a_service_the_client_reports_a_configuration_error(tmp_path, client_launcher):
    with start_session(tmp_path, client_launcher) as session:
        result = call_client(client_launcher, session, SEARCH, b"{}")
        (record,) = records(session)
    assert result.returncode == 3
    assert record.envelope["error_class"] == "configuration_error"


# ---------------------------------------------------------------------- the reader


START = datetime(2026, 11, 29, 12, 0, 0, tzinfo=UTC)


def write_record(
    directory: Path, after_seconds: float = 1.0, process: int = 1, **changes
) -> None:
    """One finished record in the launcher's format."""
    started = START + timedelta(seconds=after_seconds)
    started_ns = int(started.timestamp()) * 1_000_000_000 + started.microsecond * 1000
    record = {
        "version": 1,
        "argv": SEARCH,
        "cwd": "C:\\work",
        "started_ns": started_ns,
        "finished": True,
        "stdin_base64": encoded(b'{"company": "AAPL"}'),
        "exit_code": 0,
        "stdout_base64": encoded(json.dumps(ENVELOPE).encode()),
        "stderr_base64": encoded(b""),
        "duration_seconds": 0.25,
    } | changes
    path = directory / f"{record['started_ns']:020d}-{process}.json"
    path.write_text(json.dumps(record), encoding="ascii")


def encoded(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def read_one(directory: Path, **changes):
    write_record(directory, **changes)
    (record,) = read_command_records(directory, ONE_TURN)
    return record


def test_a_record_becomes_a_command_record(tmp_path):
    record = read_one(tmp_path, after_seconds=1.5)
    assert record.started_at == START + timedelta(seconds=1.5)
    assert record.wall_time_seconds == 0.25
    assert record.request == JsonRequest(value={"company": "AAPL"})
    assert record.envelope == ENVELOPE


def test_a_call_belongs_to_the_last_turn_that_began_before_it_was_recorded(tmp_path):
    turn_starts = []
    seconds = count(1)
    for calls_of_the_turn in (2, 1, 0, 1):
        turn_starts.append(recorded_calls(tmp_path))
        for _ in range(calls_of_the_turn):
            write_record(tmp_path, after_seconds=next(seconds))
    found = read_command_records(tmp_path, turn_starts)
    assert [r.turn for r in found] == [1, 1, 2, 4]


def test_calls_of_different_turns_may_read_the_same_or_an_earlier_time(tmp_path):
    turn_starts = []
    for process, after_seconds in enumerate((10, 10, 5), start=1):
        turn_starts.append(recorded_calls(tmp_path))
        write_record(tmp_path, after_seconds=after_seconds, process=process)
    found = read_command_records(tmp_path, turn_starts)
    # In the order of the times the launcher read, each with the turn that made it.
    assert [((r.started_at - START).total_seconds(), r.turn) for r in found] == [
        (5, 3), (10, 1), (10, 2),
    ]


def test_a_call_that_finishes_in_a_later_turn_stays_in_its_turn(tmp_path):
    first = recorded_calls(tmp_path)
    write_record(tmp_path, finished=False, exit_code=None, stdout_base64=None,
                 stderr_base64=None, duration_seconds=None)
    second = recorded_calls(tmp_path)
    write_record(tmp_path)  # the same record, saved again when the call has finished
    (record,) = read_command_records(tmp_path, [first, second])
    assert (record.turn, record.exit_code) == (1, 0)


def test_no_records_give_no_command_records(tmp_path):
    (tmp_path / "00000000000000000001-1.tmp").write_text("{", encoding="ascii")
    assert recorded_calls(tmp_path) == frozenset()
    assert read_command_records(tmp_path, ONE_TURN) == ()


def test_a_command_of_a_session_without_a_turn_is_a_fault(tmp_path):
    write_record(tmp_path)
    with pytest.raises(RecorderError, match="before the first turn"):
        read_command_records(tmp_path, [])


def test_a_command_recorded_before_the_first_turn_began_is_a_fault(tmp_path):
    write_record(tmp_path)
    first = recorded_calls(tmp_path)
    with pytest.raises(RecorderError, match="before the first turn"):
        read_command_records(tmp_path, [first])


@pytest.mark.parametrize(
    "changes",
    [
        {"version": 2},
        {"argv": "filings search"},
        {"exit_code": None},
        {"duration_seconds": None},
        {"stdin_base64": "not base64!"},
        {"surprise": 1},
    ],
    ids=["version", "arguments", "no exit code", "no duration", "encoding", "unknown field"],
)
def test_a_record_that_cannot_be_read_is_a_fault(tmp_path, changes):
    write_record(tmp_path, **changes)
    with pytest.raises(RecorderError, match="command record"):
        read_command_records(tmp_path, ONE_TURN)


def test_a_missing_record_directory_is_a_fault(tmp_path):
    with pytest.raises(RecorderError, match="record directory"):
        recorded_calls(tmp_path / "missing")
    with pytest.raises(RecorderError, match="record directory"):
        read_command_records(tmp_path / "missing", ONE_TURN)


@pytest.mark.parametrize("command", REQUEST_SUBCOMMANDS)
def test_each_request_command_is_named(tmp_path, command):
    argv = [*command.split(), "--output", "json", "--request-json", "-"]
    assert read_one(tmp_path, argv=argv).subcommand == command


@pytest.mark.parametrize(
    ("argv", "subcommand"),
    [
        (["--version"], "--version"),
        (["--vers"], "--version"),
        (["--help"], "--help"),
        (["-h"], "--help"),
        (["filings", "search", "--help"], "--help"),
        (["filings", "-h"], "--help"),
        (["filings", "search", "--he"], "--help"),
        (["schema"], "schema"),
        (["schema", "filings", "search"], "schema"),
        (["doctor"], "doctor"),
        (["setup", "--base-url", "http://127.0.0.1:1"], "setup"),
        (["install-skill"], "install-skill"),
        # A wrong option does not change which command was called.
        (["filings", "search", "--company", "AAPL"], "filings search"),
        ([], None),
        (["filings"], None),
        (["filings", "delete"], None),
        (["search", "filings"], None),
        (["filings search"], None),  # one argument with a space names no command
        (["--output", "json", "filings", "search"], None),
    ],
)
def test_the_subcommand_follows_the_command_line_of_the_client(tmp_path, argv, subcommand):
    assert read_one(tmp_path, argv=argv).subcommand == subcommand


@pytest.mark.parametrize(
    ("data", "request_read"),
    [
        (None, None),
        (b"", None),
        (b'["AAPL"]', JsonRequest(value=["AAPL"])),
        (b"\xef\xbb\xbf{}", JsonRequest(value={})),
        (b'{"n": NaN}', RawRequest(data=b'{"n": NaN}')),
        (b'{"n": 1e999}', RawRequest(data=b'{"n": 1e999}')),
        (b'"\\ud800"', RawRequest(data=b'"\\ud800"')),
        (b"[" * 5000 + b"]" * 5000, RawRequest(data=b"[" * 5000 + b"]" * 5000)),
    ],
    ids=["terminal", "empty", "array", "byte order mark", "NaN", "infinite", "lone surrogate",
         "too deep"],
)
def test_what_was_sent_on_stdin(tmp_path, data, request_read):
    sent = None if data is None else encoded(data)
    assert read_one(tmp_path, stdin_base64=sent).request == request_read


@pytest.mark.parametrize(
    "output",
    [
        b"",
        b"sec-rag-client 0.2.0\n",
        b'{"version": 1, "commands": {}}',
        json.dumps(ENVELOPE | {"version": 2}).encode(),
        json.dumps(ENVELOPE | {"version": True}).encode(),
        json.dumps(ENVELOPE | {"status": 1}).encode(),
        json.dumps(ENVELOPE | {"body": []}).encode(),
        json.dumps({k: v for k, v in ENVELOPE.items() if k != "error_class"}).encode(),
        json.dumps(ENVELOPE | {"error_class": 1}).encode(),
        json.dumps(ENVELOPE).encode() * 2,
    ],
    ids=["nothing", "text", "another document", "version", "boolean version", "status", "body",
         "no error class", "error class", "two"],
)
def test_output_that_is_not_one_envelope_gives_none(tmp_path, output):
    assert read_one(tmp_path, stdout_base64=encoded(output)).envelope is None


def test_the_records_go_into_a_trace_and_back(tmp_path):
    write_record(tmp_path, after_seconds=1, argv=["doctor"])
    write_record(tmp_path, after_seconds=2, stdin_base64=encoded(b"\xff"))
    write_record(tmp_path, after_seconds=3, finished=False, exit_code=None,
                 stdout_base64=None, stderr_base64=None, duration_seconds=None)
    commands = read_command_records(tmp_path, ONE_TURN)
    trace = Trace(
        session=SessionInfo(
            run_id="run", case_id="case", layer="behaviour", agent="agent", adapter="claude",
            model="model", run_index=1, started_at=START, ended_at=START,
        ),
        init=InitReport(plugins=(), skills=(), mcp_servers=(), tools=(), auth_source=None),
        turns=(Turn(user=UserMessage(source="prompt", text="?"), events=(), end=None,
                    usage=None, cost_estimate_usd=None),),
        commands=commands,
    )
    assert trace_from_json(trace_to_json(trace, {})) == trace
