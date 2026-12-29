"""Stage events read from the local stack's logs and from the journal of a deployed service's host."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from sec_rag.pipeline.stage_events import stage_event_line
from sec_rag.pipeline_eval.journal import (
    JournalSource,
    SshResult,
    journal_command,
    journal_source,
    last_record_command,
    parse_journal,
    read_ssh_target,
)
from sec_rag.pipeline_eval.stage_event_records import LogFileSource, parse_event_line
from tests.pipeline_eval_service_support import deployment, deployment_document

FACTS = {"request_id": "5f0c9a1e2b3d4c5e6f708192a3b4c5d6", "status": "ok",
         "duration_seconds": 0.25}
FACTS_LINE = stage_event_line("facts_search_finished", FACTS)


# ---------------------------------------------------------------- one line


def test_a_line_that_is_exactly_one_event_is_read():
    event = parse_event_line(FACTS_LINE)

    assert event.name == "facts_search_finished"
    assert dict(event.fields) == {"event": "facts_search_finished", **FACTS}
    assert event.number("duration_seconds") == 0.25


@pytest.mark.parametrize(
    "line",
    [
        "INFO sec_rag started",
        '{"event":"facts_search_finished","request_id":null,"status":"ok"}',  # a field is missing
        '{"event":"facts_search_finished","request_id":null,"status":"ok","duration_seconds":1,'
        '"question":"x"}',
        # the field set before search events carried the request id: not read, never joined
        '{"event":"facts_search_finished","status":"ok","duration_seconds":1}',
        '{"event":"unknown_event","status":"ok"}',
        '{"status":"ok"}',
        "[1, 2]",
        "{not json",
    ],
    ids=["log text", "missing field", "extra field", "without request id", "unknown event",
         "no event", "array", "broken json"],
)
def test_any_other_line_is_not_an_event(line):
    assert parse_event_line(line) is None


# ---------------------------------------------------------------- log files


def test_a_log_source_reads_only_what_was_written_between_two_marks(tmp_path):
    service, worker = tmp_path / "service.log", tmp_path / "worker.log"
    service.write_text("log text\n" + FACTS_LINE + "\n", encoding="utf-8")
    worker.write_text("", encoding="utf-8")
    source = LogFileSource([service, worker])
    first = source.mark()
    with service.open("a", encoding="utf-8") as handle:
        handle.write(stage_event_line("facts_search_finished", FACTS | {"status": "no_match"}) + "\n")
        handle.write("other text\n")
    with worker.open("a", encoding="utf-8") as handle:
        handle.write(stage_event_line("companies_search_finished", FACTS) + "\n")
    second = source.mark()
    with service.open("a", encoding="utf-8") as handle:
        handle.write(FACTS_LINE + "\n")

    reading = source.events_between(first, second)

    assert reading.available
    assert sorted((e.name, e.fields["status"]) for e in reading.events) == [
        ("companies_search_finished", "ok"), ("facts_search_finished", "no_match")]
    assert source.events_between(source.mark(), source.mark()).events == ()


def test_a_line_half_written_at_a_mark_belongs_to_the_next_window_whole(tmp_path):
    log = tmp_path / "service.log"
    log.write_text(FACTS_LINE[:20], encoding="utf-8")  # the service is writing this line
    source = LogFileSource([log])
    first = source.mark()
    with log.open("a", encoding="utf-8") as handle:
        handle.write(FACTS_LINE[20:] + "\n")
    second = source.mark()

    assert source.events_between(first, second).events[0].number("duration_seconds") == 0.25
    assert source.events_between({log: 0}, first).events == ()


def test_a_log_source_reads_since_a_mark_up_to_the_last_complete_line(tmp_path):
    log = tmp_path / "service.log"
    log.write_text(FACTS_LINE + "\n", encoding="utf-8")
    source = LogFileSource([log])
    start = source.mark()
    with log.open("a", encoding="utf-8") as handle:
        handle.write(stage_event_line("companies_search_finished", FACTS) + "\n" + FACTS_LINE[:20])

    (event,) = source.events_since(start).events

    assert event.name == "companies_search_finished"


def test_a_log_source_tolerates_a_log_that_does_not_exist_yet(tmp_path):
    source = LogFileSource([tmp_path / "worker.log"])

    assert source.events_between(source.mark(), source.mark()).events == ()


# ---------------------------------------------------------------- the journal


CURSOR = "s=0f1e;i=2a;b=9c;m=3b;t=5d;x=7e"


def record(message: str, cursor: str = CURSOR) -> str:
    return json.dumps({"MESSAGE": message, "_SYSTEMD_UNIT": "example-http.service",
                       "__CURSOR": cursor, "__REALTIME_TIMESTAMP": "1800000010500000"})


class FakeSsh:
    def __init__(self, *results) -> None:
        self.results = list(results)
        self.commands: list[str] = []

    def run(self, command: str, timeout: float) -> SshResult:
        self.commands.append(command)
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


def test_the_journal_commands_select_by_cursor_and_name_no_time():
    units = ["example-http.service", "example-worker.service"]

    command = journal_command("journalctl", units, CURSOR)

    assert command == (
        "journalctl -u example-http.service -u example-worker.service "
        f"--after-cursor='{CURSOR}' -o json --output-fields=MESSAGE,_SYSTEMD_UNIT --no-pager")
    assert '"' not in command
    assert last_record_command("journalctl", units) == (
        "journalctl -u example-http.service -u example-worker.service -n 1 -o json "
        "--output-fields=_SYSTEMD_UNIT --no-pager")


def test_journal_records_become_events_and_every_other_line_is_ignored():
    output = "\n".join([record(FACTS_LINE), record("started"), "-- No entries --",
                        json.dumps({"MESSAGE": [104, 105]}), record(FACTS_LINE)])

    events = parse_journal(output)

    assert [e.name for e in events] == ["facts_search_finished"] * 2


@pytest.mark.parametrize(
    "line",
    [
        record(f"relay[1234]: {FACTS_LINE}"),
        f"2026-12-09T10:00:00+0000 host relay[1234]: {FACTS_LINE}",
        f"relay[1234]: {FACTS_LINE}",
    ],
    ids=["prefixed message of a record", "short-iso line", "prefix alone"],
)
def test_the_prefix_of_a_relaying_process_is_tolerated(line):
    (event,) = parse_journal(line)

    assert event.name == "facts_search_finished"
    assert event.fields["request_id"] == FACTS["request_id"]


@pytest.mark.parametrize(
    "line",
    [f"said relay[1234]: {FACTS_LINE} twice", "relay[1234]: started",
     "2026-12-09T10:00:00+0000 host systemd[1]: Started the service."],
    ids=["event inside other text", "other message", "line of the system"],
)
def test_a_prefixed_line_that_is_no_event_is_ignored(line):
    assert parse_journal(line) == ()


def journal_of_units(ssh, units=("example-http.service",)):
    return JournalSource(ssh, "journalctl", list(units), 30.0)


def up(cursor: str = CURSOR) -> SshResult:
    return SshResult(0, record("up", cursor))


def test_a_reading_is_what_the_journal_holds_after_the_cursor_of_the_mark():
    units = ["example-http.service", "example-worker.service"]
    ssh = FakeSsh(up(), up(), up("s=1;i=1"), SshResult(0, record(FACTS_LINE)), up("s=1;i=2"),
                  SshResult(0, ""))
    source = journal_of_units(ssh, units)

    first = source.events_since(source.mark())
    second = source.events_since(source.mark())

    assert first.available and len(first.events) == 1
    assert second.available and second.events == ()
    # One check of each unit, then a mark and a read for each block.
    assert len(ssh.commands) == 6
    assert "--after-cursor='s=1;i=1'" in ssh.commands[3]
    assert "--after-cursor='s=1;i=2'" in ssh.commands[5]
    assert not any("--since" in command or "--until" in command for command in ssh.commands)


@pytest.mark.parametrize(
    ("results", "warning"),
    [
        ([SshResult(0, "")], "holds no record of example-http.service"),
        ([SshResult(0, "", "Hint: not seeing messages of other users\n")],
         "not seeing messages of other users"),
        ([OSError()], "could not be reached over SSH"),
        ([TimeoutError()], "did not answer in time"),
        ([SshResult(255, "", "a warning\nPermission denied (publickey).\n\n")],
         "failed (exit 255): Permission denied (publickey)."),
        ([SshResult(1, "")], "failed (exit 1)"),
        ([up(), up("s=1'; reboot")], "gave no cursor"),
    ],
    ids=["unit unknown or unreadable", "no permission", "ssh down", "timeout",
         "exit status and error line", "exit status alone", "cursor of another shape"],
)
def test_a_journal_that_cannot_be_read_is_unavailable_with_a_warning(results, warning):
    ssh = FakeSsh(*results)
    source = journal_of_units(ssh)

    reading = source.events_since(source.mark())
    again = source.events_since(source.mark())

    assert not reading.available
    assert reading.events == ()
    assert warning in reading.warning
    assert not again.available
    assert len(ssh.commands) == len(results)  # no further call once it failed


def test_a_long_error_line_is_shortened():
    source = journal_of_units(FakeSsh(SshResult(255, "", "x" * 10_000)))

    reading = source.events_since(source.mark())

    assert len(reading.warning) < 500


def test_a_read_that_fails_after_a_good_mark_ends_the_readings():
    source = journal_of_units(FakeSsh(up(), up(), SshResult(255, "")))

    reading = source.events_since(source.mark())

    assert not reading.available
    assert source.mark() is None
    assert not source.events_since(None).available


# ---------------------------------------------------------------- the SSH target

HOST_KEY_LINE = "host.example.invalid ssh-ed25519 AAAA\n"


def target_files(directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "key").write_text("not a real key\n", encoding="ascii")
    (directory / "known-hosts").write_text(HOST_KEY_LINE, encoding="ascii")


def journal_of(directory, **changes):
    journal = deployment_document(directory)["journal"] | changes
    return deployment(directory, journal=journal).journal


def fake_ssh_program(monkeypatch, *, exit_code=0, stderr="") -> list[dict]:
    """``ssh`` replaced by a recorder; each call keeps its arguments and what the known-hosts
    file of its working directory held."""
    calls: list[dict] = []

    def run(argv, *, cwd, **_):
        hosts = Path(cwd) / "known_hosts"
        calls.append({"argv": argv, "cwd": Path(cwd),
                      "known_hosts": hosts.read_text(encoding="ascii")})
        return subprocess.CompletedProcess(argv, exit_code, stdout=record("up"), stderr=stderr)

    monkeypatch.setattr(subprocess, "run", run)
    return calls


def test_the_connection_takes_the_target_and_only_the_pinned_host_key(tmp_path, monkeypatch):
    directory = tmp_path / "with space"
    target_files(directory)
    calls = fake_ssh_program(monkeypatch)

    source = journal_source(journal_of(directory, command="sudo -n journalctl"))
    reading = source.events_since(source.mark())

    assert reading.available
    argv = calls[0]["argv"]
    assert argv[0] == "ssh"
    assert argv[argv.index("-F") + 1] == "none"
    for option in ("StrictHostKeyChecking=yes", "GlobalKnownHostsFile=none", "BatchMode=yes",
                   "ForwardAgent=no", "UpdateHostKeys=no", "UserKnownHostsFile=known_hosts"):
        assert argv[argv.index(option) - 1] == "-o"
    assert argv[argv.index("-p") + 1] == "22"
    assert argv[argv.index("-l") + 1] == "evaluator"
    assert argv[argv.index("-i") + 1] == (directory / "key").as_posix()
    assert argv[-3:-1] == ["--", "host.example.invalid"]
    assert argv[-1].startswith("sudo -n journalctl -u example-http.service ")
    # One ssh build rejects quotes in the list and each splits an unquoted value at spaces, so
    # no option holds a quote or a path.
    assert not any('"' in argument for argument in argv[:-1])
    assert calls[0]["known_hosts"] == HOST_KEY_LINE
    assert not calls[0]["cwd"].exists()  # the copy is removed after the call


def test_the_warning_of_a_failed_connection_names_no_value_of_the_target(tmp_path, monkeypatch):
    target_files(tmp_path)
    key = (tmp_path / "key").as_posix()
    fake_ssh_program(
        monkeypatch, exit_code=255,
        stderr=f"evaluator@host.example.invalid: Permission denied for {key} (publickey).\n")

    source = journal_source(journal_of(tmp_path))
    reading = source.events_since(source.mark())

    assert not reading.available
    assert "(exit 255)" in reading.warning
    assert "Permission denied" in reading.warning
    for value in ("evaluator", "host.example.invalid", key):
        assert value not in reading.warning


@pytest.mark.parametrize(
    ("line", "shown"),
    [
        ("banner exchange: Connection to 192.0.2.7 port 22: refused",
         "banner exchange: Connection to <address> port 22: refused"),
        ("Connection closed by 2001:db8::7 port 22", "Connection closed by <address> port 22"),
        ("kex_exchange_identification: read: Connection reset by fe80::7%12 port 22",
         "kex_exchange_identification: read: Connection reset by <address> port 22"),
        ("ssh: connect to address 192.0.2.7:22: timed out",
         "ssh: connect to address <address>:22: timed out"),
        ("Offending key for [2001:db8::7]:22.", "Offending key for [<address>]:22."),
        ("Connection closed by authenticating user evaluator 192.0.2.7 port 22",
         "Connection closed by authenticating user <user> <address> port 22"),
    ],
    ids=["IPv4", "IPv6", "IPv6 with a zone", "IPv4 with a port", "bracketed IPv6",
         "the account on its own"],
)
def test_the_warning_names_no_address_the_host_resolved_to(tmp_path, monkeypatch, line, shown):
    target_files(tmp_path)
    fake_ssh_program(monkeypatch, exit_code=255, stderr=line + "\n")

    source = journal_source(journal_of(tmp_path))
    reading = source.events_since(source.mark())

    assert reading.warning.endswith(f"(exit 255): {shown}")


def test_files_of_the_target_named_under_the_home_directory_are_found(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))  # POSIX
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Windows
    target_files(tmp_path)
    ssh = deployment_document(tmp_path)["journal"]["ssh"] | {
        "identity_file": "~/key", "known_hosts_file": "~/known-hosts"}

    target = read_ssh_target(ssh)

    assert target.identity_file == tmp_path / "key"
    assert target.known_hosts_file == tmp_path / "known-hosts"


@pytest.mark.parametrize(
    ("change", "field"),
    [
        (None, "journal.ssh"),
        ({"host": "-oProxyCommand=private-value"}, "journal.ssh.host"),
        ({"user": "private value"}, "journal.ssh.user"),
        ({"port": 0}, "journal.ssh.port"),
        ({"identity_file": "private-value-relative"}, "journal.ssh.identity_file"),
        ({"known_hosts_file": "/private-value/absent"}, "journal.ssh.known_hosts_file"),
        ({"surprise": 1}, "journal.ssh.surprise"),
    ],
    ids=["no target", "host that is an option", "user with a space", "no port",
         "relative key file", "absent known-hosts file", "unknown key"],
)
def test_a_target_that_cannot_be_used_makes_the_journal_unavailable(tmp_path, monkeypatch,
                                                                    change, field):
    target_files(tmp_path)
    calls = fake_ssh_program(monkeypatch)
    ssh = None if change is None else deployment_document(tmp_path)["journal"]["ssh"] | change

    source = journal_source(journal_of(tmp_path, ssh=ssh))
    reading = source.events_since(source.mark())

    assert not reading.available
    assert reading.events == ()
    assert field in reading.warning
    assert "private" not in reading.warning
    assert calls == []


def test_the_journal_source_reads_the_units_of_the_deployment_file(tmp_path):
    journal = journal_of(tmp_path, units=["other.service"])
    ssh = FakeSsh(up(), up(), SshResult(0, ""))

    source = journal_source(journal, ssh=ssh)
    reading = source.events_since(source.mark())

    assert reading.available
    assert all("-u other.service" in command for command in ssh.commands)
