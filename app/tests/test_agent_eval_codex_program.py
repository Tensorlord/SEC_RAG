"""Running the Codex program: finding it, its processes, hooks, telemetry and session files."""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import textwrap
import time
import urllib.request

import pytest

from sec_rag.agent_eval.agents.codex import InstalledCodex, hook_script
from sec_rag.agent_eval.agents.codex.events import skill_lines
from sec_rag.agent_eval.agents.codex.hooks import HOOKS_DIRECTORY, HookLog
from sec_rag.agent_eval.agents.codex.process import ListedSkill, find_codex_executable
from sec_rag.agent_eval.agents.codex.rollout import read_rollout, usage_between
from sec_rag.agent_eval.agents.codex.telemetry import TelemetryCollector
from sec_rag.agent_eval.agents.session_types import HarnessFault
from sec_rag.agent_eval.trace import TokenUsage

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="the evaluation runs on Windows")

# --------------------------------------------------------------------- finding the program

NATIVE = "@openai/codex-win32-x64/vendor/x86_64-pc-windows-msvc/bin/codex.exe"


def make_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def test_the_program_on_the_search_path_is_used(tmp_path):
    program = make_file(tmp_path / "bin" / "codex.exe")

    assert find_codex_executable(str(tmp_path / "bin")).samefile(program)


@pytest.mark.parametrize(
    "layout", ["node_modules/@openai/codex/node_modules", "node_modules"]
)
def test_the_program_behind_the_command_file_of_npm_is_found(tmp_path, layout):
    make_file(tmp_path / "npm" / "codex.cmd")
    program = make_file(tmp_path / "npm" / layout / NATIVE)

    assert find_codex_executable(str(tmp_path / "npm")) == program


@pytest.mark.parametrize("files", [[], ["codex.cmd"]], ids=["nothing", "a command file alone"])
def test_a_missing_program_is_a_harness_fault(tmp_path, files):
    for name in files:
        make_file(tmp_path / name)

    with pytest.raises(HarnessFault, match="was not found"):
        find_codex_executable(str(tmp_path))


# --------------------------------------------------------------------- its processes

# A stand-in for codex.exe that speaks the two protocols the harness uses.
STAND_IN = textwrap.dedent(
    """
    import json, os, subprocess, sys

    mode = sys.argv[1]
    arguments = sys.argv[2:]
    if arguments[0] == "app-server":
        for line in sys.stdin:
            message = json.loads(line)
            method = message["method"]
            if method == "initialized":
                continue
            if mode == "broken":
                print("not a message", flush=True)
                continue
            print(json.dumps({"method": "notice", "params": {}}), flush=True)
            if method == "skills/list":
                result = {"data": [{"cwd": message["params"]["cwds"][0], "skills": [
                    {"name": "sec-rag", "path": "C:/s/SKILL.md", "enabled": True},
                    {"name": " ".join(arguments[1:]), "path": os.getcwd(), "enabled": False},
                ]}]}
            elif method == "mcpServerStatus/list":
                result = {"data": [{"name": "files"}]}
            else:
                result = {}
            print(json.dumps({"id": message["id"], "result": result}), flush=True)
    elif mode == "orphan":
        subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(60)"])
        print("started", flush=True)
    else:
        received = sys.stdin.buffer.read().decode("utf-8")
        report = {"arguments": arguments, "message": received, "directory": os.getcwd(),
                  "names": sorted(os.environ)}
        print(json.dumps(report), flush=True)
        print("a warning", file=sys.stderr)
        raise SystemExit(3)
    """
)


def stand_in(tmp_path, mode="working"):
    script = tmp_path / "stand_in.py"
    script.write_text(STAND_IN, encoding="utf-8")
    return InstalledCodex([sys.executable, "-I", str(script), mode])


def environment():
    return {"SystemRoot": os.environ["SYSTEMROOT"], "ONLY_THIS": "1"}


def lines_until_end(process, seconds=60):
    lines = []
    deadline = time.monotonic() + seconds
    while not process.output_ended and time.monotonic() < deadline:
        line = process.read_line(0.2)
        if line is not None:
            lines.append(line.text)
    return lines


def test_a_session_process_gets_the_message_and_exactly_the_given_environment(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "a-key-of-the-user")
    codex = stand_in(tmp_path)
    log = tmp_path / "stderr.log"

    process = codex.start(
        ["exec", "--json", "-"], tmp_path, environment(), "Zażółć\nsecond line", log
    )
    try:
        lines = lines_until_end(process)
        deadline = time.monotonic() + 30
        while process.exit_code() is None and time.monotonic() < deadline:
            process.read_line(0.1)
        code = process.exit_code()
    finally:
        process.close()
        process.close()

    (report,) = [json.loads(line) for line in lines]
    assert report["arguments"] == ["exec", "--json", "-"]
    assert report["message"] == "Zażółć\nsecond line"
    assert os.path.samefile(report["directory"], tmp_path)
    assert set(report["names"]) == {"SYSTEMROOT", "ONLY_THIS"}
    assert code == 3
    assert "a warning" in log.read_text(encoding="utf-8")


def test_closing_a_process_ends_what_it_left_behind(tmp_path):
    process = stand_in(tmp_path, "orphan").start(
        ["exec", "-"], tmp_path, environment(), "go", tmp_path / "stderr.log"
    )
    try:
        deadline = time.monotonic() + 30
        first = None
        while first is None and time.monotonic() < deadline:
            first = process.read_line(0.2)
        while process.exit_code() is None and time.monotonic() < deadline:
            time.sleep(0.1)
        # The process has ended; what it started still holds its output open.
        assert (first.text, process.exit_code()) == ("started", 0)
        assert process.read_line(0.5) is None and not process.output_ended
    finally:
        process.close()

    assert process.read_line(0) is None and process.output_ended


def test_the_loadout_is_asked_of_the_program(tmp_path):
    codex = stand_in(tmp_path)

    loadout = codex.loadout(["-c", "key=1"], tmp_path, environment())

    assert loadout.mcp_servers == ("files",)
    assert loadout.skills[0] == ListedSkill("sec-rag", "C:/s/SKILL.md", True)
    # The inspection runs with the session's options, in its working directory.
    assert loadout.skills[1].name == "-c key=1"
    assert os.path.samefile(loadout.skills[1].path, tmp_path)


def test_a_program_that_answers_wrongly_is_a_harness_fault(tmp_path):
    with pytest.raises(HarnessFault, match="unknown form"):
        stand_in(tmp_path, "broken").loadout([], tmp_path, environment())


def test_a_program_that_cannot_start_is_a_harness_fault(tmp_path):
    codex = InstalledCodex([str(tmp_path / "absent.exe")])

    with pytest.raises(HarnessFault, match="could not be started"):
        codex.loadout([], tmp_path, environment())
    with pytest.raises(HarnessFault, match="could not be started"):
        codex.start(["exec"], tmp_path, environment(), "go", tmp_path / "stderr.log")


# --------------------------------------------------------------------- hooks


def event(name, tool, call="call-1"):
    return {
        "hook_event_name": name, "tool_name": tool, "tool_use_id": call, "tool_input": {},
    }


# Hook events of one test happen one after another, faster than the clock of Windows ticks.
_RECORD_TIMES = itertools.count(1_700_000_000)


def decide(log, name, tool, call="call-1") -> bool:
    """Whether the installed policy lets the event's call run."""
    return hook_script.handle(log.directory, event(name, tool, call), next(_RECORD_TIMES)) is None


def test_in_a_trigger_session_only_the_shell_calls_before_the_first_end_run(tmp_path):
    log = HookLog.install(tmp_path, stop_at_first_action=True)

    assert decide(log, "PreToolUse", "Bash", "first")
    assert decide(log, "PreToolUse", "Bash", "beside-the-first")
    decide(log, "PostToolUse", "Bash", "first")

    assert not decide(log, "PreToolUse", "Bash", "after-the-first")


@pytest.mark.parametrize(
    "tool", ["apply_patch", "webrun", "request_user_input_async", "view_image", "a_new_tool"]
)
def test_in_a_trigger_session_no_other_tool_runs_and_nothing_runs_after_a_denial(
    tmp_path, tool
):
    log = HookLog.install(tmp_path, stop_at_first_action=True)

    assert not decide(log, "PreToolUse", tool)
    assert not decide(log, "PreToolUse", "Bash", "later")


def test_in_a_full_session_every_tool_but_the_web_tool_runs(tmp_path):
    log = HookLog.install(tmp_path, stop_at_first_action=False)

    for tool in ("Bash", "apply_patch", "request_user_input_async"):
        assert decide(log, "PreToolUse", tool)
        assert decide(log, "PostToolUse", tool)
    assert not decide(log, "PreToolUse", "webrun")
    assert decide(log, "PreToolUse", "Bash", "later")
    records = log.new_records()
    assert [(r.event, r.tool, r.denied) for r in records][-2:] == [
        ("PreToolUse", "webrun", True), ("PreToolUse", "Bash", False)
    ]
    assert log.new_records() == []


def test_a_call_that_cannot_be_judged_does_not_run(tmp_path):
    log = HookLog.install(tmp_path, stop_at_first_action=False)
    (log.directory / hook_script.POLICY_FILE).write_text("{", encoding="utf-8")

    assert not decide(log, "PreToolUse", "Bash")


def hook_command(log, name) -> str:
    option = next(o for o in log.options() if o.startswith(f"hooks.{name}="))
    quoted = option.split("command=", 1)[1].rsplit(", timeout=", 1)[0]
    return json.loads(quoted)


def test_the_configured_hook_command_runs_in_powershell(tmp_path):
    # A path with a space and a quote, as a user directory may have.
    home = tmp_path / "an agent's home"
    home.mkdir()
    log = HookLog.install(home, stop_at_first_action=False)
    powershell = rf"{os.environ['SYSTEMROOT']}\System32\WindowsPowerShell\v1.0\powershell.exe"

    done = subprocess.run(
        [powershell, "-NoProfile", "-Command", hook_command(log, "PreToolUse")],
        input=json.dumps(event("PreToolUse", "webrun")).encode(),
        capture_output=True, timeout=60,
    )

    assert done.returncode == 0, done.stderr
    answer = json.loads(done.stdout)
    assert answer["hookSpecificOutput"]["permissionDecision"] == "deny"
    (record,) = log.new_records()
    assert (record.tool, record.denied) == ("webrun", True)
    assert log.directory == home / HOOKS_DIRECTORY
    assert [o.split("=", 1)[0] for o in log.options() if o != "-c"] == [
        "hooks.SessionStart", "hooks.PreToolUse", "hooks.PostToolUse"
    ]


# --------------------------------------------------------------------- telemetry


def post(options, body: bytes) -> None:
    exporter = next(o for o in options if o.startswith("otel.exporter="))
    endpoint = exporter.split('endpoint="')[1].split('"')[0]
    assert endpoint.startswith("http://127.0.0.1:")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    opener.open(urllib.request.Request(endpoint, data=body), timeout=10).read()


def log_export(*records: dict) -> bytes:
    return json.dumps({"resourceLogs": [{"scopeLogs": [{"logRecords": [
        {"attributes": [{"key": k, "value": {"stringValue": v}} for k, v in record.items()]}
        for record in records
    ]}]}]}).encode()


def test_the_collector_keeps_only_the_listed_events_and_attributes():
    with TelemetryCollector() as collector:
        options = collector.options()
        post(options, b"not a log export")
        post(options, log_export(
            {"event.name": "codex.user_prompt", "prompt": "text"},
            {
                "event.name": "codex.skill_invocation", "skill.name": "sec-rag",
                "conversation.id": "c1", "user.email": "somebody@example.test",
                "user.account_id": "account-1",
            },
        ))
        kept = collector.events()

    assert kept == [
        {"event.name": "codex.skill_invocation", "conversation.id": "c1", "skill.name": "sec-rag"}
    ]
    assert "otel.log_user_prompt=false" in options


# --------------------------------------------------------------------- session files


def token_count(total):
    return {"type": "event_msg", "payload": {"type": "token_count", "info": total and {
        "total_token_usage": {"input_tokens": total, "output_tokens": total // 10}
    }}}


def write_rollout(home, *lines: str):
    path = home / "sessions" / "2026" / "11" / "26" / "rollout-date-thread-1.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(lines), encoding="utf-8", newline="\n")


def test_a_session_file_gives_one_total_per_request_and_ignores_an_unfinished_line(tmp_path):
    complete = [json.dumps(token_count(total)) + "\n" for total in (None, 100, 100, 250)]
    write_rollout(tmp_path, *complete, '{"type": "event_msg", "payl')

    rollout = read_rollout(tmp_path, "thread-1")

    assert [total["input_tokens"] for total in rollout.totals] == [100, 250]
    assert usage_between(read_rollout(tmp_path, "another-thread"), rollout) == TokenUsage(
        input_tokens=250, output_tokens=25, cache_read_tokens=None, cache_write_tokens=None
    )
    assert usage_between(rollout, rollout) is None


def test_a_session_file_in_an_unknown_form_is_a_harness_fault(tmp_path):
    write_rollout(tmp_path, '{"type": "event_msg"}\n')

    with pytest.raises(HarnessFault, match="session file"):
        read_rollout(tmp_path, "thread-1")


# --------------------------------------------------------------------- the skill's lines


def test_a_skill_is_recognized_by_its_long_ascii_lines_outside_the_frontmatter(tmp_path):
    long_line = "Run the search command before the evidence command, always."
    reference = "A reference file of the skill explains the request fields."
    shared = "A line that another skill of the session has as well, word for word."
    skill = tmp_path / "sec-rag"
    (skill / "references").mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: sec-rag\ndescription: A description that is long enough to count.\n---\n"
        f"# Short heading\n  {long_line}  \n{shared}\n"
        "Zażółć gęślą jaźń: a line that is long but not in ASCII at all.\n",
        encoding="utf-8",
    )
    (skill / "references" / "fields.md").write_text(f"{reference}\n", encoding="utf-8")
    other = tmp_path / "other"
    other.mkdir()
    (other / "SKILL.md").write_text(f"{shared}\n", encoding="utf-8")

    assert skill_lines(skill, [other]) == {long_line, reference}
