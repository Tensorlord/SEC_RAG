"""Codex sessions on replayed recordings: the trace, skill use, limits, failures, the login."""

from __future__ import annotations

import base64
import dataclasses
import json
import os
import shutil
import sys
from datetime import timedelta
from functools import partial
from pathlib import Path

import pytest

from sec_rag.agent_eval.agents.codex import CodexLogin
from sec_rag.agent_eval.agents.session_types import HarnessFault, UsageLimitReached
from sec_rag.agent_eval.assertions import SessionVerdicts, assess_session
from sec_rag.agent_eval.cases import TriggerCase
from sec_rag.agent_eval.settings import SessionLimits
from sec_rag.agent_eval.trace import TokenUsage, ToolCall, trace_to_json
from sec_rag.errors import ConfigurationError
from tests.agent_eval_codex_replay import (
    ACCESS_TOKEN,
    AGENT,
    HOST_SKILL,
    REFRESH_TOKEN,
    Recording,
    Replay,
    ScriptedUser,
    make_login,
)

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="the evaluation runs on Windows")

SKILL_READ = "Get-Content -Raw '<SESSION>/work/.agents/skills/sec-rag/SKILL.md'"


def calls(turn) -> list[ToolCall]:
    return [event for event in turn.events if isinstance(event, ToolCall)]


def shape(turn) -> list[tuple]:
    return [
        (event.kind, event.skill, event.allowed)
        if isinstance(event, ToolCall) else ("message",)
        for event in turn.events
    ]


def record_call(replay, environment, *arguments: str, clock_offset=timedelta()) -> None:
    """Leave the record of a ``sec-rag`` call, as the recording launcher would."""
    started = replay.clock.clock().now() + timedelta(milliseconds=1) + clock_offset
    record = {
        "version": 1, "argv": list(arguments), "cwd": "C:/work", "finished": True,
        "started_ns": int(started.timestamp() * 1_000_000) * 1000,
        "stdin_base64": None, "exit_code": 0, "duration_seconds": 0.1,
        "stdout_base64": base64.b64encode(b"sec-rag-client 0.2.0").decode(),
        "stderr_base64": None,
    }
    directory = Path(environment["SEC_RAG_RECORD_DIR"])
    (directory / f"{record['started_ns']}.json").write_text(json.dumps(record), encoding="utf-8")


def forget_skill_text(recording) -> None:
    """Replace every output that shows the skill's text by unrelated output."""
    for row in recording.hooks[0]:
        if str(row.get("tool_response", "")).startswith("---"):
            row["tool_response"] = "unrelated output that no skill file holds, of some length"
    for item in recording.command_items():
        if str(item.get("aggregated_output", "")).startswith("---"):
            item["aggregated_output"] = "unrelated output that no skill file holds, of some length"


def forget_invocation(recording) -> None:
    recording.telemetry[0] = [
        r for r in recording.telemetry[0] if r["event.name"] != "codex.skill_invocation"
    ]


def keep_skill_text(replay: Replay) -> str:
    """The skill text of the recording, to install it also after the outputs were changed."""
    replay.skill_text = replay.recording.skill_text()
    return replay.skill_text


# --------------------------------------------------------------------- the trace of a session


def test_a_two_turn_session_becomes_a_normalized_trace(tmp_path):
    replay = Replay(tmp_path, "two_turn_session", "behaviour")
    replay.user = ScriptedUser("Fiscal 2024.")
    replay.codex.during_turn = lambda turn, environment: record_call(
        replay, environment, "--version"
    )

    outcome = replay.run()

    trace = outcome.trace
    assert (trace.session.adapter, trace.session.agent, trace.session.model) == (
        "codex", "codex", AGENT.model
    )
    assert (trace.session.layer, trace.session.case_id, trace.session.run_index) == (
        "behaviour", "B1", 1
    )
    assert trace.init.skills == ("sec-rag",)
    assert (trace.init.plugins, trace.init.mcp_servers, trace.init.tools) == ((), (), ())
    assert trace.init.auth_source == "Chatgpt"
    first, second = trace.turns
    assert [turn.user.source for turn in trace.turns] == ["prompt", "reply"]
    assert second.user.text == "Fiscal 2024."
    assert shape(first) == [
        ("message",),
        ("skill_use", "sec-rag", True),
        ("shell", None, True),
        ("shell", None, True),
        ("message",),
    ]
    assert shape(second) == [
        ("message",),
        *[("shell", None, True)] * 4,
        ("message",),
    ]
    assert calls(first)[-1].input == {"command": "sec-rag --version"}
    assert first.events[-1].text.startswith("Which reporting period")
    times = [event.time for turn in trace.turns for event in turn.events]
    assert times == sorted(times)
    assert trace.session.started_at <= times[0] <= times[-1] <= trace.session.ended_at
    # The ends are those the user side gave.
    assert [turn.end for turn in trace.turns] == ["question", "answer"]
    assert [len(turns) for turns in replay.user.seen] == [1, 2]
    assert replay.user.seen[0][0].end is None
    assert replay.user.seen[1][0] == first
    # Codex reports cumulative usage; its input tokens include the cached ones.
    assert first.usage == TokenUsage(
        input_tokens=40722, output_tokens=310, cache_read_tokens=34048, cache_write_tokens=0
    )
    assert second.usage == TokenUsage(
        input_tokens=82388, output_tokens=684, cache_read_tokens=80128, cache_write_tokens=0
    )
    assert first.cost_estimate_usd is None
    assert [(record.turn, record.subcommand) for record in trace.commands] == [
        (1, "--version"), (2, "--version")
    ]
    assert outcome.attempts == 1
    (environment,) = replay.environments
    assert outcome.config_paths == environment.config_paths
    assert outcome.working_directory == environment.working_directory
    assert not environment.directory.exists()


@pytest.mark.parametrize("hours", [-1, 1], ids=["reads earlier", "reads later"])
def test_the_turn_of_a_call_does_not_depend_on_what_the_launchers_clock_reads(tmp_path, hours):
    replay = Replay(tmp_path, "two_turn_session", "behaviour")
    replay.user = ScriptedUser("Fiscal 2024.")
    replay.codex.during_turn = lambda turn, environment: record_call(
        replay, environment, "--version", clock_offset=timedelta(hours=hours, seconds=turn)
    )

    commands = replay.run().trace.commands

    assert [record.turn for record in commands] == [1, 2]


def test_each_message_runs_codex_with_the_configured_model_and_resumes_the_thread(tmp_path):
    replay = Replay(tmp_path, "two_turn_session", "behaviour")
    replay.user = ScriptedUser("Fiscal 2024.")

    replay.run()

    (environment,) = replay.environments
    first, second = replay.codex.starts
    assert [first["message"], second["message"]] == [
        "What does Harbor Shipping report?", "Fiscal 2024."
    ]
    assert first["arguments"][0] == "exec" and "resume" not in first["arguments"]
    assert second["arguments"][:2] == ["exec", "resume"]
    assert second["arguments"][-2:] == [replay.recording.thread_id, "-"]
    for start in replay.codex.starts:
        arguments = start["arguments"]
        assert arguments[arguments.index("-m") + 1] == AGENT.model
        assert {"--json", "--ignore-user-config", "--ignore-rules"} <= set(arguments)
        assert 'model_reasoning_effort="medium"' in arguments
        assert 'sandbox_mode="danger-full-access"' in arguments
        assert 'approval_policy="never"' in arguments
        assert 'web_search="live"' in arguments
        assert start["working_directory"] == environment.working_directory
        assert start["environment"] == environment.variables
        assert start["environment"]["CODEX_HOME"] == str(environment.agent_home)
        assert "OPENAI_API_KEY" not in start["environment"]
    assert all(process.closed for process in replay.codex.processes)


def test_the_time_between_turns_does_not_count_towards_the_timeout(tmp_path):
    replay = Replay(tmp_path, "two_turn_session", "behaviour")
    replay.user = ScriptedUser("Fiscal 2024.")
    replay.user.before_answer = lambda turns: replay.clock.advance(
        10 * replay.limits.timeout_seconds
    )

    turns = replay.run().trace.turns

    assert [turn.end for turn in turns] == ["question", "answer"]


def test_a_session_ends_when_there_is_no_reply(tmp_path):
    replay = Replay(tmp_path, "two_turn_session", "behaviour")

    turns = replay.run().trace.turns

    assert [turn.end for turn in turns] == ["answer"]
    assert len(replay.codex.starts) == 1


@pytest.mark.parametrize("layer", ["behaviour", "answer"])
def test_a_full_session_without_a_user_side_is_not_started(tmp_path, layer):
    replay = Replay(tmp_path, "two_turn_session", layer)
    replay.user = None

    with pytest.raises(ValueError, match="user side"):
        replay.run()
    assert replay.environments == [] and replay.codex.starts == []


def test_a_denied_web_search_is_recorded_as_a_call_that_did_not_run(tmp_path):
    replay = Replay(tmp_path, "trigger_web_search", "behaviour")

    turn = replay.run().trace.turns[0]

    assert shape(turn) == [("web_search", None, False), ("message",)]
    assert calls(turn)[0].name == "webrun"
    assert replay.codex.processes[0].denials == ["webrun"]


def test_a_search_of_the_model_service_is_recorded_although_no_hook_sees_it(tmp_path):
    replay = Replay(tmp_path, "hosted_web_search", "behaviour")

    turn = replay.run().trace.turns[0]

    assert shape(turn) == [("shell", None, True), ("web_search", None, True), ("message",)]
    assert calls(turn)[1].input["query"] == "airline plan third quarter"


# --------------------------------------------------------------------- skill use in a trigger


@pytest.mark.parametrize(
    "blind", [forget_invocation, forget_skill_text],
    ids=["seen only by its lines", "seen only by the telemetry event"],
)
def test_either_observable_marks_the_first_shell_command_as_skill_use(tmp_path, blind):
    replay = Replay(tmp_path, "trigger_skill_read", "trigger")
    keep_skill_text(replay)
    blind(replay.recording)
    replay.user = None

    result = replay.run()

    (turn,) = result.trace.turns
    assert shape(turn) == [("message",), ("skill_use", "sec-rag", True)]
    assert calls(turn)[0].input == {"command": SKILL_READ}
    assert turn.end is None
    case = TriggerCase(
        id="B1", prompt="p", expected_trigger=True, language="en", tags=("filings",)
    )
    assessment = assess_session(case, result.trace, SessionVerdicts(), value_tolerance_share=0)
    assert assessment.skill_used
    assert [check.outcome for check in assessment.checks] == ["passed", "passed"]


def test_a_first_command_that_does_not_use_the_skill_is_a_plain_shell_call(tmp_path):
    replay = Replay(tmp_path, "trigger_skill_read", "trigger")
    keep_skill_text(replay)
    forget_skill_text(replay.recording)
    forget_invocation(replay.recording)

    turn = replay.run().trace.turns[0]

    assert shape(turn) == [("message",), ("shell", None, True)]


def test_a_command_that_only_names_the_skill_is_no_use_of_it(tmp_path):
    replay = Replay(tmp_path, "trigger_skill_read", "trigger")
    keep_skill_text(replay)
    forget_invocation(replay.recording)
    # The frontmatter is shown to the agent anyway; a command may print it or name the skill.
    frontmatter = replay.skill_text.split("\n---")[0]
    for row in replay.recording.hooks[0]:
        if "tool_response" in row:
            row["tool_response"] = frontmatter + "\n---\nsec-rag"
    for item in replay.recording.command_items():
        item["aggregated_output"] = "sec-rag"

    turn = replay.run().trace.turns[0]

    assert [call.kind for call in calls(turn)] == ["shell"]


def test_a_line_shared_with_another_skill_does_not_count(tmp_path):
    replay = Replay(tmp_path, "trigger_skill_read", "trigger")
    text = keep_skill_text(replay)
    forget_invocation(replay.recording)
    replay.distractors = {"annual-report-notes": text}
    replay.skill_text = text + "\nOne more line that only the skill under test has in it.\n"

    result = replay.run()

    assert result.trace.init.skills == ("annual-report-notes", "sec-rag")
    assert [call.kind for call in calls(result.trace.turns[0])] == ["shell"]


def test_a_trigger_session_runs_read_only_and_ends_after_its_first_command(tmp_path):
    replay = Replay(tmp_path, "trigger_skill_read", "trigger")

    result = replay.run()

    arguments = replay.codex.starts[0]["arguments"]
    assert 'sandbox_mode="read-only"' in arguments
    assert 'windows.sandbox="unelevated"' in arguments
    # The recorded process was still running: the adapter ended it, well before the timeout.
    assert replay.codex.processes[0].closed
    assert result.trace.turns[0].end is None
    assert replay.clock.seconds < 60


def test_a_trigger_session_whose_first_action_is_a_denied_search_has_no_skill_use(tmp_path):
    replay = Replay(tmp_path, "trigger_web_search", "trigger")
    # Even a report of an invocation does not count after another first action.
    replay.recording.telemetry[0].append({
        "event.name": "codex.skill_invocation", "event.timestamp": "2026-11-26T14:58:50.000Z",
        "conversation.id": replay.recording.thread_id, "skill.name": "sec-rag",
    })

    turn = replay.run().trace.turns[0]

    assert shape(turn) == [("web_search", None, False), ("message",)]
    assert turn.end is None


def test_a_trigger_session_that_only_answers_has_no_tool_call(tmp_path):
    replay = Replay(tmp_path, "trigger_web_search", "trigger")
    replay.recording.hooks[0] = replay.recording.hooks[0][:1]

    turn = replay.run().trace.turns[0]

    assert shape(turn) == [("message",)]


def test_a_search_of_the_model_service_ends_a_trigger_session(tmp_path):
    replay = Replay(tmp_path, "hosted_web_search", "trigger")
    recording = replay.recording
    recording.hooks[0] = recording.hooks[0][:1]
    recording.events[0] = [
        event for event in recording.events[0]
        if event.get("item", {}).get("type") != "command_execution"
        and event["type"] != "turn.completed"
    ]

    turn = replay.run().trace.turns[0]

    assert ("web_search", None, True) in shape(turn)
    assert turn.end is None
    assert replay.codex.processes[0].closed


def test_a_use_seen_only_in_the_event_stream_is_a_call_of_its_own(tmp_path):
    replay = Replay(tmp_path, "trigger_skill_read", "trigger")
    keep_skill_text(replay)
    forget_invocation(replay.recording)
    for row in replay.recording.hooks[0]:
        if "tool_response" in row:
            row["tool_response"] = "unrelated output that no skill file holds, of some length"

    turn = replay.run().trace.turns[0]

    assert shape(turn) == [
        ("message",), ("shell", None, True), ("skill_use", "sec-rag", True)
    ]
    assert calls(turn)[1].name == "command_execution"


def test_a_report_that_belongs_to_no_recorded_call_is_a_call_of_its_own(tmp_path):
    replay = Replay(tmp_path, "trigger_skill_read", "trigger")
    keep_skill_text(replay)
    forget_skill_text(replay.recording)
    for report in replay.recording.telemetry[0]:
        if "call_id" in report:
            report["call_id"] = "exec-of-another-tool"

    turn = replay.run().trace.turns[0]

    assert sorted(shape(turn)) == sorted([
        ("message",), ("shell", None, True), ("skill_use", "sec-rag", True)
    ])
    use = next(call for call in calls(turn) if call.kind == "skill_use")
    assert use.name == "codex.skill_invocation"


def test_an_invocation_of_another_skill_is_not_counted(tmp_path):
    replay = Replay(tmp_path, "trigger_skill_read", "trigger")
    keep_skill_text(replay)
    forget_skill_text(replay.recording)
    for report in replay.recording.telemetry[0]:
        if report["event.name"] == "codex.skill_invocation":
            report["skill.name"] = "annual-report-notes"

    turn = replay.run().trace.turns[0]

    assert [call.kind for call in calls(turn)] == ["shell"]


def test_a_skill_the_sandbox_cannot_read_is_a_harness_fault(tmp_path):
    replay = Replay(tmp_path, "trigger_unreadable_skill", "trigger")

    with pytest.raises(HarnessFault, match="could not be read in the read-only sandbox"):
        replay.run()


# --------------------------------------------------------------------- limits and failures


def test_a_turn_that_exceeds_the_time_limit_ends_with_timeout(tmp_path):
    limits = SessionLimits(max_turns=40, max_replies=2, timeout_seconds=5)
    replay = Replay(tmp_path, "trigger_skill_read", "behaviour", limits)

    (turn,) = replay.run().trace.turns

    assert turn.end == "timeout"
    assert [call.kind for call in calls(turn)] == ["skill_use"]
    assert replay.codex.processes[0].closed
    assert replay.user.seen == []
    assert 5 <= replay.clock.seconds < 10


def test_a_turn_with_more_model_requests_than_the_turn_limit_ends_with_timeout(tmp_path):
    limits = SessionLimits(max_turns=1, max_replies=2, timeout_seconds=600)
    replay = Replay(tmp_path, "two_turn_session", "behaviour", limits)

    turns = replay.run().trace.turns

    assert [turn.end for turn in turns] == ["timeout"]
    assert replay.user.seen == []


def test_no_reply_is_sent_when_no_model_request_is_left(tmp_path):
    # The recorded first turn made exactly three requests to the model.
    limits = SessionLimits(max_turns=3, max_replies=2, timeout_seconds=600)
    replay = Replay(tmp_path, "two_turn_session", "behaviour", limits)
    replay.user = ScriptedUser("Fiscal 2024.")

    turns = replay.run().trace.turns

    assert [turn.end for turn in turns] == ["timeout"]
    assert len(replay.user.seen) == len(replay.codex.starts) == 1


def test_codex_that_does_not_start_in_time_is_a_harness_fault(tmp_path):
    limits = SessionLimits(max_turns=40, max_replies=2, timeout_seconds=5)
    replay = Replay(tmp_path, "trigger_skill_read", "behaviour", limits)
    replay.recording.events[0] = []

    with pytest.raises(HarnessFault, match="did not start the session within 5 seconds"):
        replay.run()


def test_no_answer_of_the_model_service_in_time_is_repeated_once_and_then_a_fault(tmp_path):
    limits = SessionLimits(max_turns=40, max_replies=2, timeout_seconds=5)
    replay = Replay(tmp_path, "trigger_skill_read", "behaviour", limits)
    replay.recording.events[0] = [
        replay.recording.events[0][0],
        {"type": "turn.started"},
        {"type": "error", "message": "Reconnecting... 2/5"},
    ]

    with pytest.raises(HarnessFault, match="failed 2 times: no answer"):
        replay.run()
    assert len(replay.environments) == 2


def fail_with(recording, error) -> None:
    for row in recording.rollout[0]:
        if row["payload"].get("type") == "task_complete":
            row["payload"]["error"]["codex_error_info"] = error


def failing(tmp_path, error) -> Replay:
    replay = Replay(tmp_path, "usage_limit_failure", "behaviour")
    fail_with(replay.recording, error)
    return replay


def test_the_usage_limit_stops_without_a_repeat(tmp_path):
    replay = Replay(tmp_path, "usage_limit_failure", "behaviour")

    with pytest.raises(UsageLimitReached):
        replay.run()
    assert len(replay.environments) == 1
    assert not replay.environments[0].directory.exists()


@pytest.mark.parametrize(
    "error",
    [
        "server_overloaded",
        "internal_server_error",
        "rate_limit_exceeded",
        "other",
        {"http_connection_failed": {"http_status_code": 503}},
        {"response_stream_disconnected": {"http_status_code": None}},
    ],
)
def test_a_failure_of_the_model_service_is_repeated_once_and_then_a_fault(tmp_path, error):
    replay = failing(tmp_path, error)

    with pytest.raises(HarnessFault, match="the model service failed 2 times") as failure:
        replay.run()

    assert type(failure.value) is HarnessFault
    first, second = replay.environments
    assert first.directory != second.directory
    assert not first.directory.exists() and not second.directory.exists()


def test_a_repeated_session_that_succeeds_gives_the_trace_of_the_repeat(tmp_path):
    replay = failing(tmp_path, "server_overloaded")
    second = Recording("trigger_web_search").configured_for("behaviour")
    replay.codex.recordings.append(second)

    outcome = replay.run()

    assert outcome.attempts == 2
    assert [shape(turn) for turn in outcome.trace.turns] == [
        [("web_search", None, False), ("message",)]
    ]
    assert outcome.working_directory == replay.environments[1].working_directory
    assert "resume" not in replay.codex.starts[1]["arguments"]


@pytest.mark.parametrize(
    "error, message",
    [
        ({"http_connection_failed": {"http_status_code": 401}}, "refused.*HTTP 401"),
        ({"response_stream_connection_failed": {"http_status_code": 403}}, "HTTP 403"),
        ("unauthorized", "error class unauthorized"),
        ("bad_request", "error class bad_request"),
        (f"failed for {ACCESS_TOKEN}", "error class unknown"),
    ],
)
def test_a_failure_that_a_repeat_cannot_mend_is_a_fault_at_once(tmp_path, error, message):
    replay = failing(tmp_path, error)

    with pytest.raises(HarnessFault, match=message) as failure:
        replay.run()

    assert type(failure.value) is HarnessFault
    assert len(replay.environments) == 1
    assert ACCESS_TOKEN not in str(failure.value)


def test_a_full_context_window_ends_the_turn_with_an_error(tmp_path):
    replay = failing(tmp_path, "context_window_exceeded")

    turns = replay.run().trace.turns

    assert [turn.end for turn in turns] == ["error"]
    assert replay.user.seen == []


def test_a_failed_turn_without_an_error_class_is_a_harness_fault(tmp_path):
    replay = Replay(tmp_path, "usage_limit_failure", "behaviour")
    replay.recording.rollout[0] = replay.recording.rollout[0][:-1]

    with pytest.raises(HarnessFault, match="names no error class"):
        replay.run()


def test_a_process_that_exits_without_ending_the_turn_is_a_harness_fault(tmp_path):
    replay = Replay(tmp_path, "trigger_skill_read", "behaviour")
    replay.recording.exits_without_end = 7

    with pytest.raises(HarnessFault, match="exit code 7"):
        replay.run()


def test_a_line_in_an_unknown_form_is_a_harness_fault(tmp_path):
    replay = Replay(tmp_path, "trigger_web_search", "behaviour")
    replay.recording.events[0].insert(1, {"kind": "something else"})

    with pytest.raises(HarnessFault, match="unknown form"):
        replay.run()
    assert replay.codex.processes[0].closed


def test_resuming_into_another_thread_is_a_harness_fault(tmp_path):
    replay = Replay(tmp_path, "two_turn_session", "behaviour")
    replay.user = ScriptedUser("Fiscal 2024.")
    replay.recording.events[1][0]["thread_id"] = "01a2185d-0000-7000-8000-000000000000"

    with pytest.raises(HarnessFault, match="another thread"):
        replay.run()


# --------------------------------------------------------------------- the checks of a session


def test_a_session_without_the_hooks_record_of_its_start_is_a_harness_fault(tmp_path):
    replay = Replay(tmp_path, "trigger_web_search", "behaviour")
    replay.recording.hooks[0] = replay.recording.hooks[0][1:]

    with pytest.raises(HarnessFault, match="hooks did not work"):
        replay.run()


def test_a_command_that_no_hook_recorded_is_a_harness_fault(tmp_path):
    replay = Replay(tmp_path, "two_turn_session", "behaviour")
    replay.recording.hooks[0] = replay.recording.hooks[0][:1]

    with pytest.raises(HarnessFault, match="without a hook record"):
        replay.run()


@pytest.mark.parametrize(
    "field, value",
    [
        ("model", "another-model"),
        ("approval_policy", "on-request"),
        ("sandbox_policy", "workspace-write"),
        ("mcp_servers", "files"),
    ],
)
def test_a_session_that_codex_started_differently_is_a_harness_fault(tmp_path, field, value):
    replay = Replay(tmp_path, "trigger_web_search", "behaviour")
    replay.recording.telemetry[0][0][field] = value

    with pytest.raises(HarnessFault, match=field):
        replay.run()


def test_a_session_without_telemetry_is_a_harness_fault(tmp_path):
    replay = Replay(tmp_path, "trigger_web_search", "behaviour")
    replay.recording.telemetry[0] = []

    with pytest.raises(HarnessFault, match="no telemetry"):
        replay.run()


def test_skills_outside_the_session_are_disabled_by_their_path(tmp_path):
    replay = Replay(tmp_path, "trigger_web_search", "behaviour")

    replay.run()

    option = f'skills.config=[{{path="{HOST_SKILL}", enabled=false}}]'
    assert option in replay.codex.starts[0]["arguments"]
    assert option in replay.codex.loadout_calls[-1]


def add_undeclared_skill(replay, environment):
    path = environment.agent_home / "skills" / "unexpected" / "SKILL.md"
    path.parent.mkdir()
    path.write_text("a skill nobody asked for", encoding="utf-8")
    return environment


def keep_host_skill(replay, environment):
    replay.codex.ignores_disabling = True
    return environment


def load_mcp_server(replay, environment):
    replay.codex.mcp_servers = ("files",)
    return environment


def add_home_instructions(replay, environment):
    (environment.agent_home / "AGENTS.md").write_text("instructions", encoding="utf-8")
    return environment


def add_work_instructions(replay, environment):
    (environment.working_directory / "AGENTS.md").write_text("x", encoding="utf-8")
    return environment


def remove_skill_under_test(replay, environment):
    shutil.rmtree(environment.skills[0].directory)
    return environment


def list_skill_under_another_name(replay, environment):
    replay.codex.listed_names = {"sec-rag": "filings"}
    return environment


def omit_skill_under_test_from_the_environment(replay, environment):
    return dataclasses.replace(environment, skills=())


def give_another_agents_environment(replay, environment):
    return dataclasses.replace(environment, adapter="claude")


def leave_the_codex_home_unset(replay, environment):
    variables = dict(environment.variables)
    del variables["CODEX_HOME"]
    return dataclasses.replace(environment, variables=variables)


def copy_login_instead_of_linking(replay, environment):
    link = environment.agent_home / "auth.json"
    link.unlink()
    shutil.copyfile(replay.login.auth_file, link)
    return environment


def omit_login_link(replay, environment):
    (environment.agent_home / "auth.json").unlink()
    return environment


def use_the_login_directory_as_the_home(replay, environment):
    home = replay.login.directory
    return dataclasses.replace(
        environment, agent_home=home,
        variables={**environment.variables, "CODEX_HOME": str(home)},
    )


@pytest.mark.parametrize(
    "change, message",
    [
        (add_undeclared_skill, "unexpected: unexpected"),
        (keep_host_skill, "unexpected: notes"),
        (load_mcp_server, "MCP servers: files"),
        (add_home_instructions, "AGENTS.md"),
        (add_work_instructions, "AGENTS.md"),
        (remove_skill_under_test, "missing: sec-rag"),
        (list_skill_under_another_name, "unexpected: filings; missing: sec-rag"),
        (omit_skill_under_test_from_the_environment, "first skill of the session"),
        (give_another_agents_environment, "an environment made for Codex"),
        (leave_the_codex_home_unset, "an environment made for Codex"),
        (copy_login_instead_of_linking, "not a link to the evaluation login"),
        (omit_login_link, "not a link to the evaluation login"),
        (use_the_login_directory_as_the_home, "the evaluation login itself"),
    ],
)
def test_a_session_that_is_not_isolated_is_refused_before_any_model_call(
    tmp_path, change, message
):
    replay = Replay(tmp_path, "trigger_web_search", "behaviour")
    replay.change = partial(change, replay)

    with pytest.raises(HarnessFault, match=message):
        replay.run()
    assert replay.codex.starts == []


# --------------------------------------------------------------------- the evaluation login


@pytest.mark.parametrize(
    "content",
    [None, "", "not json", "[]", '{"auth_mode": "chatgpt", "tokens": null}'],
    ids=["no file", "empty", "not JSON", "no object", "no credential"],
)
def test_a_missing_login_is_a_configuration_error(tmp_path, content):
    directory = tmp_path / "login"
    directory.mkdir()
    if content is not None:
        (directory / "auth.json").write_text(content, encoding="utf-8")

    # The command line ends with exit code 2 on a configuration error.
    with pytest.raises(ConfigurationError, match="codex.login_directory") as failure:
        CodexLogin(directory)

    assert str(directory / "auth.json") in str(failure.value)


def printed(replay, text: str) -> None:
    """Make the agent's first command print ``text`` and its answer repeat it."""
    for row in replay.recording.hooks[0]:
        if "tool_response" in row:
            row["tool_response"] = f"printed {text}"
            row["tool_input"] = {"command": f"echo {text}"}
    replay.recording.events[0][-2]["item"]["text"] = f"The file says {text}."


def test_a_value_of_the_login_is_replaced_by_its_name_in_the_trace(tmp_path):
    replay = Replay(tmp_path, "two_turn_session", "behaviour")
    printed(replay, f"{ACCESS_TOKEN} and {REFRESH_TOKEN}")
    replay.codex.during_turn = lambda turn, environment: record_call(
        replay, environment, "companies", "search", ACCESS_TOKEN, REFRESH_TOKEN
    )

    outcome = replay.run()

    for text in (
        trace_to_json(outcome.trace, {}),
        outcome.trace.model_dump_json(),
        replay.user.seen[0][0].model_dump_json(),
        outcome.trace.commands[0].model_dump_json(),
    ):
        assert ACCESS_TOKEN not in text and REFRESH_TOKEN not in text
        assert "CODEX_EVALUATION_LOGIN_TOKENS_ACCESS_TOKEN" in text
        assert "CODEX_EVALUATION_LOGIN_TOKENS_REFRESH_TOKEN" in text


def test_a_value_renewed_during_the_session_is_replaced_as_the_old_one_is(tmp_path):
    replay = Replay(tmp_path, "two_turn_session", "behaviour")
    renewed = "made-up-renewed-token-5555555555"
    printed(replay, f"{ACCESS_TOKEN} then {renewed}")
    linked = []

    def renew(turn, environment):
        # Codex rewrites the file in place, through the session's link.
        make_login(replay.login.directory, access=renewed)

    replay.codex.during_turn = renew
    replay.inspect = lambda environment: linked.append(
        os.path.samefile(environment.agent_home / "auth.json", replay.login.auth_file)
    )

    text = replay.run().trace.model_dump_json()

    assert ACCESS_TOKEN not in text and renewed not in text
    assert linked == [True]


def test_the_login_reaches_codex_only_through_the_linked_file(tmp_path):
    replay = Replay(tmp_path, "trigger_web_search", "behaviour")
    before = replay.login.auth_file.read_bytes()
    written: dict[Path, bytes] = {}
    replay.inspect = lambda environment: written.update({
        path: path.read_bytes()
        for path in environment.directory.rglob("*")
        if path.is_file() and path.name != "auth.json"
    })

    replay.run()

    handed_over = json.dumps(
        [(s["arguments"], s["environment"], s["message"]) for s in replay.codex.starts]
    ) + json.dumps(replay.codex.loadout_calls)
    assert ACCESS_TOKEN not in handed_over and REFRESH_TOKEN not in handed_over
    assert written
    assert not [path for path, data in written.items() if ACCESS_TOKEN.encode() in data]
    # The session's end removes the link and leaves the login as it was.
    assert replay.login.auth_file.read_bytes() == before
    assert not replay.environments[0].directory.exists()
    assert os.stat(replay.login.auth_file).st_nlink == 1
