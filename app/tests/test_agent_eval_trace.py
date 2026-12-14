"""The normalized trace, its serialization and the exact-value secret redaction."""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from sec_rag.agent_eval.trace import (
    REQUEST_SUBCOMMANDS,
    SUBCOMMANDS,
    AssistantMessage,
    CommandRecord,
    InitReport,
    JsonRequest,
    RawRequest,
    SessionInfo,
    TokenUsage,
    ToolCall,
    Trace,
    Turn,
    UserMessage,
    redact,
    trace_from_json,
    trace_to_json,
)

WHEN = datetime(2026, 11, 26, 12, 0, tzinfo=UTC)
SECRET = "sk-test-abc123"
SECRETS = {"OPENAI_API_KEY": SECRET}
CLIENT_CONTRACT = (
    Path(__file__).resolve().parents[2] / "client/src/sec_rag_client/contract.json"
)


def trace(
    *,
    user_text="What was the revenue?",
    tool_input=None,
    answer="Revenue was 1 USD.",
    request=None,
    envelope=None,
    arguments=("companies", "search", "--output", "json", "--request-json", "-"),
):
    return Trace(
        session=SessionInfo(
            run_id="run-1",
            case_id="B1",
            layer="behaviour",
            agent="claude-small",
            adapter="claude",
            model="model-a",
            run_index=1,
            started_at=WHEN,
            ended_at=WHEN,
        ),
        init=InitReport(
            plugins=("sec-rag",),
            skills=("sec-rag:sec-rag",),
            mcp_servers=(),
            tools=("Bash", "Skill"),
            auth_source="subscription",
        ),
        turns=(
            Turn(
                user=UserMessage(source="prompt", text=user_text),
                events=(
                    ToolCall(
                        kind="skill_use",
                        name="Skill",
                        skill="sec-rag:sec-rag",
                        input={"skill": "sec-rag:sec-rag"},
                        allowed=True,
                        time=WHEN,
                    ),
                    ToolCall(
                        kind="shell",
                        name="Bash",
                        input=tool_input or {"command": "sec-rag --version"},
                        allowed=True,
                        time=WHEN,
                    ),
                    AssistantMessage(text=answer, time=WHEN),
                ),
                end="answer",
                usage=TokenUsage(
                    input_tokens=10,
                    output_tokens=20,
                    cache_read_tokens=None,
                    cache_write_tokens=None,
                ),
                cost_estimate_usd=0.01,
            ),
        ),
        commands=(
            CommandRecord(
                turn=1,
                arguments=arguments,
                subcommand="companies search",
                request=request or JsonRequest(value={"query": "acme"}),
                exit_code=0,
                envelope=envelope or {"version": 1, "status": "ok", "body": {}},
                started_at=WHEN,
                wall_time_seconds=0.5,
            ),
        ),
    )


def test_a_trace_survives_serialization():
    original = trace()

    restored = trace_from_json(trace_to_json(original, {}))

    assert restored == original
    assert json.loads(trace_to_json(original, {}))["version"] == 1


def test_a_request_that_is_not_json_keeps_its_exact_bytes():
    data = b"\xff\xfe{not json \xc5\x82"
    original = trace(request=RawRequest(data=data))

    text = trace_to_json(original, {})

    assert trace_from_json(text).commands[0].request.data == data
    stored = json.loads(text)["commands"][0]["request"]
    assert stored["kind"] == "raw"
    assert base64.urlsafe_b64decode(stored["data"]) == data


def test_a_parsed_null_request_differs_from_no_request():
    parsed = trace(request=JsonRequest(value=None))

    assert trace_from_json(trace_to_json(parsed, {})).commands[0].request == JsonRequest(
        value=None
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"turn": 0},
        {"turn": 2},
        {"subcommand": "filings delete"},
    ],
    ids=["turn-zero", "turn-without-a-user-turn", "unknown-subcommand"],
)
def test_a_command_belongs_to_a_turn_and_to_the_closed_command_set(changes):
    data = trace().model_dump()
    data["commands"][0].update(changes)

    with pytest.raises(ValidationError):
        Trace.model_validate(data)


@pytest.mark.parametrize(
    "event",
    [
        {"kind": "skill_use", "name": "Skill"},
        {"kind": "shell", "name": "Bash", "skill": "sec-rag"},
        {"kind": "browse", "name": "Browse"},
    ],
    ids=["skill-use-without-skill", "skill-on-another-kind", "unknown-kind"],
)
def test_a_tool_call_names_a_skill_exactly_when_it_uses_one(event):
    with pytest.raises(ValidationError):
        ToolCall(input={}, allowed=True, time=WHEN, **event)


def test_a_time_without_a_time_zone_is_rejected():
    with pytest.raises(ValidationError):
        AssistantMessage(text="x", time=datetime(2026, 11, 26, 12, 0))


def test_the_command_vocabulary_matches_the_client_contract():
    if not CLIENT_CONTRACT.is_file():
        pytest.skip("this checkout has no client")
    contract = json.loads(CLIENT_CONTRACT.read_text(encoding="utf-8"))

    assert set(REQUEST_SUBCOMMANDS) == set(contract["commands"])
    assert set(REQUEST_SUBCOMMANDS) < set(SUBCOMMANDS)


def test_a_secret_in_nested_trace_fields_is_replaced_by_its_name():
    leaking = trace(
        user_text=SECRET,
        tool_input={"command": "env", "nested": [{"deep": [SECRET]}]},
        answer=SECRET,
        request=JsonRequest(value={"query": SECRET}),
        envelope={"body": {"matches": [{"name": SECRET}]}},
        arguments=("--token", SECRET),
    )

    stored = json.loads(trace_to_json(leaking, SECRETS))

    assert SECRET not in json.dumps(stored)
    turn, command = stored["turns"][0], stored["commands"][0]
    assert turn["user"]["text"] == "OPENAI_API_KEY"
    assert turn["events"][1]["input"]["nested"] == [{"deep": ["OPENAI_API_KEY"]}]
    assert turn["events"][2]["text"] == "OPENAI_API_KEY"
    assert command["arguments"] == ["--token", "OPENAI_API_KEY"]
    assert command["request"]["value"] == {"query": "OPENAI_API_KEY"}
    assert command["envelope"] == {"body": {"matches": [{"name": "OPENAI_API_KEY"}]}}


def test_redaction_does_not_change_the_trace_object():
    leaking = trace(tool_input={"command": SECRET})

    trace_to_json(leaking, SECRETS)

    assert leaking.turns[0].events[1].input == {"command": SECRET}


def test_a_secret_inside_a_longer_string_is_replaced_and_the_rest_kept():
    text = f"export KEY={SECRET}; echo done {SECRET}x"

    assert redact({"command": text}, SECRETS) == {
        "command": "export KEY=OPENAI_API_KEY; echo done OPENAI_API_KEYx"
    }


def test_a_secret_used_as_a_key_is_replaced():
    assert redact({f"header {SECRET}": 1}, SECRETS) == {"header OPENAI_API_KEY": 1}


def test_only_the_exact_value_is_replaced():
    near = [SECRET[:-1], SECRET.upper(), " ".join(SECRET)]

    assert redact(near, SECRETS) == near


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16-le", "utf-16-be"])
def test_a_secret_in_raw_request_bytes_is_replaced_before_they_are_encoded(encoding):
    data = f"not json {SECRET} end".encode(encoding)
    leaking = trace(request=RawRequest(data=data))

    restored = trace_from_json(trace_to_json(leaking, SECRETS))

    assert restored.commands[0].request.data == "not json OPENAI_API_KEY end".encode(encoding)


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be"])
def test_a_secret_off_the_code_unit_boundary_of_raw_bytes_is_replaced_too(encoding):
    data = b"x" + SECRET.encode(encoding) + b"y"

    result = redact(data, SECRETS)

    assert SECRET.encode(encoding) not in result
    assert "OPENAI_API_KEY".encode(encoding) in result


@pytest.mark.parametrize(
    "ensure_ascii", [True, False], ids=["ascii-escapes", "unicode-characters"]
)
def test_a_secret_inside_embedded_json_text_is_replaced_in_its_escaped_form(ensure_ascii):
    secret = 'Zoë "Q" owner\\path'
    text = json.dumps({"agent": secret}, ensure_ascii=ensure_ascii)

    result = redact(text, {"SEC_USER_AGENT": secret})

    assert json.loads(result) == {"agent": "SEC_USER_AGENT"}


def test_the_longer_of_two_nested_secrets_is_named():
    secrets = {"SHORT": "abc", "LONG": "xx-abc-yy"}

    assert redact("1 xx-abc-yy 2 abc 3", secrets) == "1 LONG 2 SHORT 3"


def test_overlapping_secrets_leave_no_part_of_either_value():
    secrets = {"FIRST": "abcd", "SECOND": "cdef"}

    assert redact("<abcdef>", secrets) == "<FIRSTSECOND>"


def test_a_blank_secret_value_replaces_nothing():
    assert redact("a b c", {"EMPTY": "", "BLANK": " "}) == "a b c"


def test_a_value_of_a_kind_that_cannot_be_inspected_is_refused():
    with pytest.raises(TypeError):
        redact({"path": Path(SECRET)}, SECRETS)
