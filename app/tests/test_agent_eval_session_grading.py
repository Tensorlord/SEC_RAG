"""What the judge is shown of a session beside the conversation."""

from __future__ import annotations

import json
from datetime import date

import pytest

from sec_rag.agent_eval.judge import (
    INVARIANT_RUBRIC,
    SOURCED_ITEM,
    invariant_rubric,
    prompt_fingerprint,
)
from sec_rag.agent_eval.session_grading import (
    agent_record,
    instructions_document,
    judge_prompts,
    recorded_instructions,
    sec_rag_commands_of,
    session_date_of,
    tool_calls_of,
    tool_instructions,
)
from sec_rag.agent_eval.trace import RawRequest
from sec_rag.validated_json import InvalidDocument
from tests.agent_eval_sessions import (
    WHEN,
    answer,
    behaviour,
    command,
    message,
    skill_use,
    tool,
    trace,
    turn,
)


def test_every_tool_call_is_listed_with_its_arguments_and_whether_it_was_refused():
    turns = (
        turn(
            skill_use(),
            tool("shell", "Bash", input={"command": "sec-rag --version"}),
            message("Looking."),
            tool("web_search", "WebSearch", input={"query": "acme revenue"}, allowed=False),
        ),
        turn(tool("file_read", "Read", input={"file_path": "notes.txt"}), source="reply"),
    )

    assert tool_calls_of(turns) == [
        {"tool": "Skill", "input": {}, "refused": False},
        {"tool": "Bash", "input": {"command": "sec-rag --version"}, "refused": False},
        {"tool": "WebSearch", "input": {"query": "acme revenue"}, "refused": True},
        {"tool": "Read", "input": {"file_path": "notes.txt"}, "refused": False},
    ]


def test_each_run_of_the_client_names_the_position_of_its_envelope():
    commands = (
        command("--version"),
        command("companies search", {"query": "acme"}),
        command("filings index", RawRequest(data=b"not json"), envelope=None, exit_code=None),
        command("filings search", {"company": "1"}),
    )

    assert sec_rag_commands_of(commands) == [
        {"command": "--version", "request": None, "envelope": None},
        {"command": "companies search", "request": {"query": "acme"}, "envelope": 1},
        {"command": "filings index", "request": "not json", "envelope": None},
        {"command": "filings search", "request": {"company": "1"}, "envelope": 2},
    ]


def test_the_record_holds_the_calls_the_commands_the_instructions_and_the_day():
    recorded = trace(
        turn(skill_use()), commands=[command("companies search", {"query": "a"})]
    )

    record = agent_record(recorded, {"SKILL.md": "x"})

    assert len(record.tool_calls) == len(record.sec_rag_commands) == 1
    assert record.instructions == {"SKILL.md": "x"}
    assert record.session_date == WHEN.date()


def test_the_day_of_a_session_is_that_of_its_start_also_when_it_ends_after_midnight():
    # Starts at 23:59 and ends ten minutes later, on the next day.
    recorded = trace(turn(skill_use()), started_after=12 * 3600 - 60, wall_seconds=600)

    assert recorded.session.ended_at.date() == date(2026, 11, 30)
    assert session_date_of(recorded) == date(2026, 11, 29)


def test_the_instructions_are_the_skill_and_the_files_of_its_references(tmp_path):
    skill = tmp_path / "skills" / "sec-rag"
    (skill / "references").mkdir(parents=True)
    (skill / "SKILL.md").write_text("The skill.", encoding="utf-8")
    (skill / "references" / "b.md").write_text("B.", encoding="utf-8")
    (skill / "references" / "a.md").write_text("A.", encoding="utf-8")
    (skill / "references" / "image.png").write_bytes(b"\x89PNG")
    (tmp_path / "README.md").write_text("Not an instruction.", encoding="utf-8")

    assert tool_instructions(tmp_path) == {
        "SKILL.md": "The skill.",
        "references/a.md": "A.",
        "references/b.md": "B.",
    }


def test_the_recorded_instructions_of_a_run_are_read_back(tmp_path):
    instructions = {"SKILL.md": "The skill.", "references/a.md": "A."}
    (tmp_path / "instructions.json").write_text(
        json.dumps(instructions_document(instructions)), encoding="utf-8"
    )

    assert recorded_instructions(tmp_path) == instructions


def test_a_run_without_a_record_of_its_instructions_has_none(tmp_path):
    with pytest.raises(InvalidDocument, match="no record of its tool's instructions"):
        recorded_instructions(tmp_path)


@pytest.mark.parametrize(
    ("document", "field"),
    [
        ({"version": 1, "files": {"references/a.md": "A."}}, "files: must hold SKILL.md"),
        ({"version": 2, "files": {"SKILL.md": "x"}}, "version"),
        ({"version": 1, "files": {"SKILL.md": "x", "../SKILL.md": "y"}}, "files.../SKILL.md"),
    ],
)
def test_an_unusable_record_of_the_instructions_is_refused(tmp_path, document, field):
    (tmp_path / "instructions.json").write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(InvalidDocument) as failure:
        recorded_instructions(tmp_path)

    assert field in str(failure.value)


def test_only_an_answer_case_has_the_sourced_item_among_the_judges_prompts():
    prompts = judge_prompts([answer(), behaviour()])
    without_answer = judge_prompts([behaviour()])

    assert prompts["sourced"] == prompt_fingerprint("rubric_item", SOURCED_ITEM.criterion)
    assert "sourced" not in without_answer


def test_a_session_without_the_service_is_asked_only_the_invariants_that_need_no_envelopes():
    assert [item.item_id for item in invariant_rubric(with_service=False)] == ["answer_language"]
    assert invariant_rubric() == INVARIANT_RUBRIC
    assert invariant_rubric(with_service=True) == INVARIANT_RUBRIC


def test_the_agent_of_a_web_session_is_shown_its_web_calls_and_no_instructions():
    recorded = trace(
        turn(
            tool("web_search", "WebSearch", input={"query": "acme revenue"}),
            tool("web_fetch", "WebFetch", input={"url": "https://example.com/r"}),
            message("Revenue was 5 billion (example.com)."),
        ),
        layer="answer",
        case_id="A1",
        agent="claude-web",
    )

    record = agent_record(recorded, {})

    assert record.tool_calls == [
        {"tool": "WebSearch", "input": {"query": "acme revenue"}, "refused": False},
        {"tool": "WebFetch", "input": {"url": "https://example.com/r"}, "refused": False},
    ]
    assert (record.sec_rag_commands, record.instructions) == ([], {})
