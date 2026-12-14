"""The review document of the cases and the recording of the user's approvals."""

from __future__ import annotations

import json
from datetime import date

import pytest

from sec_rag.agent_eval.case_review import record_approvals, render_review
from sec_rag.agent_eval.cases import CaseError, load_cases
from tests.test_agent_eval_cases import (
    answer_case,
    approval_of,
    behaviour_case,
    content_sha256,
    fact,
    trigger_case,
    write_cases,
)

TODAY = date(2026, 11, 27)


def approvals_of(directory):
    return json.loads((directory / "approvals.json").read_text(encoding="utf-8"))


def test_approving_writes_exactly_the_named_cases(tmp_path):
    first, second, third = trigger_case(), trigger_case(id="T2"), behaviour_case()
    directory = write_cases(tmp_path / "cases", trigger=[first, second], behaviour=[third])

    record_approvals(directory, load_cases(directory), ["T2", "B1"], TODAY)

    assert approvals_of(directory) == {
        "version": 1,
        "approvals": {
            "B1": {"date": "2026-11-27", "content_sha256": content_sha256(third)},
            "T2": {"date": "2026-11-27", "content_sha256": content_sha256(second)},
        },
    }
    assert [(item.id, item.gates) for item in load_cases(directory).cases] == [
        ("T1", False),
        ("T2", True),
        ("B1", True),
    ]


def test_approving_keeps_the_other_records_unchanged(tmp_path):
    first, second = trigger_case(), trigger_case(id="T2")
    stale = {"date": "2026-01-02", "content_sha256": "0" * 64}
    approvals = approval_of(first)
    approvals["approvals"]["T2"] = stale
    approvals["approvals"]["removed-case"] = stale
    directory = write_cases(tmp_path / "cases", trigger=[first, second], approvals=approvals)

    record_approvals(directory, load_cases(directory), ["T1"], TODAY)

    written = approvals_of(directory)["approvals"]
    assert written["T1"]["date"] == "2026-11-27"
    assert written["T2"] == written["removed-case"] == stale


@pytest.mark.parametrize("identifiers", [["T1", "T9"], []], ids=["unknown-id", "no-id"])
def test_nothing_is_written_unless_every_named_case_exists(tmp_path, identifiers):
    directory = write_cases(tmp_path / "cases", trigger=[trigger_case()])

    with pytest.raises(CaseError):
        record_approvals(directory, load_cases(directory), identifiers, TODAY)

    assert not (directory / "approvals.json").exists()


def test_the_review_shows_everything_the_approval_covers(tmp_path):
    behaviour = behaviour_case(
        prompt="Co spółka Acme zaplanowała?",
        replies=["I mean Acme Holdings Inc."],
        service={"companies": [{"name": "Acme Holdings Inc."}]},
        gating=False,
        known_gap="issue-20",
        facts=[fact(value="4711000", description="Net income")],
    )
    trigger = trigger_case(tags=["fabricated_company"])
    answer = answer_case()
    directory = write_cases(
        tmp_path / "cases",
        trigger=[trigger],
        behaviour=[behaviour],
        answers=[answer],
        approvals=approval_of(behaviour),
    )

    text = render_review(load_cases(directory).cases)

    for shown in (
        "Co spółka Acme zaplanowała?",
        "I mean Acme Holdings Inc.",
        '"name": "Acme Holdings Inc."',
        "issue-20",
        '"kind": "command_order"',
        '"value": "4711000"',
        "fabricated_company",
        "What did Acme Holdings plan for the third quarter?",
        "What was Acme's revenue in fiscal 2023?",
        '"value": "96995000000"',
        content_sha256(trigger),
        content_sha256(behaviour),
        content_sha256(answer),
    ):
        assert shown in text


def section(text, identifier):
    return text.split(f"### {identifier}\n", 1)[1].split("\n### ", 1)[0]


def test_the_review_states_the_approval_state_of_each_case(tmp_path):
    approved, edited, new = trigger_case(), trigger_case(id="T2"), trigger_case(id="T3")
    approvals = approval_of(approved, edited)
    directory = write_cases(
        tmp_path / "cases",
        trigger=[approved, trigger_case(id="T2", prompt="Another prompt?"), new],
        approvals=approvals,
    )

    text = render_review(load_cases(directory).cases)

    assert "Approval: approved on 2026-11-26" in section(text, "T1")
    assert "Approval: changed after the approval of 2026-11-26" in section(text, "T2")
    assert "Approval: never approved" in section(text, "T3")


def test_case_text_cannot_break_out_of_its_block(tmp_path):
    prompt = "before\n```\n# not a heading\n````\nafter"
    directory = write_cases(tmp_path / "cases", trigger=[trigger_case(prompt=prompt)])

    text = render_review(load_cases(directory).cases)

    assert f"`````text\n{prompt}\n`````" in text
