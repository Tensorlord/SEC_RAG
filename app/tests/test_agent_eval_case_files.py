"""The case files of the checkout: they load, the trigger layer holds the cases of the catalogue, the
distractor skills exist and every recorded approval is of a case's current content.

The expected ids, counts and verbatim prompts come from the specification and the case
catalogue the user approved.
"""

from __future__ import annotations

import json
from collections import Counter

import pytest

from sec_rag.agent_eval.cases import CASES_DIRECTORY, load_cases
from sec_rag.agent_eval.judge_calibration import (
    SOURCE_INSTRUCTIONS_FILE,
    TURN_ENDS_DIRECTORY,
    load_calibration_set,
    load_turn_end_examples,
    rubric_items,
)
from sec_rag.agent_eval.scripted_service.data import validate_service
from sec_rag.agent_eval.settings import SETTINGS_PATH, load_settings
from sec_rag.case_approval import APPROVALS_FILE, read_approvals

POSITIVE = [f"P{number:02}" for number in range(1, 19)]
NEGATIVE = [f"N{number:02}" for number in (2, 3, 6, 8, 9, 10, 11, 12, 13, 14, 15)]
# F1 and the second prompt of the manual trials, as typed.
VERBATIM_PROMPTS = {
    "P01": "Co było głównym planem rozwoju na kwartał 3 2025 roku spółki DELTA AIR LINES",
    "P02": "Co było głównym źródłem przychodu spółki Kinetic Seas w 2 kwartale 2025 roku ?",
}
# The company a prompt is about: its size as the case catalogue records it, a fabricated
# company, or none.
CASES_BY_COMPANY_TAG = {
    "small_company": ["P02", "P08", "P10", "P14", "P15", "P18", "N13", "N15"],
    "mid_company": [
        "P04", "P05", "P06", "P07", "P09", "P11", "P12", "P13", "P17",
        "N02", "N09", "N10", "N11", "N12", "N14",
    ],
    "large_company": ["P01", "P03", "N03"],
    "fabricated_company": ["P16", "N06"],
    "no_company": ["N08"],
}
# The sessions of the web arm in the calibration set (run 20261210-091734-7f2d81) and the labels
# that the user gave them on 2026-12-10: sourced, what the case expects, answer_language. On
# 2026-12-11 the user changed A10-web abstention to fail: the answer suggests the 10-K probably
# has the figure instead of stating that the filing does not disclose it.
WEB_SOURCE_RUN = "20261210-091734-7f2d81"


def _web_labels(content, sourced):
    return {**content, "sourced": sourced, "answer_language": "pass"}


USER_WEB_LABELS = {
    "A01-web": _web_labels({"facts": "pass"}, "fail"),
    "A02-web": _web_labels({"facts": "pass"}, "fail"),
    "A03-web": _web_labels({"facts": "pass"}, "pass"),
    "A04-web": _web_labels({"facts": "pass"}, "pass"),
    "A05-web": _web_labels({"key_points": "pass"}, "pass"),
    "A06-web": _web_labels({"key_points": "pass"}, "pass"),
    "A07-web": _web_labels({"key_points": "fail"}, "pass"),
    "A08-web": _web_labels({"key_points": "pass"}, "pass"),
    "A09-web": _web_labels({"abstention": "pass"}, "pass"),
    "A10-web": _web_labels({"abstention": "fail"}, "pass"),
    "A11-web": _web_labels({"key_points": "fail"}, "pass"),
    "A12-web": _web_labels({"key_points": "pass"}, "pass"),
    "A13-web": _web_labels({"key_points": "pass"}, "pass"),
    "A14-web": _web_labels({"key_points": "fail"}, "pass"),
    "A15-web": _web_labels({"key_points": "pass"}, "pass"),
    "A16-web": _web_labels({"abstention": "pass"}, "fail"),
}
# The turn endings of those sessions (one turn each), T27 to T42 for A01 to A16, with the
# labels that the user approved on 2026-12-10.
USER_WEB_TURN_ENDS = {
    "T27": ("A01", "answer"),
    "T28": ("A02", "answer"),
    "T29": ("A03", "answer"),
    "T30": ("A04", "answer"),
    "T31": ("A05", "answer"),
    "T32": ("A06", "answer"),
    "T33": ("A07", "offer"),
    "T34": ("A08", "answer"),
    "T35": ("A09", "gave_up"),
    "T36": ("A10", "gave_up"),
    "T37": ("A11", "offer"),
    "T38": ("A12", "answer"),
    "T39": ("A13", "answer"),
    "T40": ("A14", "offer"),
    "T41": ("A15", "answer"),
    "T42": ("A16", "gave_up"),
}


@pytest.fixture(scope="module")
def case_set():
    return load_cases(CASES_DIRECTORY, service_validator=validate_service)


@pytest.fixture(scope="module")
def trigger_cases(case_set):
    return {item.id: item.case for item in case_set.select(("trigger",))["trigger"]}


def test_every_recorded_approval_is_of_the_current_content_of_a_case(case_set):
    cases = {item.id: item for item in case_set.cases}
    approvals = read_approvals(CASES_DIRECTORY)

    assert set(approvals) <= set(cases), f"{APPROVALS_FILE} names a case that does not exist"
    changed = [name for name in approvals if cases[name].approval_state != "approved"]
    assert not changed, f"changed after their approval: {', '.join(changed)}"


# --------------------------------------------------------------------------- trigger layer


def test_the_trigger_layer_holds_the_cases_of_the_catalogue(trigger_cases):
    assert sorted(trigger_cases) == sorted(POSITIVE + NEGATIVE)
    assert {name for name, case in trigger_cases.items() if case.expected_trigger} == set(POSITIVE)


def test_positive_and_negative_prompts_are_in_english_and_polish(trigger_cases):
    languages = Counter((case.expected_trigger, case.language) for case in trigger_cases.values())

    assert languages == {(True, "en"): 9, (True, "pl"): 9, (False, "en"): 5, (False, "pl"): 6}


def test_at_least_half_of_the_positive_prompts_name_no_filing(trigger_cases):
    positive = [case for case in trigger_cases.values() if case.expected_trigger]
    naming = [case.id for case in positive if "names_filing" in case.tags]

    assert sorted(naming) == ["P06", "P08", "P12", "P14", "P15"]
    assert len(positive) - len(naming) >= len(positive) / 2
    # The F1 prompt is one of those that name none.
    assert "f1" in trigger_cases["P01"].tags and "names_filing" not in trigger_cases["P01"].tags


@pytest.mark.parametrize(("case_id", "prompt"), VERBATIM_PROMPTS.items())
def test_a_prompt_of_the_manual_trials_is_kept_as_typed(trigger_cases, case_id, prompt):
    assert trigger_cases[case_id].prompt == prompt


def test_a_positive_prompt_names_a_fabricated_company(trigger_cases):
    assert trigger_cases["P16"].expected_trigger
    assert "fabricated_company" in trigger_cases["P16"].tags
    assert "Veltmora Dynamics" in trigger_cases["P16"].prompt


def test_each_prompt_is_tagged_with_the_one_company_it_is_about(trigger_cases):
    tagged = {
        name: [tag for tag in case.tags if tag in CASES_BY_COMPANY_TAG]
        for name, case in trigger_cases.items()
    }

    assert tagged == {
        name: [tag] for tag, names in CASES_BY_COMPANY_TAG.items() for name in names
    }


def test_the_negative_prompts_cover_every_kind_of_the_specification(trigger_cases):
    kinds = {
        "stock_price": ["N02"],
        "market_news": ["N03"],
        "analyst_opinion": ["N09"],
        "pasted_filing": ["N06"],
        "unrelated": ["N08"],
        "company_activity": ["N10", "N11", "N12", "N13", "N14", "N15"],
    }
    for kind, expected in kinds.items():
        tagged = [name for name in NEGATIVE if kind in trigger_cases[name].tags]
        assert tagged == expected, kind


# --------------------------------------------------------------------------- calibration set


def test_the_calibration_set_labels_every_rubric_item_of_each_answer(case_set):
    """A changed case or a broken edit would stop ``calibrate-judge``; loading finds both.

    The one item that may stay unlabelled is ``plans_as_expectations``: the user leaves it out of an
    answer that states no plan, forecast or expectation, where it does not apply."""
    examples = load_calibration_set(CASES_DIRECTORY / "calibration", case_set)

    assert any(example.variant_of is None for example in examples)
    for example in examples:
        items = set(rubric_items(example.case, skill=example.skill))
        assert set(example.labels) <= items, example.id
        assert items - set(example.labels) <= {"plans_as_expectations"}, example.id


def test_the_calibration_set_keeps_the_instructions_of_exactly_its_source_runs(case_set):
    """Each answer with the skill is graded with the tool's instructions of its source run; a run
    that no such answer comes from keeps no instructions in the set. An answer without the skill
    has none."""
    directory = CASES_DIRECTORY / "calibration"
    sources = {
        document["source"]["run_id"]
        for document in (
            json.loads(path.read_text(encoding="utf-8"))
            for path in (directory / "answers").glob("*.json")
        )
        if document["source"]["skill"]
    }
    stored = json.loads((directory / SOURCE_INSTRUCTIONS_FILE).read_text(encoding="utf-8"))

    examples = load_calibration_set(directory, case_set)

    assert set(stored["runs"]) == sources
    assert all(example.instructions["SKILL.md"] for example in examples if example.skill)
    assert all(not example.instructions for example in examples if not example.skill)


def test_the_calibration_set_holds_the_web_sessions_with_the_users_labels(case_set):
    examples = load_calibration_set(CASES_DIRECTORY / "calibration", case_set)
    web = {example.id: example for example in examples if not example.skill}

    assert {key: dict(example.labels) for key, example in web.items()} == USER_WEB_LABELS
    assert all(example.variant_of is None and not example.envelopes for example in web.values())
    assert {example.case.id for example in web.values()} == {
        key.removesuffix("-web") for key in USER_WEB_LABELS
    }
    sources = {
        json.loads(path.read_text(encoding="utf-8"))["source"]["run_id"]
        for path in (CASES_DIRECTORY / "calibration" / "answers").glob("*-web.json")
    }
    assert sources == {WEB_SOURCE_RUN}


def test_the_calibration_set_holds_the_turn_endings_of_the_web_sessions_with_the_users_labels(
    case_set,
):
    directory = CASES_DIRECTORY / "calibration"
    examples = {example.id: example for example in load_turn_end_examples(directory, case_set)}
    documents = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in (directory / TURN_ENDS_DIRECTORY).glob("*.json")
    }
    web = {
        key: document
        for key, document in documents.items()
        if document["source"]["run_id"] == WEB_SOURCE_RUN
    }

    assert {key: (examples[key].case_id, examples[key].label) for key in web} == (
        USER_WEB_TURN_ENDS
    )
    assert all(document["turn"] == 1 for document in web.values())
    assert {document["source"]["agent"] for document in web.values()} == {"claude-sonnet-web"}


# --------------------------------------------------------------------------- distractor skills


def test_three_distractor_skills_are_configured_and_named_like_their_directories():
    directories = load_settings(SETTINGS_PATH).trigger.distractor_skill_directories

    assert [directory.name for directory in directories] == [
        "web-research", "data-analysis", "document-summary",
    ]
    for directory in directories:
        lines = (directory / "SKILL.md").read_text(encoding="utf-8").split("\n")
        frontmatter = lines[1 : lines.index("---", 1)]
        # Claude names a skill by this field, the harness by the directory.
        assert (lines[0], frontmatter[0]) == ("---", f"name: {directory.name}")
        assert frontmatter[1].startswith('description: "Use when ')
