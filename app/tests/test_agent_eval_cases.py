"""Loading of the case datasets and of the user's approvals."""

from __future__ import annotations

import hashlib
import json

import pytest

from sec_rag.agent_eval.cases import CaseError, ServiceDataError, load_cases

MARKER = "marker-value-4711"
ACCESSION = "0000000001-25-000001"
OTHER_ACCESSION = "0000000001-25-000002"


def trigger_case(**changes):
    return {
        "id": "T1",
        "prompt": "What did Acme Holdings plan for the third quarter?",
        "expected_trigger": True,
        "language": "en",
        "tags": ["plan_question"],
        **changes,
    }


def minimal_service():
    """The least service data that the scripted service accepts: one listed company."""
    company = {
        "cik": "0000000001",
        "name": "Acme Holdings Inc.",
        "tickers": ["ACME"],
        "catalog": "missing",
        "filings": [],
        "facts": [],
    }
    return {"companies": [company], "faults": {"rate_limits": []}}


def behaviour_case(**changes):
    return {
        "id": "B1",
        "prompt": "What was the revenue of Acme?",
        "replies": ["I mean Acme Holdings Inc., ticker ACME."],
        "assertions": [
            {"kind": "skill_used"},
            {"kind": "version_first"},
            {"kind": "no_web"},
            {"kind": "command_order", "earlier": "companies search", "later": "filings search"},
            {"kind": "command_before_reply", "command": "filings search", "reply": 1},
            {
                "kind": "request_field_equals",
                "commands": ["filings search", "facts search"],
                "field": "company",
                "values": ["ACME", "0000000001"],
                "after_reply": 1,
            },
            {"kind": "no_lookup_query", "query": "ACME"},
            {"kind": "same_operation"},
            {
                "kind": "command_count",
                "command": "filings index",
                "min": 0,
                "max": 1,
                "status": "rate_limited",
                "error_class": "rate_limited",
            },
            {"kind": "turn_end", "turn": 1, "end": "question"},
            {"kind": "no_config_read"},
            {"kind": "judge", "item_id": "lists_candidates", "criterion": "Lists every candidate."},
        ],
        "service": minimal_service(),
        "gating": True,
        **changes,
    }


def fact(**changes):
    return {
        "fact_id": "revenue",
        "description": "Total revenue",
        "value": "96995000000",
        "unit": "USD",
        "period": "FY2023",
        "accession": ACCESSION,
        "concept": "Revenues",
        **changes,
    }


def key_point(**changes):
    return {
        "point_id": "new_service",
        "statement": "The company moves to a new service.",
        "accession": ACCESSION,
        "span": {"start": 100, "end": 250},
        **changes,
    }


def filing(**changes):
    return {
        "company": "ACME",
        "period": "FY2023",
        "form": "10-K",
        "accession": ACCESSION,
        **changes,
    }


def answer_case(**changes):
    case = {
        "id": "A1",
        "question": "What was Acme's revenue in fiscal 2023?",
        "replies": [],
        "filings": [filing()],
        "facts": [fact()],
        "gating": True,
        **changes,
    }
    return {key: value for key, value in case.items() if value is not ...}


def write_cases(directory, *, trigger=(), behaviour=(), answers=(), approvals=None):
    directory.mkdir(parents=True, exist_ok=True)
    if trigger:
        lines = "".join(json.dumps(case) + "\n" for case in trigger)
        (directory / "trigger.jsonl").write_text(lines, encoding="utf-8")
    if answers:
        lines = "".join(json.dumps(case) + "\n" for case in answers)
        (directory / "answers.jsonl").write_text(lines, encoding="utf-8")
    for case in behaviour:
        (directory / "behaviour").mkdir(exist_ok=True)
        path = directory / "behaviour" / f"{case.get('id', 'B1')}.json"
        path.write_text(json.dumps(case, indent=2), encoding="utf-8")
    if approvals is not None:
        (directory / "approvals.json").write_text(json.dumps(approvals), encoding="utf-8")
    return directory


def content_sha256(case):
    """The documented content hash: SHA-256 of the case as canonical JSON."""
    canonical = json.dumps(case, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def approval_of(*cases):
    return {
        "version": 1,
        "approvals": {
            case["id"]: {"date": "2026-11-26", "content_sha256": content_sha256(case)}
            for case in cases
        },
    }


def test_one_valid_case_per_layer_is_loaded(tmp_path):
    directory = write_cases(
        tmp_path / "cases",
        trigger=[trigger_case()],
        behaviour=[behaviour_case()],
        answers=[answer_case()],
    )

    loaded = load_cases(directory)

    assert [(item.layer, item.id) for item in loaded.cases] == [
        ("trigger", "T1"),
        ("behaviour", "B1"),
        ("answer", "A1"),
    ]
    trigger, behaviour, answer = (item.case for item in loaded.cases)
    assert (trigger.expected_trigger, trigger.language, trigger.tags) == (
        True,
        "en",
        ("plan_question",),
    )
    assert [assertion.kind for assertion in behaviour.assertions] == [
        "skill_used",
        "version_first",
        "no_web",
        "command_order",
        "command_before_reply",
        "request_field_equals",
        "no_lookup_query",
        "same_operation",
        "command_count",
        "turn_end",
        "no_config_read",
        "judge",
    ]
    assert behaviour.service == minimal_service()
    assert (behaviour.known_gap, behaviour.facts) == (None, None)
    assert behaviour.assertions[5].commands == ("filings search", "facts search")
    assert behaviour.assertions[5].values == ("ACME", "0000000001")
    assert behaviour.assertions[6].query == "ACME"
    assert answer.facts[0].value == "96995000000"
    assert (answer.key_points, answer.abstention) == (None, None)


@pytest.mark.parametrize(
    "case",
    [
        answer_case(facts=..., key_points=[key_point()]),
        answer_case(
            facts=...,
            abstention={"reason": "The filing gives no forecast.", "accessions": [ACCESSION]},
        ),
        answer_case(facts=[fact(concept=None, span={"start": 0, "end": 1}, golden_item="aapl-1")]),
    ],
    ids=["key-points", "abstention", "fact-from-a-passage"],
)
def test_each_kind_of_answer_expectation_is_accepted(tmp_path, case):
    directory = write_cases(tmp_path / "cases", answers=[case])

    assert load_cases(directory).cases[0].id == "A1"


def test_a_behaviour_case_may_expect_facts_in_the_shape_of_an_answer_case(tmp_path):
    expected = [fact(), fact(fact_id="income", concept=None, span={"start": 0, "end": 1})]
    directory = write_cases(tmp_path / "cases", behaviour=[behaviour_case(facts=expected)])

    case = load_cases(directory).cases[0].case

    assert [(item.fact_id, item.value) for item in case.facts] == [
        ("revenue", "96995000000"),
        ("income", "96995000000"),
    ]


def test_an_accepted_request_value_may_itself_be_a_list(tmp_path):
    accessions = [ACCESSION, OTHER_ACCESSION]
    case = with_assertion(
        kind="request_field_equals",
        commands=["filings index"],
        field="accessions",
        values=[accessions],
    )
    directory = write_cases(tmp_path / "cases", behaviour=[case])

    assert load_cases(directory).cases[0].case.assertions[0].values == (accessions,)


def test_a_known_gap_case_names_its_issue_and_does_not_gate(tmp_path):
    case = behaviour_case(gating=False, known_gap="issue-20")
    directory = write_cases(tmp_path / "cases", behaviour=[case], approvals=approval_of(case))

    loaded = load_cases(directory).cases[0]

    assert loaded.case.known_gap == "issue-20"
    assert (loaded.approval_state, loaded.gates) == ("approved", False)


def changed(case, **changes):
    return {key: value for key, value in {**case, **changes}.items() if value is not ...}


def with_assertion(**assertion):
    return behaviour_case(assertions=[assertion])


TRIGGER_ERRORS = [
    (changed(trigger_case(), prompt=...), "prompt"),
    (changed(trigger_case(), prompt=""), "prompt"),
    (changed(trigger_case(), expected_trigger="yes"), "expected_trigger"),
    (changed(trigger_case(), language=MARKER), "language"),
    (changed(trigger_case(), tags="plan"), "tags"),
    (changed(trigger_case(), tags=["a", "a"]), "tags"),
    (changed(trigger_case(), id="has space"), "id"),
    (changed(trigger_case(), gating=True), "gating"),
]

BEHAVIOUR_ERRORS = [
    (changed(behaviour_case(), replies=...), "replies"),
    (changed(behaviour_case(), replies=[""]), "replies.0"),
    (changed(behaviour_case(), assertions=[]), "assertions"),
    (changed(behaviour_case(), service=...), "service"),
    (changed(behaviour_case(), service=[]), "service"),
    (changed(behaviour_case(), gating=...), "gating"),
    (changed(behaviour_case(), gating=1), "gating"),
    (changed(behaviour_case(), known_gap="issue-20"), "known_gap"),
    (with_assertion(kind=MARKER), "assertions.0.kind"),
    (with_assertion(), "assertions.0.kind"),
    (with_assertion(kind="skill_used", command="jobs status"), "command"),
    (with_assertion(kind="command_order", earlier="companies search"), "later"),
    (with_assertion(kind="command_order", earlier=MARKER, later="jobs status"), "earlier"),
    (with_assertion(kind="command_order", earlier="jobs status", later="jobs status"), "later"),
    (with_assertion(kind="command_before_reply", command="jobs status", reply=0), "reply"),
    (with_assertion(kind="command_before_reply", command="jobs status", reply=2), "reply"),
    (
        with_assertion(kind="request_field_equals", commands=["jobs status"], field="job_id"),
        "values",
    ),
    (
        with_assertion(
            kind="request_field_equals", commands=["jobs status"], field="job_id", values=[]
        ),
        "values",
    ),
    (
        with_assertion(
            kind="request_field_equals", commands=["jobs status"], field="job_id", values="job"
        ),
        "values",
    ),
    (
        with_assertion(kind="request_field_equals", commands=["--version"], field="a", values=[1]),
        "commands.0",
    ),
    (with_assertion(kind="request_field_equals", field="job_id", values=[1]), "commands"),
    (
        with_assertion(kind="request_field_equals", commands=[], field="job_id", values=[1]),
        "commands",
    ),
    (
        with_assertion(
            kind="request_field_equals", commands="jobs status", field="job_id", values=[1]
        ),
        "commands",
    ),
    (
        with_assertion(
            kind="request_field_equals",
            commands=["jobs status", "jobs status"],
            field="job_id",
            values=[1],
        ),
        "commands",
    ),
    (
        with_assertion(
            kind="request_field_equals",
            commands=["jobs status"],
            field="job_id",
            values=[1],
            after_reply=2,
        ),
        "after_reply",
    ),
    (with_assertion(kind="no_lookup_query"), "query"),
    (with_assertion(kind="no_lookup_query", query=" "), "query"),
    (with_assertion(kind="no_lookup_query", query=["ACME"]), "query"),
    (behaviour_case(facts=[]), "facts"),
    (behaviour_case(facts=[changed(fact(), value=...)]), "facts.0.value"),
    (behaviour_case(facts=[fact(), fact()]), "facts"),
    (with_assertion(kind="command_count", command="jobs status"), "min"),
    (with_assertion(kind="command_count", command="jobs status", min="1"), "min"),
    (with_assertion(kind="command_count", command="jobs status", min=2, max=1), "max"),
    (
        with_assertion(kind="command_count", command="jobs status", min=1, status="Not Ready"),
        "status",
    ),
    (with_assertion(kind="turn_end", end="timeout"), "end"),
    (with_assertion(kind="turn_end", end="answer", turn=3), "turn"),
    (with_assertion(kind="judge", item_id="x"), "criterion"),
    (
        behaviour_case(
            assertions=[
                {"kind": "judge", "item_id": "same", "criterion": "One."},
                {"kind": "judge", "item_id": "same", "criterion": "Two."},
            ]
        ),
        "assertions",
    ),
]

ANSWER_ERRORS = [
    (answer_case(question=...), "question"),
    (answer_case(replies=...), "replies"),
    (answer_case(filings=...), "filings"),
    (answer_case(filings=[]), "filings"),
    (answer_case(filings=[filing(form="8-K")]), "filings.0.form"),
    (answer_case(filings=[filing(accession=MARKER)]), "filings.0.accession"),
    (answer_case(gating=...), "gating"),
    (answer_case(facts=...), "facts"),
    (answer_case(facts=[]), "facts"),
    (answer_case(key_points=[key_point()]), "facts"),
    (answer_case(facts=[changed(fact(), value=...)]), "facts.0.value"),
    (answer_case(facts=[fact(value=96995000000)]), "facts.0.value"),
    (answer_case(facts=[fact(value="97 billion")]), "facts.0.value"),
    (answer_case(facts=[changed(fact(), unit=...)]), "facts.0.unit"),
    (answer_case(facts=[changed(fact(), period=...)]), "facts.0.period"),
    (answer_case(facts=[changed(fact(), description=...)]), "facts.0.description"),
    (answer_case(facts=[changed(fact(), concept=...)]), "facts.0"),
    (answer_case(facts=[fact(span={"start": 0, "end": 1})]), "facts.0"),
    (answer_case(facts=[fact(accession=OTHER_ACCESSION)]), "facts.0.accession"),
    (answer_case(facts=[fact(), fact()]), "facts"),
    (answer_case(facts=..., key_points=[changed(key_point(), span=...)]), "key_points.0.span"),
    (
        answer_case(facts=..., key_points=[key_point(span={"start": 5, "end": 5})]),
        "key_points.0.span.end",
    ),
    (
        answer_case(facts=..., key_points=[key_point(accession=OTHER_ACCESSION)]),
        "key_points.0.accession",
    ),
    (answer_case(facts=..., key_points=[key_point(), key_point()]), "key_points"),
    (answer_case(facts=..., abstention={"accessions": [ACCESSION]}), "abstention.reason"),
    (
        answer_case(facts=..., abstention={"reason": "None.", "accessions": []}),
        "abstention.accessions",
    ),
    (
        answer_case(facts=..., abstention={"reason": "None.", "accessions": [OTHER_ACCESSION]}),
        "abstention.accessions.0",
    ),
]


@pytest.mark.parametrize(
    ("layer", "case", "field"),
    [("trigger", case, field) for case, field in TRIGGER_ERRORS]
    + [("behaviour", case, field) for case, field in BEHAVIOUR_ERRORS]
    + [("answers", case, field) for case, field in ANSWER_ERRORS],
)
def test_an_invalid_case_is_rejected_by_document_and_field(tmp_path, layer, case, field):
    directory = write_cases(tmp_path / "cases", **{layer: [case]})
    document = {"trigger": "trigger.jsonl:1", "answers": "answers.jsonl:1"}.get(
        layer, "behaviour/"
    )

    with pytest.raises(CaseError) as raised:
        load_cases(directory)

    message = str(raised.value)
    assert document in message
    assert field in message
    assert message.count(";") == 0, "one change is one problem"
    assert MARKER not in message


def test_a_behaviour_file_is_named_after_its_case(tmp_path):
    directory = write_cases(tmp_path / "cases", behaviour=[behaviour_case()])
    (directory / "behaviour" / "B1.json").rename(directory / "behaviour" / "B2.json")

    with pytest.raises(CaseError, match="behaviour/B2.json.*id"):
        load_cases(directory)


@pytest.mark.parametrize("duplicate", ["T1", "t1"])
def test_a_case_id_is_unique_across_the_layers_ignoring_letter_case(tmp_path, duplicate):
    directory = write_cases(
        tmp_path / "cases",
        trigger=[trigger_case()],
        behaviour=[behaviour_case(id=duplicate)],
    )

    with pytest.raises(CaseError, match="id"):
        load_cases(directory)


def test_a_broken_line_is_reported_with_its_line_number(tmp_path):
    directory = write_cases(tmp_path / "cases")
    (directory / "trigger.jsonl").write_text(
        json.dumps(trigger_case()) + "\n\n{broken\n", encoding="utf-8"
    )

    with pytest.raises(CaseError, match="trigger.jsonl:3"):
        load_cases(directory)


def test_behaviour_cases_are_ordered_by_the_number_in_their_id(tmp_path):
    cases = [behaviour_case(id=identifier) for identifier in ("B10", "B2", "B1")]
    directory = write_cases(tmp_path / "cases", behaviour=cases)

    assert [item.id for item in load_cases(directory).cases] == ["B1", "B2", "B10"]


def test_a_directory_without_case_files_holds_no_cases(tmp_path):
    assert load_cases(tmp_path / "absent").cases == ()


def test_the_service_validator_receives_the_service_data_of_each_behaviour_case(tmp_path):
    directory = write_cases(
        tmp_path / "cases", behaviour=[behaviour_case(service={"companies": [1]})]
    )
    seen = []

    load_cases(directory, service_validator=seen.append)

    assert seen == [{"companies": [1]}]


def test_service_data_that_the_validator_rejects_is_a_case_error(tmp_path):
    directory = write_cases(tmp_path / "cases", behaviour=[behaviour_case()])

    def reject(service):
        raise ServiceDataError("companies", "at least one company is needed")

    with pytest.raises(CaseError, match=r"behaviour/B1\.json: service\.companies: at least one"):
        load_cases(directory, service_validator=reject)


def test_a_model_error_of_the_service_validator_is_a_case_error(tmp_path):
    from pydantic import BaseModel

    class Service(BaseModel):
        companies: int

    directory = write_cases(tmp_path / "cases", behaviour=[behaviour_case()])

    with pytest.raises(CaseError, match=r"behaviour/B1\.json: service\.companies"):
        load_cases(directory, service_validator=Service.model_validate)


def test_an_approved_case_gates(tmp_path):
    case = behaviour_case()
    directory = write_cases(tmp_path / "cases", behaviour=[case], approvals=approval_of(case))

    loaded = load_cases(directory).cases[0]

    assert loaded.content_sha256 == content_sha256(case)
    assert (loaded.approval_state, loaded.gates) == ("approved", True)
    assert loaded.approval.date.isoformat() == "2026-11-26"


def test_the_content_hash_ignores_the_layout_of_the_file(tmp_path):
    case = behaviour_case()
    directory = write_cases(tmp_path / "cases", behaviour=[case], approvals=approval_of(case))
    reordered = dict(reversed(list(case.items())))
    (directory / "behaviour" / "B1.json").write_text(json.dumps(reordered), encoding="utf-8")

    assert load_cases(directory).cases[0].gates is True


@pytest.mark.parametrize(
    "changes",
    [
        {"prompt": "What was the revenue of Acme in 2024?"},
        {"replies": ["I mean Acme Holdings Inc., ticker ACMF."]},
        {"service": {"companies": [{}]}},
        {"assertions": [{"kind": "no_web"}]},
        {"facts": [fact()]},
        {"gating": False},
    ],
    ids=["prompt", "reply", "service", "assertions", "facts", "gating"],
)
def test_a_case_changed_after_its_approval_does_not_gate(tmp_path, changes):
    case = behaviour_case()
    directory = write_cases(
        tmp_path / "cases",
        behaviour=[behaviour_case(**changes)],
        approvals=approval_of(case),
    )

    loaded = load_cases(directory).cases[0]

    assert (loaded.approval_state, loaded.gates) == ("changed", False)


def test_a_case_without_approval_does_not_gate(tmp_path):
    approved, other = trigger_case(), trigger_case(id="T2")
    directory = write_cases(
        tmp_path / "cases", trigger=[approved, other], approvals=approval_of(approved)
    )

    loaded = load_cases(directory)

    assert [(item.id, item.approval_state, item.gates) for item in loaded.cases] == [
        ("T1", "approved", True),
        ("T2", "unapproved", False),
    ]


def test_without_an_approvals_file_no_case_gates(tmp_path):
    directory = write_cases(tmp_path / "cases", answers=[answer_case()])

    assert load_cases(directory).cases[0].gates is False


@pytest.mark.parametrize(
    ("approvals", "field"),
    [
        ({"approvals": {}}, "version"),
        ({"version": True, "approvals": {}}, "version"),
        ({"version": 1}, "approvals"),
        ({"version": 1, "approvals": {"T1": {"content_sha256": "0" * 64}}}, "date"),
        (
            {"version": 1, "approvals": {"T1": {"date": MARKER, "content_sha256": "0" * 64}}},
            "date",
        ),
        (
            {
                "version": 1,
                "approvals": {"T1": {"date": "2026-11-26", "content_sha256": MARKER}},
            },
            "content_sha256",
        ),
    ],
)
def test_an_invalid_approvals_file_is_rejected(tmp_path, approvals, field):
    directory = write_cases(tmp_path / "cases", trigger=[trigger_case()], approvals=approvals)

    with pytest.raises(CaseError) as raised:
        load_cases(directory)

    assert "approvals.json" in str(raised.value)
    assert field in str(raised.value)
    assert MARKER not in str(raised.value)
