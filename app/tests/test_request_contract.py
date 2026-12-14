"""The exported request contract is the one the service validates with."""

from __future__ import annotations

import importlib.util
import json
import re
import uuid
from pathlib import Path

import pytest

from sec_rag.pipeline import application
from sec_rag.pipeline.application import InvalidRequest, request_contract

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACT_FILE = REPO_ROOT / "client" / "src" / "sec_rag_client" / "contract.json"
GENERATOR = REPO_ROOT / "app" / "scripts" / "export_request_contract.py"

COMMANDS = ["filings search", "catalog refresh", "filings index", "jobs status",
            "evidence search", "facts search"]
ACCESSION = "0000320193-23-000106"


def valid_value(name: str, spec: dict):
    """One value the field's contract allows, built from the contract alone."""
    if "enum" in spec:
        return spec["enum"][0]
    if spec["type"] == "boolean":
        return True
    if spec["type"] == "array":
        return [ACCESSION]
    if spec.get("format") == "uuid":
        return str(uuid.uuid4())
    return {"company": "AAPL", "period": "latest", "concept": "NetIncomeLoss"}.get(
        name, f"{name} value")


def valid_request(command: str) -> dict:
    fields = request_contract()["commands"][command]["fields"]
    return {name: valid_value(name, spec) for name, spec in fields.items()}


def load_generator():
    spec = importlib.util.spec_from_file_location("export_request_contract", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


COMPANY_COMMAND = "companies search"


def test_contract_covers_the_six_commands_and_companies_search_and_carries_a_version():
    contract = request_contract()
    assert sorted(contract["commands"]) == sorted([*COMMANDS, COMPANY_COMMAND])
    assert contract["version"] == 2


@pytest.mark.parametrize("command", COMMANDS)
def test_exported_fields_and_required_equal_the_service_tables(command):
    entry = request_contract()["commands"][command]
    assert set(entry["fields"]) == application._FIELDS[command]
    assert entry["required"] == list(application._REQUIRED_FIELDS[command])
    assert set(entry["required"]) <= set(entry["fields"])


@pytest.mark.parametrize("command", COMMANDS)
def test_the_complete_request_built_from_the_contract_is_valid(command):
    application._validate(command, valid_request(command))


@pytest.mark.parametrize("command", COMMANDS)
def test_removing_each_required_field_is_rejected(command):
    for field in request_contract()["commands"][command]["required"]:
        request = valid_request(command)
        del request[field]
        with pytest.raises(InvalidRequest, match="Required request fields are missing"):
            application._validate(command, request)


@pytest.mark.parametrize("command", COMMANDS)
def test_each_optional_field_is_accepted_alone_with_the_required_ones(command):
    entry = request_contract()["commands"][command]
    optional = set(entry["fields"]) - set(entry["required"])
    for field in optional:
        request = {name: value for name, value in valid_request(command).items()
                   if name in entry["required"] or name == field}
        application._validate(command, request)


@pytest.mark.parametrize("command", COMMANDS)
def test_a_field_outside_the_contract_is_rejected(command):
    request = {**valid_request(command), "unlisted": "x"}
    with pytest.raises(InvalidRequest, match="supported fields"):
        application._validate(command, request)


@pytest.mark.parametrize("command", COMMANDS)
def test_every_exported_enumeration_value_is_accepted_and_others_rejected(command):
    for name, spec in request_contract()["commands"][command]["fields"].items():
        if "enum" not in spec:
            continue
        for value in spec["enum"]:
            application._validate(command, {**valid_request(command), name: value})
        with pytest.raises(InvalidRequest):
            application._validate(command, {**valid_request(command), name: "10-K405"})


@pytest.mark.parametrize("command", COMMANDS)
def test_exported_types_match_what_the_service_rejects(command):
    fields = request_contract()["commands"][command]["fields"]
    wrong = {"string": 7, "boolean": "yes", "array": "not a list"}
    for name, spec in fields.items():
        with pytest.raises(InvalidRequest):
            application._validate(command, {**valid_request(command), name: wrong[spec["type"]]})
        if spec.get("non_blank"):
            with pytest.raises(InvalidRequest):
                application._validate(command, {**valid_request(command), name: "  "})
        if spec["type"] == "array":
            assert spec["min_items"] == 1 and spec["unique"] is True
            for bad in ([], [ACCESSION, ACCESSION], ["0000320193-23-00010"], [7]):
                with pytest.raises(InvalidRequest):
                    application._validate(command, {**valid_request(command), name: bad})


@pytest.mark.parametrize("command", COMMANDS)
def test_every_exported_string_pattern_is_the_rule_the_service_enforces(command):
    for name, spec in request_contract()["commands"][command]["fields"].items():
        if "pattern" not in spec:
            continue
        valid = valid_value(name, spec)
        assert re.fullmatch(spec["pattern"], valid)
        application._validate(command, {**valid_request(command), name: valid})
        for outside in (f"{valid} x", f"x:{valid}", f"1{valid}"):
            assert not re.fullmatch(spec["pattern"], outside)
            with pytest.raises(InvalidRequest):
                application._validate(command, {**valid_request(command), name: outside})


# --- facts search names the XBRL element; it reads no question text -------------------------------

FACTS = "facts search"


def facts_request(**changes):
    return {"company": "0000320193", "period": "FY2023", "concept": "NetIncomeLoss", **changes}


@pytest.mark.parametrize(
    "concept",
    ["NetIncomeLoss", "RevenueFromContractWithCustomerExcludingAssessedTax", "EarningsPerShareDiluted"],
)
def test_facts_search_accepts_an_xbrl_element_name(concept):
    application._validate(FACTS, facts_request(concept=concept))


@pytest.mark.parametrize(
    "concept",
    ["net income", "us-gaap:NetIncomeLoss", "Net Income", "zysk netto", "NetIncome(Loss)",
     "1NetIncomeLoss"],
)
def test_facts_search_refuses_a_concept_that_is_not_an_element_name_with_a_fixed_message(concept):
    with pytest.raises(InvalidRequest) as refused:
        application._validate(FACTS, facts_request(concept=concept))
    assert str(refused.value) == application.CONCEPT_MESSAGE
    assert concept not in str(refused.value)


def test_facts_search_without_a_concept_is_refused():
    request = facts_request()
    del request["concept"]
    with pytest.raises(InvalidRequest, match="Required request fields are missing"):
        application._validate(FACTS, request)


def test_facts_search_refuses_the_removed_question_field():
    with pytest.raises(InvalidRequest, match="supported fields"):
        application._validate(FACTS, facts_request(question="What was net income?"))
    request = facts_request(question="net income")
    del request["concept"]
    with pytest.raises(InvalidRequest):
        application._validate(FACTS, request)


def test_accession_and_uuid_rules_are_exported_for_the_fields_that_use_them():
    commands = request_contract()["commands"]
    pattern = commands["filings index"]["fields"]["accessions"]["items"]["pattern"]
    assert re.fullmatch(pattern, ACCESSION)
    assert not re.fullmatch(pattern, ACCESSION + "0")
    assert not re.fullmatch(pattern, "x" + ACCESSION)
    assert commands["jobs status"]["fields"]["job_id"]["format"] == "uuid"
    with pytest.raises(InvalidRequest, match="UUID"):
        application._validate("jobs status", {"job_id": "not-a-uuid", "operation_id": "op"})


def test_a_field_without_a_contract_rule_is_an_error(monkeypatch):
    monkeypatch.setitem(application._FIELDS, "jobs status",
                        application._FIELDS["jobs status"] | {"new_field"})
    with pytest.raises(ValueError, match="new_field"):
        request_contract()


def test_the_shipped_contract_file_equals_the_function_output():
    assert json.loads(CONTRACT_FILE.read_text(encoding="utf-8")) == request_contract()


def test_the_shipped_contract_file_is_what_the_generator_writes():
    assert CONTRACT_FILE.read_bytes() == load_generator().render_contract().encode("utf-8"), (
        "contract.json is stale: run `python app/scripts/export_request_contract.py`")


# --- companies search -----------------------------------------------------------------------------
# The generic differential tests above state their messages ("Required request fields are
# missing", "supported fields") and stay on the six commands: companies search never produces
# those texts. Its own rules are held against the exported contract here.

def test_companies_search_exports_one_required_string_query_with_a_maximum_length_of_200():
    entry = request_contract()["commands"][COMPANY_COMMAND]
    assert entry["required"] == ["query"]
    assert entry["fields"] == {"query": {"type": "string", "non_blank": True, "max_length": 200}}
    assert application._FIELDS[COMPANY_COMMAND] == {"query"}
    assert application._REQUIRED_FIELDS[COMPANY_COMMAND] == ("query",)


def test_the_complete_companies_search_request_built_from_the_contract_is_valid():
    application._validate(COMPANY_COMMAND, valid_request(COMPANY_COMMAND))


def test_the_exported_maximum_length_is_the_boundary_the_service_enforces():
    limit = request_contract()["commands"][COMPANY_COMMAND]["fields"]["query"]["max_length"]
    application._validate(COMPANY_COMMAND, {"query": "a" * limit})
    with pytest.raises(InvalidRequest):
        application._validate(COMPANY_COMMAND, {"query": "a" * (limit + 1)})


def test_every_exported_maximum_length_is_the_boundary_the_service_enforces():
    for command, entry in request_contract()["commands"].items():
        for name, spec in entry["fields"].items():
            if "max_length" not in spec:
                continue
            application._validate(command, {**valid_request(command), name: "a" * spec["max_length"]})
            with pytest.raises(InvalidRequest):
                application._validate(
                    command, {**valid_request(command), name: "a" * (spec["max_length"] + 1)})


def test_the_exported_contract_of_companies_search_rejects_what_it_says_it_rejects():
    for bad in ("", "   ", 7, None, ["x"]):
        with pytest.raises(InvalidRequest):
            application._validate(COMPANY_COMMAND, {"query": bad})
    with pytest.raises(InvalidRequest):
        application._validate(COMPANY_COMMAND, {})
    with pytest.raises(InvalidRequest):
        application._validate(COMPANY_COMMAND, {**valid_request(COMPANY_COMMAND), "unlisted": "x"})


def test_a_companies_search_field_without_a_contract_rule_is_an_error(monkeypatch):
    monkeypatch.setitem(application._FIELDS, COMPANY_COMMAND, {"query", "new_field"})
    with pytest.raises(ValueError, match="new_field"):
        request_contract()
