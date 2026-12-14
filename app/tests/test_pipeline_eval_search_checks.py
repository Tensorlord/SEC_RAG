"""Search checks compare each answer with the case, field by field."""

from __future__ import annotations

import json

import pytest

from sec_rag.pipeline_eval.cases import FactsCase
from sec_rag.pipeline_eval.search_checks import run_search_checks, summarize_checks
from tests.pipeline_eval_service_support import (
    CIK_A,
    FakeClock,
    FakeEvents,
    FakeService,
    answer,
    client_for,
    loaded,
    loaded_companies,
    loaded_facts,
    loaded_filings,
    loaded_retrieval,
)
from tests.pipeline_eval_support import ACCESSION_A, ACCESSION_B, facts_case


def envelope(status: str, body: dict) -> bytes:
    return json.dumps({"version": 1, "status": status, "body": body,
                       "error_class": None}).encode()


def check(tmp_path, cases, configure=lambda service: None, **options):
    clock = FakeClock()
    service = FakeService(clock, FakeEvents())
    configure(service)
    client = client_for(service, clock, tmp_path, **options)
    return service, run_search_checks(client, cases)


def fact(**changes):
    return {"concept": "Revenues", "unit": "USD", "end_date": "2024-12-31",
            "value": "200000000", "accession": ACCESSION_A} | changes


def set_facts(*facts):
    def configure(service):
        service.facts = {"facts": list(facts)}
    return configure


def mismatches(run):
    return [(m.field, m.expected, m.actual) for m in run.results[0].mismatches]


# ---------------------------------------------------------------- facts


def test_a_facts_answer_equal_to_the_case_passes(tmp_path):
    _, run = check(tmp_path, [loaded_facts()], set_facts(fact()))

    assert run.results[0].passed
    assert run.stopped is None


def test_the_value_is_compared_as_a_number_so_a_trailing_zero_is_not_a_difference(tmp_path):
    _, run = check(tmp_path, [loaded_facts()], set_facts(fact(value=200000000.0)))

    assert run.results[0].passed


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"value": "200000001"}, ("value", "200000000", "200000001")),
        ({"end_date": "2023-12-31"}, ("period_end", "2024-12-31", "2023-12-31")),
        ({"accession": ACCESSION_B}, ("accession", ACCESSION_A, ACCESSION_B)),
        ({"unit": "EUR"}, ("unit", "USD", "EUR")),
    ],
    ids=["value", "period end", "accession", "unit"],
)
def test_a_fact_that_differs_names_the_field_and_both_values(tmp_path, changes, expected):
    _, run = check(tmp_path, [loaded_facts()], set_facts(fact(**changes)))

    assert mismatches(run) == [expected]
    assert run.results[0].mismatches[0].describe() == (
        f"{expected[0]}: expected {expected[1]}, got {expected[2]}")


def test_one_wrong_field_does_not_hide_another(tmp_path):
    _, run = check(tmp_path, [loaded_facts()],
                   set_facts(fact(value="1", accession=ACCESSION_B)))

    assert [m[0] for m in mismatches(run)] == ["value", "accession"]


def test_the_period_start_is_compared_only_when_the_answer_states_one(tmp_path):
    case = loaded_facts()  # the period starts on 2024-01-01

    _, without = check(tmp_path, [case], set_facts(fact()))
    _, with_start = check(tmp_path, [case], set_facts(fact(start_date="2024-04-01")))

    assert without.results[0].passed
    assert mismatches(with_start) == [("period_start", "2024-01-01", "2024-04-01")]


def loaded_facts_expecting(status: str, reason: str):
    content = {k: v for k, v in facts_case().items() if k != "expected_fact"}
    return loaded(FactsCase, content | {"expected_status": status, "expected_reason": reason},
                  "facts")


def test_a_facts_case_that_expects_a_status_compares_status_and_reason(tmp_path):
    def configure(service):
        service.script["facts search"] = [lambda request: answer(
            200, envelope("needs_user_choice", {"reason": "period_required"}))]

    case = loaded_facts_expecting("needs_user_choice", "company_not_resolved")
    _, run = check(tmp_path, [case], configure)

    assert mismatches(run) == [("reason", "company_not_resolved", "period_required")]


def test_an_answer_that_is_not_ok_is_a_status_mismatch_before_any_field(tmp_path):
    def configure(service):
        service.script["facts search"] = [lambda request: answer(
            200, envelope("no_match", {"facts": []}))]

    _, run = check(tmp_path, [loaded_facts()], configure)

    assert mismatches(run) == [("status", "ok", "no_match")]


def test_a_fact_in_no_unit_of_the_case_lists_the_units_found(tmp_path):
    _, run = check(tmp_path, [loaded_facts()], set_facts(fact(unit="EUR"), fact(unit="shares")))

    assert mismatches(run) == [("unit", "USD", "EUR, shares")]


# ---------------------------------------------------------------- filings


def test_a_filings_answer_with_the_expected_bundle_passes(tmp_path):
    _, run = check(tmp_path, [loaded_filings()])

    assert run.results[0].passed


def test_a_different_bundle_is_reported_with_both_lists(tmp_path):
    case = loaded_filings(expected_bundles=[[ACCESSION_B, ACCESSION_A]])

    _, run = check(tmp_path, [case])

    assert mismatches(run) == [
        ("bundles", f"{ACCESSION_A} + {ACCESSION_B}", ACCESSION_A)]


def test_the_order_of_the_accessions_in_a_bundle_is_not_compared(tmp_path):
    def configure(service):
        service.catalog["ACME"] = [[ACCESSION_B, ACCESSION_A]]

    case = loaded_filings(expected_bundles=[[ACCESSION_A, ACCESSION_B]])

    _, run = check(tmp_path, [case], configure)

    assert run.results[0].passed


def test_a_catalog_that_asks_for_a_refresh_is_refreshed_and_searched_again(tmp_path):
    def configure(service):
        service.script["filings search"] = [
            lambda request: answer(200, envelope("refresh_required", {"operation_id": "op-9"})),
            lambda request: None]

    service, run = check(tmp_path, [loaded_filings()], configure)

    assert [name for name, _, _ in service.requests] == [
        "filings search", "catalog refresh", "filings search"]
    assert service.requests[1][1] == {"company": "ACME", "operation_id": "op-9"}
    assert service.requests[2][1]["operation_id"] == "op-9"
    assert run.results[0].passed


def test_a_case_that_expects_no_bundle_and_a_reason_compares_them(tmp_path):
    def configure(service):
        service.script["filings search"] = [lambda request: answer(
            200, envelope("not_found", {"bundles": [], "operation_id": "op-1"}))]

    case = loaded_filings(expected_status="not_found", expected_bundles=[])
    _, passes = check(tmp_path, [case], configure)
    wrong = loaded_filings(expected_status="needs_user_choice", expected_reason="competing",
                           expected_bundles=[])
    _, fails = check(tmp_path, [wrong], configure)

    assert passes.results[0].passed
    assert [m[0] for m in mismatches(fails)] == ["status", "reason"]


# ---------------------------------------------------------------- companies


def test_the_expected_company_must_be_among_the_matches(tmp_path):
    _, run = check(tmp_path, [loaded_companies(), loaded_companies(
        id="C2", expected_cik="0000000999")])

    assert run.results[0].passed
    assert [(m.field, m.expected, m.actual) for m in run.results[1].mismatches] == [
        ("expected_cik", "0000000999", CIK_A)]


# ---------------------------------------------------------------- what counts


def test_an_unapproved_case_runs_and_is_listed_but_does_not_count(tmp_path):
    cases = [loaded_facts(), loaded_facts(id="F2", approved=False),
             loaded_companies(), loaded_filings(id="G1", approved=False)]

    _, run = check(tmp_path, cases, set_facts(fact(value="1")))
    summaries = {s.kind: s for s in summarize_checks(run.results)}

    assert [r.case_id for r in run.results] == ["F1", "F2", "C1", "G1"]
    assert (summaries["facts"].counted, summaries["facts"].passed,
            summaries["facts"].failed, summaries["facts"].unapproved) == (1, 0, 1, 1)
    assert (summaries["companies"].counted, summaries["companies"].passed) == (1, 1)
    assert (summaries["filings"].counted, summaries["filings"].unapproved) == (0, 1)


def test_the_run_keeps_its_results_and_says_why_when_the_client_stops_sending(tmp_path):
    cases = [loaded_companies(id="C1"), loaded_companies(id="C2"), loaded_companies(id="C3")]
    limited = json.dumps({"version": 1, "status": "rate_limited", "body": {},
                          "error_class": "rate_limited"}).encode()

    def configure(service):
        service.script["companies search"] = [
            lambda request: None, lambda request: None, lambda request: answer(429, limited)]

    service, run = check(tmp_path, cases, configure)

    assert [r.case_id for r in run.results] == ["C1", "C2"]
    assert run.stopped == "rate_limited"
    assert len(service.requests) == 3


def test_a_retrieval_case_is_not_a_search_case(tmp_path):
    with pytest.raises(ValueError, match="only search cases"):
        check(tmp_path, [loaded_retrieval()])
