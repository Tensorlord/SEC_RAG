"""Loading and validation of the cases of the pipeline evaluation."""

from __future__ import annotations

import copy
import json

import pytest

from sec_rag.case_approval import content_sha256
from sec_rag.pipeline_eval.cases import CaseError, load_cases, read_case_records
from tests.pipeline_eval_support import (
    ACCESSION_A,
    ACCESSION_B,
    TEXT_A,
    companies_case,
    facts_case,
    filings_case,
    freeze_corpus,
    frozen,
    retrieval_case,
    span,
    write_cases,
)


@pytest.fixture
def corpus(tmp_path):
    cases_directory, manifest, corpus_root, parser = freeze_corpus(tmp_path)
    return cases_directory, frozen(manifest, corpus_root, parser)


def approval_of(case, date="2026-12-01"):
    return {case["id"]: {"date": date, "content_sha256": content_sha256(case)}}


# ---------------------------------------------------------------- one valid case per kind


def test_a_valid_case_of_every_kind_loads(corpus):
    directory, frozen_corpus = corpus
    write_cases(
        directory,
        retrieval=[retrieval_case()],
        facts=[facts_case(), facts_case(id="F2", expected_fact=None, expected_status="no_match")],
        filings=[
            filings_case(),
            filings_case(
                id="G2",
                expected_status="needs_user_choice",
                expected_reason="competing_report_bundles",
                expected_bundles=[[ACCESSION_A], [ACCESSION_B]],
            ),
        ],
        companies=[companies_case()],
    )

    loaded = load_cases(directory, frozen_corpus)

    assert [(item.kind, item.id) for item in loaded.cases] == [
        ("retrieval", "R1"),
        ("facts", "F1"),
        ("facts", "F2"),
        ("filings", "G1"),
        ("filings", "G2"),
        ("companies", "C1"),
    ]


def test_a_directory_without_case_files_has_no_cases(tmp_path, corpus):
    _, frozen_corpus = corpus
    assert load_cases(tmp_path / "empty", frozen_corpus).cases == ()


def test_optional_fields_of_a_retrieval_case_load(corpus):
    directory, frozen_corpus = corpus
    english = retrieval_case()
    polish = retrieval_case(
        id="R2", language="pl", paraphrase_of="R1", tags=["table", "polish"],
        known_gap="company-name-resolution", gating=False,
    )
    write_cases(directory, retrieval=[english, polish])

    loaded = load_cases(directory, frozen_corpus)

    assert loaded.cases[1].case.paraphrase_of == "R1"
    assert loaded.cases[1].case.tags == ("table", "polish")


# ---------------------------------------------------------------- one test per broken rule


def broken(case, mutate):
    case = copy.deepcopy(case)
    mutate(case)
    return case


def set_path(*path, value):
    def mutate(case):
        target = case
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return mutate


def drop(*path):
    def mutate(case):
        target = case
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]

    return mutate


BROKEN_RETRIEVAL = {
    "unknown field": (set_path("answer", value="x"), "answer"),
    "unknown field in a span": (set_path("evidence", 0, "alternatives", 0, "page", value=3),
                                "evidence.0.alternatives.0.page"),
    "bad language": (set_path("language", value="de"), "language"),
    "bad split": (set_path("split", value="test"), "split"),
    "missing split": (drop("split"), "split"),
    "no evidence": (set_path("evidence", value=[]), "evidence"),
    "item without alternatives": (set_path("evidence", 0, "alternatives", value=[]),
                                  "evidence.0.alternatives"),
    "empty span": (set_path("evidence", 0, "alternatives", 0, "end", value=0),
                   "evidence.0.alternatives.0.end"),
    "negative start": (set_path("evidence", 0, "alternatives", 0, "start", value=-1),
                       "evidence.0.alternatives.0.start"),
    "no filings": (set_path("filings", value=[]), "filings"),
    "repeated filing": (set_path("filings", value=[ACCESSION_A, ACCESSION_A]), "filings"),
    "malformed accession": (set_path("filings", value=["1-2-3"]), "filings.0"),
    "span in a filing the case is not scoped to": (
        set_path("evidence", 0, "alternatives", 0, "accession", value=ACCESSION_B),
        "evidence.0.alternatives.0.accession",
    ),
    "known gap that gates": (set_path("known_gap", value="company-name-resolution"), "known_gap"),
    "gating missing": (drop("gating"), "gating"),
    "gating not a boolean": (set_path("gating", value="yes"), "gating"),
    "repeated tag": (set_path("tags", value=["a", "a"]), "tags"),
    "paraphrase of itself": (set_path("paraphrase_of", value="R2"), "paraphrase_of"),
}


@pytest.mark.parametrize(
    ("mutate", "field"), BROKEN_RETRIEVAL.values(), ids=BROKEN_RETRIEVAL.keys()
)
def test_a_broken_retrieval_case_is_refused_naming_its_field(corpus, mutate, field):
    directory, frozen_corpus = corpus
    write_cases(directory, retrieval=[retrieval_case(), broken(retrieval_case(id="R2"), mutate)])

    with pytest.raises(CaseError) as failure:
        load_cases(directory, frozen_corpus)

    assert str(failure.value).startswith("retrieval.jsonl:2: ")
    assert field in str(failure.value)


def test_a_span_whose_quote_is_not_the_parsed_text_is_refused(corpus):
    directory, frozen_corpus = corpus
    wrong = retrieval_case(
        evidence=[{"alternatives": [span(ACCESSION_A, TEXT_A, "Revenue grew 5 percent")
                                    | {"quote": "Revenue grew 6 percent"}]}]
    )
    write_cases(directory, retrieval=[wrong])

    with pytest.raises(CaseError) as failure:
        load_cases(directory, frozen_corpus)

    message = str(failure.value)
    assert "evidence.0.alternatives.0.quote" in message
    assert "6 percent" not in message  # a rejection never repeats a value of the document


def test_a_span_shifted_by_one_character_is_refused(corpus):
    directory, frozen_corpus = corpus
    shifted = span(ACCESSION_A, TEXT_A, "Revenue grew 5 percent")
    shifted["start"] += 1
    shifted["end"] += 1
    write_cases(directory, retrieval=[retrieval_case(evidence=[{"alternatives": [shifted]}])])

    with pytest.raises(CaseError, match="alternatives.0.quote"):
        load_cases(directory, frozen_corpus)


def test_a_span_beyond_the_end_of_the_text_is_refused(corpus):
    directory, frozen_corpus = corpus
    beyond = span(ACCESSION_A, TEXT_A, "year end.") | {"end": len(TEXT_A) + 5}
    write_cases(directory, retrieval=[retrieval_case(evidence=[{"alternatives": [beyond]}])])

    with pytest.raises(CaseError, match=r"alternatives\.0\.end"):
        load_cases(directory, frozen_corpus)


def test_a_case_scoped_to_a_filing_outside_the_corpus_is_refused(corpus):
    directory, frozen_corpus = corpus
    outside = "0000000009-24-000009"
    evidence = [{"alternatives": [span(ACCESSION_A, TEXT_A, "Cash")| {"accession": outside}]}]
    write_cases(
        directory, retrieval=[retrieval_case(filings=[ACCESSION_A, outside], evidence=evidence)]
    )

    with pytest.raises(CaseError, match=r"filings\.1: is not in the corpus"):
        load_cases(directory, frozen_corpus)


def test_a_paraphrase_must_name_a_retrieval_case(corpus):
    directory, _ = corpus
    write_cases(directory, retrieval=[retrieval_case(paraphrase_of="R9")])

    with pytest.raises(CaseError, match="paraphrase_of"):
        read_case_records(directory)


def test_a_case_id_may_not_repeat_across_files_or_by_letter_case(corpus):
    directory, _ = corpus
    write_cases(directory, retrieval=[retrieval_case(id="X1")], facts=[facts_case(id="x1")])

    with pytest.raises(CaseError, match=r"facts\.jsonl:1: id"):
        read_case_records(directory)


BROKEN_SEARCH = {
    "facts: unknown field": ("facts", facts_case(unit="USD"), "unit"),
    "facts: unknown request field": (
        "facts", facts_case(request={"company": "A", "concept": "Revenues", "limit": 1}),
        "request.limit"),
    "facts: neither fact nor status": ("facts", facts_case(expected_fact=None), "expected_fact"),
    "facts: both fact and status": ("facts", facts_case(expected_status="ok"), "expected_fact"),
    "facts: reason without status": (
        "facts",
        facts_case(expected_reason="period_required"),
        "expected_reason",
    ),
    "facts: value not a decimal": (
        "facts",
        facts_case(expected_fact=facts_case()["expected_fact"] | {"value": "1e6"}),
        "expected_fact.value",
    ),
    "facts: period end not a date": (
        "facts",
        facts_case(expected_fact=facts_case()["expected_fact"] | {"period_end": "FY2024"}),
        "expected_fact.period_end",
    ),
    "facts: period start missing": (
        "facts",
        facts_case(expected_fact={k: v for k, v in facts_case()["expected_fact"].items()
                                  if k != "period_start"}),
        "expected_fact.period_start",
    ),
    "facts: concept with a prefix": (
        "facts", facts_case(request={"company": "A", "concept": "us-gaap:Revenues"}),
        "request.concept"),
    "facts: known gap that gates": ("facts", facts_case(known_gap="facts-not-loaded"), "known_gap"),
    "filings: status missing": (
        "filings", {k: v for k, v in filings_case().items() if k != "expected_status"},
        "expected_status"),
    "filings: bundles missing": (
        "filings", {k: v for k, v in filings_case().items() if k != "expected_bundles"},
        "expected_bundles"),
    "filings: empty bundle": ("filings", filings_case(expected_bundles=[[]]),
                              "expected_bundles.0"),
    "filings: bad form": (
        "filings", filings_case(request={"company": "A", "form": "8-K"}), "request.form"),
    "companies: cik not ten digits": ("companies", companies_case(expected_cik="123"),
                                      "expected_cik"),
    "companies: unknown field": ("companies", companies_case(limit=3), "limit"),
    "companies: known gap that gates": (
        "companies", companies_case(known_gap="facts-not-loaded"), "known_gap"),
}


@pytest.mark.parametrize(
    ("kind", "case", "field"), BROKEN_SEARCH.values(), ids=BROKEN_SEARCH.keys()
)
def test_a_broken_search_case_is_refused_naming_its_field(corpus, kind, case, field):
    directory, frozen_corpus = corpus
    write_cases(directory, **{kind: [case]})

    with pytest.raises(CaseError) as failure:
        load_cases(directory, frozen_corpus)

    assert str(failure.value).startswith(f"{kind}.jsonl:1: ")
    assert field in str(failure.value)


def test_a_known_gap_on_a_case_that_does_not_gate_is_accepted(corpus):
    directory, frozen_corpus = corpus
    write_cases(directory, facts=[facts_case(known_gap="facts-not-loaded", gating=False)])

    assert load_cases(directory, frozen_corpus).cases[0].case.known_gap == "facts-not-loaded"


def test_a_line_that_is_not_json_is_refused_with_its_place(corpus):
    directory, frozen_corpus = corpus
    (directory / "companies.jsonl").write_text('{"id": "C1",\n', encoding="utf-8")

    with pytest.raises(CaseError, match=r"companies\.jsonl:1: invalid JSON"):
        load_cases(directory, frozen_corpus)


# ---------------------------------------------------------------- approval states


def test_the_approval_states_approved_changed_and_unapproved(corpus):
    directory, frozen_corpus = corpus
    approved, changed, unapproved = (
        retrieval_case(),
        retrieval_case(id="R2"),
        retrieval_case(id="R3"),
    )
    approvals = {
        "version": 1,
        "approvals": approval_of(approved) | approval_of(changed),
    }
    # R2's text changes after its approval.
    changed = changed | {"question": "A different question?"}
    write_cases(directory, approvals=approvals, retrieval=[approved, changed, unapproved])

    loaded = load_cases(directory, frozen_corpus)

    assert [(item.id, item.approval_state) for item in loaded.cases] == [
        ("R1", "approved"),
        ("R2", "changed"),
        ("R3", "unapproved"),
    ]
    assert [item.approved for item in loaded.cases] == [True, False, False]


def test_only_an_approved_gating_case_gates(corpus):
    directory, frozen_corpus = corpus
    gating = facts_case()
    non_gating = facts_case(id="F2", gating=False, known_gap="facts-not-loaded")
    never_approved = facts_case(id="F3")
    approvals = {"version": 1, "approvals": approval_of(gating) | approval_of(non_gating)}
    write_cases(directory, approvals=approvals, facts=[gating, non_gating, never_approved])

    loaded = load_cases(directory, frozen_corpus)

    assert [(item.id, item.approved, item.gates) for item in loaded.cases] == [
        ("F1", True, True),
        ("F2", True, False),
        ("F3", False, False),
    ]


def test_the_layout_of_a_line_does_not_change_its_hash(corpus):
    directory, frozen_corpus = corpus
    case = companies_case()
    reordered = json.dumps(dict(reversed(list(case.items()))), indent=None, separators=(",", ":"))
    (directory / "companies.jsonl").write_text(reordered + "\n", encoding="utf-8")

    loaded = load_cases(directory, frozen_corpus)

    assert loaded.cases[0].content_sha256 == content_sha256(case)


def test_a_case_that_is_unapproved_is_still_loaded_and_listed(corpus):
    directory, frozen_corpus = corpus
    write_cases(directory, companies=[companies_case()])

    loaded = load_cases(directory, frozen_corpus)

    assert [(item.id, item.gates) for item in loaded.cases] == [("C1", False)]
