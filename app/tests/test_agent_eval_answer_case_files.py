"""The answer cases of the checkout: their number and kinds, and the filing that each one names.

The expected cases come from the specification and the approved reference answers. The filing
metadata below was read from SEC's submissions files (``CIK<number>.json``) when the cases were
written and is not fetched here.
"""

from __future__ import annotations

from datetime import date

import pytest

from sec_rag.agent_eval.cases import CASES_DIRECTORY, load_cases

# accession: (company, report date, form, filing date)
FILINGS = {
    "0000320193-23-000106": ("AAPL", "2023-09-30", "10-K", "2023-11-03"),
    "0001558370-19-000470": ("MMM", "2018-12-31", "10-K", "2019-02-07"),
    "0000920371-25-000091": ("SSD", "2025-03-31", "10-Q", "2025-05-09"),
    "0000056701-26-000008": ("KOSS", "2025-12-31", "10-Q", "2026-01-30"),
    "0001683168-25-006167": ("KSEZ", "2025-06-30", "10-Q", "2025-08-14"),
    "0000056978-25-000081": ("KLIC", "2025-10-04", "10-K", "2025-11-20"),
    "0001334036-26-000006": ("CROX", "2025-12-31", "10-K", "2026-02-12"),
}
CASE_FILINGS = {
    "A01": "0000320193-23-000106",
    "A02": "0001558370-19-000470",
    "A03": "0000920371-25-000091",
    "A04": "0000056701-26-000008",
    "A05": "0001683168-25-006167",
    "A06": "0000056978-25-000081",
    "A07": "0001334036-26-000006",
    "A08": "0000056978-25-000081",
    "A09": "0000056701-26-000008",
    "A10": "0001334036-26-000006",
    "A11": "0001683168-25-006167",
    "A12": "0000056978-25-000081",
    "A13": "0000056978-25-000081",
    "A14": "0001334036-26-000006",
    "A15": "0001683168-25-006167",
    "A16": "0000320193-23-000106",
}
FACT_CASES = ["A01", "A02", "A03", "A04"]
ABSTENTION_CASES = ["A09", "A10", "A16"]
PARTIAL_NAME_CASES = {"A11": "KSEZ", "A12": "KLIC"}
# The cases that record a golden item as provenance: a free reference, an id only. The golden set
# itself is gone, so no file is read to check it.
GOLDEN_ITEMS = {"A01": "aapl-rev-2023"}


@pytest.fixture(scope="module")
def cases():
    loaded = load_cases(CASES_DIRECTORY).select(("answer",))["answer"]
    return {item.id: item.case for item in loaded}


def test_the_answer_layer_holds_four_numeric_nine_key_point_and_three_abstention_cases(cases):
    assert list(cases) == list(CASE_FILINGS)
    assert [name for name, case in cases.items() if case.facts] == FACT_CASES
    assert [name for name, case in cases.items() if case.abstention] == ABSTENTION_CASES
    # Seven key-point cases and the two that start from a partial company name.
    assert sum(1 for case in cases.values() if case.key_points) == 7 + len(PARTIAL_NAME_CASES)
    assert all(case.gating for case in cases.values())


@pytest.mark.parametrize(("case_id", "accession"), CASE_FILINGS.items())
def test_the_filing_of_a_case_belongs_to_its_company_and_period(cases, case_id, accession):
    case = cases[case_id]

    named = [(item.accession, item.company, item.period, item.form) for item in case.filings]
    company, report_date, form, filing_date = FILINGS[accession]
    assert named == [(accession, company, report_date, form)]
    assert date.fromisoformat(report_date) < date.fromisoformat(filing_date)

    cited = [item.accession for item in (*(case.facts or ()), *(case.key_points or ()))]
    cited += case.abstention.accessions if case.abstention else []
    assert cited and set(cited) == {accession}


def test_a_numeric_case_records_its_golden_item_as_a_reference(cases):
    provenance = {
        name: fact.golden_item
        for name, case in cases.items()
        for fact in case.facts or ()
        if fact.golden_item
    }
    assert provenance == GOLDEN_ITEMS


@pytest.mark.parametrize(("case_id", "ticker"), PARTIAL_NAME_CASES.items())
def test_the_reply_of_a_partial_name_case_names_the_company(cases, case_id, ticker):
    case = cases[case_id]

    assert ticker not in case.question
    assert ticker in case.replies[0]
