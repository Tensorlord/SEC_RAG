"""The approved case catalogue of the pipeline evaluation.

The expected values are the user's decisions of 2026-12-10, written down here independently of
the case files: the 15 corpus filings (13 chosen for their cases, plus the two other members of
the FutureFuel Q3 2023 and MetroCity FY2024 bundles, added on 2026-12-10 because the service
profile indexes a corpus filing's whole bundle), their size tier (cover-page public float: large
at least $10B, mid $2B to $10B, small $0.3B to $2B, micro below $0.3B), the confirmation split by
filing,
the case ids of each kind and the Polish share. The spans themselves are checked against the
frozen corpus by ``load_cases`` (``corpus verify`` and ``review-cases``), which needs the corpus
outside the repository; these tests read only the files in the repository.
"""

from __future__ import annotations

from collections import Counter

import pytest

from sec_rag.pipeline_eval.cases import (
    CASES_DIRECTORY,
    load_facts_companies,
    read_case_records,
)
from sec_rag.pipeline_eval.corpus import MANIFEST_FILE, load_manifest

AAPL = "0000320193-23-000106"
MMM = "0001558370-19-000470"
SSD = "0000920371-25-000091"
CROX = "0001334036-26-000006"
KLIC = "0000056978-25-000081"
KOSS = "0000056701-26-000008"
KSEZ = "0001683168-25-006167"
FF = "0001437749-24-015978"
MCBS = "0001747068-25-000007"
RGR = "0001174947-25-001113"
DAKT = "0000915779-25-000061"
ODC = "0001628280-25-044686"
GTY = "0000950170-25-098370"
# The other members of the FF and MCBS bundles: in the corpus, without retrieval cases.
FF_ORIGINAL = "0001437749-23-031245"
MCBS_AMENDMENT = "0001747068-25-000013"
BUNDLE_SIBLING = {FF_ORIGINAL: FF, MCBS_AMENDMENT: MCBS}

SIZE = {
    AAPL: "large", MMM: "large",
    SSD: "mid", CROX: "mid",
    KLIC: "small", MCBS: "small", RGR: "small", DAKT: "small", ODC: "small", GTY: "small",
    KOSS: "micro", KSEZ: "micro", FF: "micro",
    FF_ORIGINAL: "micro", MCBS_AMENDMENT: "small",
}
FORM = {
    AAPL: "10-K", MMM: "10-K", CROX: "10-K", KLIC: "10-K", MCBS: "10-K", ODC: "10-K",
    SSD: "10-Q", KOSS: "10-Q", KSEZ: "10-Q", RGR: "10-Q", DAKT: "10-Q", GTY: "10-Q",
    FF: "10-Q/A", FF_ORIGINAL: "10-Q", MCBS_AMENDMENT: "10-K/A",
}
CONFIRMATION_FILINGS = {SSD, CROX, KOSS, FF, MCBS}
# The mandatory filings of the agent evaluation's answer cases.
AGENT_EVALUATION_FILINGS = {AAPL, MMM, SSD, KOSS, KSEZ, KLIC, CROX}

ENGLISH_RETRIEVAL = {
    AAPL: ["R-AAPL-1", "R-AAPL-2", "R-AAPL-3"],
    MMM: ["R-MMM-1", "R-MMM-2"],
    SSD: ["R-SSD-1", "R-SSD-2"],
    CROX: ["R-CROX-1", "R-CROX-2", "R-CROX-3"],
    KLIC: ["R-KLIC-1", "R-KLIC-2", "R-KLIC-3"],
    KOSS: ["R-KOSS-1", "R-KOSS-2", "R-KOSS-3"],
    KSEZ: ["R-KSEZ-1", "R-KSEZ-2"],
    FF: ["R-FF-1", "R-FF-2", "R-FF-3"],
    MCBS: ["R-MCBS-1", "R-MCBS-2", "R-MCBS-3"],
    RGR: ["R-RGR-1", "R-RGR-2"],
    DAKT: ["R-DAKT-1", "R-DAKT-2"],
    ODC: ["R-ODC-1", "R-ODC-2", "R-ODC-3"],
    GTY: ["R-GTY-1", "R-GTY-2"],
}
POLISH_OF = ["R-AAPL-1", "R-CROX-2", "R-KLIC-2", "R-KOSS-2", "R-KSEZ-2", "R-FF-1", "R-MCBS-1",
             "R-RGR-1", "R-DAKT-1", "R-ODC-1", "R-GTY-1"]
FACTS = {
    "F-AAPL-REV", "F-AAPL-NI", "F-AAPL-ASSETS", "F-AAPL-CASH", "F-NVDA-REV", "F-NVDA-NI",
    "F-MSFT-NI", "F-MMM-CAPEX", "F-SSD-NI-Q1", "F-SSD-NI-ISO", "F-KOSS-CASH-ISO",
    "F-KOSS-REV-YTD", "F-KSEZ-NL-YTD", "F-FF-OCF-RESTATED", "F-RGR-REV-NAME", "F-IDN-REV-NAME",
    "F-MTUS-REV-NAME", "F-CRD-REV-NAME", "F-CDZI-REV-NEVER-LOADED", "F-AAPL-CONCEPT-NONE",
    "F-KOSS-FUTURE-YEAR", "F-AAPL-NO-PERIOD",
}
# The bug each non-gating facts case waits for.
KNOWN_GAPS = {"F-CDZI-REV-NEVER-LOADED": "facts-not-loaded"}
# The facts cases whose company is no whole ticker or full name of the SEC company list.
NOT_RESOLVED_COMPANIES = {
    "F-AAPL-NI": "Apple", "F-RGR-REV-NAME": "Sturm Ruger", "F-IDN-REV-NAME": "Intellicheck",
    "F-MTUS-REV-NAME": "Metallus",
}
FILINGS = {
    "G-FF-Q3-2023-AMENDED", "G-FF-FY2023-AMENDED", "G-MCBS-FY2024-AMENDED",
    "G-DAKT-FY2024-AMENDED", "G-AAPL-FY2023", "G-KLIC-FY2025", "G-ODC-FY2025",
    "G-DAKT-Q3-FY2025", "G-KOSS-Q2-FY2026", "G-SSD-Q1-FY2025", "G-KSEZ-Q2-FY2025",
    "G-RGR-Q2-2025-ISO", "G-GTY-Q2-FY2025", "G-SUN-AMBIGUOUS", "G-MMM-FY2005-UNVERIFIED",
    "G-AAPL-NO-Q4-10Q", "G-KOSS-FY2030", "G-UNKNOWN-COMPANY",
}
COMPANIES = {
    "C-KULICKE", "C-STURM-RUGER", "C-OIL-DRI", "C-KINETIC-SEAS", "C-KINETIC", "C-FUTUREFUEL",
    "C-METROCITY", "C-KOSS-TICKER",
}
SIZE_TAGS = {f"size-{tier}" for tier in ("large", "mid", "small", "micro")}


@pytest.fixture(scope="module")
def records():
    return read_case_records(CASES_DIRECTORY)


@pytest.fixture(scope="module")
def retrieval(records):
    return {record.case.id: record.case for record in records if record.kind == "retrieval"}


def ids_of(records, kind):
    return {record.case.id for record in records if record.kind == kind}


# ---------------------------------------------------------------- corpus


def test_the_manifest_holds_exactly_the_approved_filings_with_their_form_and_period():
    manifest = load_manifest(CASES_DIRECTORY / MANIFEST_FILE)

    assert {filing.accession: filing.form for filing in manifest.filings} == FORM
    assert all(filing.period is not None for filing in manifest.filings)
    assert all(filing.pin is not None for filing in manifest.filings)


def test_each_added_bundle_member_shares_company_and_period_with_its_sibling():
    manifest = load_manifest(CASES_DIRECTORY / MANIFEST_FILE)
    filings = {filing.accession: filing for filing in manifest.filings}

    for member, sibling in BUNDLE_SIBLING.items():
        assert filings[member].cik == filings[sibling].cik
        assert filings[member].period == filings[sibling].period


def test_the_corpus_keeps_large_companies_to_a_fifth_and_has_every_required_form():
    assert Counter(SIZE.values()) == {"large": 2, "mid": 2, "small": 7, "micro": 4}
    assert sum(tier == "large" for tier in SIZE.values()) * 5 <= len(SIZE)
    assert {"10-K", "10-Q"} <= set(FORM.values())
    assert any(form.endswith("/A") for form in FORM.values())
    assert set(FORM) >= AGENT_EVALUATION_FILINGS


# ---------------------------------------------------------------- retrieval


def test_retrieval_case_ids_are_the_approved_ones(retrieval):
    english = {case_id for ids in ENGLISH_RETRIEVAL.values() for case_id in ids}
    polish = {f"{case_id}-PL" for case_id in POLISH_OF}

    assert set(retrieval) == english | polish
    assert len(retrieval) == 44


def test_every_retrieval_case_is_scoped_to_the_one_filing_it_was_written_for(retrieval):
    for accession, case_ids in ENGLISH_RETRIEVAL.items():
        for case_id in case_ids:
            assert retrieval[case_id].filings == (accession,)


def test_retrieval_covers_every_case_filing_with_at_least_two_cases(retrieval):
    per_filing = Counter(case.filings[0] for case in retrieval.values())

    assert set(per_filing) == set(FORM) - set(BUNDLE_SIBLING)
    assert min(per_filing.values()) >= 2


def test_a_quarter_of_the_retrieval_cases_are_polish_paraphrases_with_the_same_evidence(retrieval):
    polish = [case for case in retrieval.values() if case.language == "pl"]

    assert len(polish) == 11
    assert sorted(case.paraphrase_of for case in polish) == sorted(POLISH_OF)
    for case in polish:
        original = retrieval[case.paraphrase_of]
        assert original.language == "en"
        assert case.evidence == original.evidence
        assert case.filings == original.filings
        assert case.split == original.split
    assert all(case.paraphrase_of is None for case in retrieval.values() if case.language == "en")


def test_the_split_is_by_filing_with_about_forty_percent_in_confirmation(retrieval):
    for case in retrieval.values():
        expected = "confirmation" if case.filings[0] in CONFIRMATION_FILINGS else "tuning"
        assert case.split == expected, case.id
    confirmation = sum(case.split == "confirmation" for case in retrieval.values())

    assert confirmation == 18
    assert 0.35 <= confirmation / len(retrieval) <= 0.45


def test_every_retrieval_case_carries_the_size_tag_of_its_company(retrieval):
    for case in retrieval.values():
        assert set(case.tags) & SIZE_TAGS == {f"size-{SIZE[case.filings[0]]}"}, case.id


def test_retrieval_has_table_and_multi_evidence_questions_and_all_gate(retrieval):
    english = [case for case in retrieval.values() if case.language == "en"]

    assert sum("table" in case.tags for case in english) >= 14
    assert sum(len(case.evidence) > 1 for case in english) >= 6
    assert all(case.gating and case.known_gap is None for case in retrieval.values())


# ---------------------------------------------------------------- search cases


def test_search_case_ids_are_the_approved_ones(records):
    assert ids_of(records, "facts") == FACTS
    assert ids_of(records, "filings") == FILINGS
    assert ids_of(records, "companies") == COMPANIES


def test_known_gaps_are_exactly_the_open_facts_bugs_and_do_not_gate(records):
    gaps = {record.case.id: record.case.known_gap for record in records
            if record.case.known_gap is not None}

    assert gaps == KNOWN_GAPS
    assert all(not record.case.gating for record in records if record.case.id in KNOWN_GAPS)


def test_facts_cases_cover_the_areas_ac9_names(records):
    facts = {record.case.id: record.case for record in records if record.kind == "facts"}
    expected_ytd = facts["F-KOSS-REV-YTD"].expected_fact

    # A 10-Q answers with the year-to-date value: six months, not the three months ended
    # 2025-12-31 (2,861,379 in the filing's statement of operations).
    assert (expected_ytd.value, expected_ytd.period_start.isoformat()) == ("6932157", "2025-07-01")
    assert facts["F-SSD-NI-ISO"].request.period == "2025-03-31"
    assert facts["F-AAPL-NI"].request.company == "Apple"
    assert facts["F-CDZI-REV-NEVER-LOADED"].request.company == "0000727273"
    assert facts["F-FF-OCF-RESTATED"].expected_fact.accession == FF


def test_facts_cases_by_name_resolve_only_a_full_name_of_the_company_list(records):
    facts = {record.case.id: record.case for record in records if record.kind == "facts"}

    for case_id, company in NOT_RESOLVED_COMPANIES.items():
        case = facts[case_id]
        assert (case.request.company, case.expected_status, case.expected_reason) == (
            company, "needs_user_choice", "company_not_resolved"), case_id
    crawford = facts["F-CRD-REV-NAME"]
    assert (crawford.request.company, crawford.gating) == ("Crawford & Co", True)
    assert crawford.expected_fact.accession == "0000950170-25-030894"


def test_filings_cases_cover_amendments_quarters_fiscal_years_ambiguity_and_not_found(records):
    filings = [record.case for record in records if record.kind == "filings"]
    tags = Counter(tag for case in filings for tag in case.tags)

    assert tags["amendment"] >= 4
    assert tags["quarter"] >= 5
    assert tags["non-calendar-fy"] >= 3
    assert tags["ambiguity"] >= 2
    assert tags["not-found"] >= 3
    assert all(len(bundle) == 2 for case in filings if "amendment" in case.tags
               for bundle in case.expected_bundles)


# The companies whose facts the stack loads for the facts cases (T10's list of 2026-12-10):
# AAPL, NVDA, MSFT, MMM, SSD, KOSS, KSEZ, FF, RGR, Intellicheck, Metallus, Crawford. Cadiz
# (0000727273) is left out: its case expects a company that was never loaded.
FACTS_COMPANIES = {
    "0000320193", "0001045810", "0000789019", "0000066740", "0000920371", "0000056701",
    "0001945619", "0001337298", "0000095029", "0001040896", "0001598428", "0000025475",
}
CADIZ = "0000727273"


def test_the_stack_loads_the_facts_of_the_listed_companies_and_not_cadiz():
    ciks = load_facts_companies(CASES_DIRECTORY)

    assert set(ciks) == FACTS_COMPANIES
    assert CADIZ not in ciks
