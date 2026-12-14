"""Facts search answers a fiscal label with the report the company itself names that way.

Contract (ON_DEMAND_CLI.md, references/commands.md of the sec-rag skill): ``period`` is a fiscal
label of the company (``Q3 FY2025``, ``FY2026``), an ISO report date or ``latest``. Daktronics
(CIK 0000915779, fiscal year ending near May 1) is the recorded case. SEC company facts (read
2026-12-11) label its 10-Qs from the quarter ended 2025-08-02 on with the year in
which the fiscal year starts: the 10-Q for the quarter ended 2026-01-31 is ``fy`` 2025 ``fp`` Q3,
the same label as the 10-Q for the quarter ended 2025-01-25. Its 10-Ks use the year in which the
fiscal year ends (the year ended 2026-05-02 is ``fy`` 2026), and Daktronics calls the quarter
ended 2026-01-31 the third quarter of fiscal 2026. The expected facts below follow Daktronics'
own naming.

The loader's rows (``fact_rows``, what ``load_facts`` stores) are answered by ``FactsService``
over an in-memory lookup that filters as ``query_fact`` does. The last test stores the same
company facts in Postgres (``integration``) under a synthetic CIK it removes afterwards.
"""
from __future__ import annotations

import uuid

import pytest
from sqlalchemy import create_engine, text

from sec_rag.facts.query import FactsConfig, FactsService
from sec_rag.index.facts_store import fact_rows, load_facts

DATABASE_ENVIRONMENT = "FACTS_TEST_DATABASE_URL"
CIK = "0000915779"
CONCEPT = "RevenueFromContractWithCustomerExcludingAssessedTax"

# The company's revenue facts as SEC company facts publish them (recorded 2026-12-11):
# (accession, form, fy, fp, filed, start, end, value).
RECORDED_REVENUE = (
    ("0000915779-24-000025", "10-K", 2024, "FY", "2024-06-26", "2021-05-02", "2022-04-30", 610970000),
    ("0000915779-24-000007", "10-Q", 2024, "Q3", "2024-02-28", "2022-05-01", "2023-01-28", 544334000),
    ("0000915779-24-000007", "10-Q", 2024, "Q3", "2024-02-28", "2022-10-30", "2023-01-28", 184975000),
    ("0000915779-24-000025", "10-K", 2024, "FY", "2024-06-26", "2022-05-01", "2023-04-29", 754196000),
    ("0000915779-25-000102", "10-K", 2025, "FY", "2025-06-25", "2022-05-01", "2023-04-29", 754196000),
    ("0000915779-24-000083", "10-Q", 2025, "Q1", "2024-09-04", "2023-04-30", "2023-07-29", 232531000),
    ("0000915779-24-000007", "10-Q", 2024, "Q3", "2024-02-28", "2023-04-30", "2024-01-27", 602203000),
    ("0000915779-25-000061", "10-Q", 2025, "Q3", "2025-03-05", "2023-04-30", "2024-01-27", 602203000),
    ("0000915779-24-000007", "10-Q", 2024, "Q3", "2024-02-28", "2023-10-29", "2024-01-27", 170303000),
    ("0000915779-25-000061", "10-Q", 2025, "Q3", "2025-03-05", "2023-10-29", "2024-01-27", 170303000),
    ("0000915779-24-000025", "10-K", 2024, "FY", "2024-06-26", "2023-04-30", "2024-04-27", 818083000),
    ("0000915779-25-000102", "10-K", 2025, "FY", "2025-06-25", "2023-04-30", "2024-04-27", 818083000),
    ("0001628280-26-045262", "10-K", 2026, "FY", "2026-06-24", "2023-04-30", "2024-04-27", 818083000),
    ("0000915779-24-000083", "10-Q", 2025, "Q1", "2024-09-04", "2024-04-28", "2024-07-27", 226088000),
    ("0000915779-25-000174", "10-Q", 2025, "Q1", "2025-09-10", "2024-04-28", "2024-07-27", 226088000),
    ("0000915779-25-000061", "10-Q", 2025, "Q3", "2025-03-05", "2024-04-28", "2025-01-25", 583926000),
    ("0001628280-26-014553", "10-Q", 2025, "Q3", "2026-03-04", "2024-04-28", "2025-01-25", 583926000),
    ("0000915779-25-000061", "10-Q", 2025, "Q3", "2025-03-05", "2024-10-27", "2025-01-25", 149507000),
    ("0001628280-26-014553", "10-Q", 2025, "Q3", "2026-03-04", "2024-10-27", "2025-01-25", 149507000),
    ("0000915779-25-000102", "10-K", 2025, "FY", "2025-06-25", "2024-04-28", "2025-04-26", 756477000),
    ("0001628280-26-045262", "10-K", 2026, "FY", "2026-06-24", "2024-04-28", "2025-04-26", 756477000),
    ("0000915779-25-000174", "10-Q", 2025, "Q1", "2025-09-10", "2025-04-27", "2025-08-02", 218972000),
    ("0001628280-26-060057", "10-Q", 2026, "Q1", "2026-09-02", "2025-04-27", "2025-08-02", 218972000),
    ("0001628280-26-014553", "10-Q", 2025, "Q3", "2026-03-04", "2025-04-27", "2026-01-31", 630096000),
    ("0001628280-26-014553", "10-Q", 2025, "Q3", "2026-03-04", "2025-11-02", "2026-01-31", 181871000),
    ("0001628280-26-045262", "10-K", 2026, "FY", "2026-06-24", "2025-04-27", "2026-05-02", 838706000),
    ("0001628280-26-060057", "10-Q", 2026, "Q1", "2026-09-02", "2026-05-03", "2026-08-01", 234565000),
)
# Balance sheet facts of the FY2025 10-K on its period end, as recorded: (concept, value).
RECORDED_FY2025_BALANCE = (
    ("Assets", 502892000),
    ("CashAndCashEquivalentsAtCarryingValue", 127507000),
    ("InventoryNet", 105839000),
    ("AccountsReceivableNetCurrent", 92762000),
    ("StockholdersEquity", 271931000),
    ("LiabilitiesCurrent", 172005000),
    ("AssetsCurrent", 381451000),
    ("PropertyPlantAndEquipmentNet", 73884000),
    ("RetainedEarningsAccumulatedDeficit", 127910000),
    ("AccountsPayableCurrent", 46669000),
    ("Goodwill", 3188000),
)
# The cover page's shares outstanding: dated after each report's period, as recorded.
RECORDED_SHARES = (
    ("0000915779-25-000061", "10-Q", 2025, "Q3", "2025-03-05", None, "2025-02-24", 49893293),
    ("0001628280-26-014553", "10-Q", 2025, "Q3", "2026-03-04", None, "2026-02-23", 48298110),
    ("0001628280-26-045262", "10-K", 2026, "FY", "2026-06-24", None, "2026-06-15", 48284844),
)


def entries(rows):
    return [{"accn": accession, "form": form, "fy": fy, "fp": fp, "filed": filed,
             **({"start": start} if start else {}), "end": end, "val": value}
            for accession, form, fy, fp, filed, start, end, value in rows]


def companyfacts(revenue=RECORDED_REVENUE):
    balance = {concept: {"units": {"USD": entries([
        ("0000915779-25-000102", "10-K", 2025, "FY", "2025-06-25", None, "2025-04-26", value)])}}
        for concept, value in RECORDED_FY2025_BALANCE}
    return {"cik": int(CIK), "entityName": "DAKTRONICS INC", "facts": {
        "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": entries(RECORDED_SHARES)}}},
        "us-gaap": {CONCEPT: {"units": {"USD": entries(revenue)}}, **balance},
    }}


CONFIG = FactsConfig.from_mapping({
    "database_url_environment": DATABASE_ENVIRONMENT,
    "taxonomy": "us-gaap",
    "forms_by_period": {"annual": ["10-K", "10-K/A"], "quarterly": ["10-Q", "10-Q/A"]},
})


def search(period, payload=None):
    """Facts search over the rows the loader stores for ``payload``, filtered as query_fact does."""
    store = fact_rows(CIK, "DAKT", payload or companyfacts())

    def lookup(cik, concept, *, taxonomy, unit, form, fiscal_year, fiscal_period,
               database_url, operation_timeout_seconds, exact_values):
        rows = [{**row, "val": str(row["val"])} for row in store
                if row["cik"] == cik and row["taxonomy"] == taxonomy and row["concept"] == concept
                and unit in (None, row["unit"]) and row["form"] == form
                and fiscal_year in (None, row["fiscal_year"])
                and fiscal_period in (None, row["fiscal_period"])]
        return sorted(rows, key=lambda row: row["end_date"], reverse=True)

    request = {"company": CIK, "concept": CONCEPT, "period": period}
    return FactsService(CONFIG, lookup=lookup).search(request, timeout_seconds=30)


def answered(result):
    return [(fact["value"], fact["accession"], fact["end_date"], fact["fiscal_year"],
             fact["fiscal_period"]) for fact in result["facts"]]


@pytest.fixture(autouse=True)
def database_url(monkeypatch):
    monkeypatch.setenv(DATABASE_ENVIRONMENT, "postgresql+psycopg://unused")


@pytest.mark.parametrize(("period", "expected"), [
    # The defect: the quarter ended 2026-01-31 (filer label 2025 Q3) answered this label.
    pytest.param("Q3 FY2025", ("583926000", "0000915779-25-000061", "2025-01-25", 2025, "Q3"),
                 id="Q3-FY2025"),
    pytest.param("Q3 FY2026", ("630096000", "0001628280-26-014553", "2026-01-31", 2026, "Q3"),
                 id="Q3-FY2026"),
    pytest.param("Q1 FY2025", ("226088000", "0000915779-24-000083", "2024-07-27", 2025, "Q1"),
                 id="Q1-FY2025"),
    pytest.param("Q1 FY2026", ("218972000", "0000915779-25-000174", "2025-08-02", 2026, "Q1"),
                 id="Q1-FY2026"),
    # No 10-K has closed fiscal 2027 yet: the year after the last 10-K.
    pytest.param("Q1 FY2027", ("234565000", "0001628280-26-060057", "2026-08-01", 2027, "Q1"),
                 id="Q1-FY2027"),
    # Filer labels that were already consistent stay.
    pytest.param("Q3 FY2024", ("602203000", "0000915779-24-000007", "2024-01-27", 2024, "Q3"),
                 id="Q3-FY2024"),
    pytest.param("FY2026", ("838706000", "0001628280-26-045262", "2026-05-02", 2026, "FY"),
                 id="FY2026"),
])
def test_a_fiscal_label_answers_the_report_the_company_names_so(period, expected):
    result = search(period)

    assert result["status"] == "ok"
    assert answered(result) == [expected]


def test_a_report_date_answers_its_own_report_not_a_later_comparative():
    result = search("2025-01-25")

    assert answered(result) == [("583926000", "0000915779-25-000061", "2025-01-25", 2025, "Q3")]


def test_latest_resolves_to_the_fiscal_year_the_company_names():
    result = search("latest")

    assert result["resolved_period"] == {"fiscal_year": 2027, "fiscal_period": "Q1",
                                         "end_date": "2026-08-01"}


@pytest.mark.parametrize(("period", "accession"), [
    ("Q1 FY2026", "0000915779-25-000174"),
    ("Q3 FY2026", "0001628280-26-014553"),
])
def test_a_fact_dated_after_an_annual_reports_period_does_not_move_that_period(period, accession):
    # An amount the FY2025 10-K reports for the next fiscal year ends with fiscal 2026, after the
    # quarters of fiscal 2026 (Crawford's and NVIDIA's 10-Ks hold such facts).
    payload = companyfacts()
    payload["facts"]["us-gaap"][
        "DefinedBenefitPlanAmountToBeAmortizedFromAccumulatedOtherComprehensiveIncomeLossNextFiscalYear"
    ] = {"units": {"USD": entries([("0000915779-25-000102", "10-K", 2025, "FY", "2025-06-25",
                                     "2025-04-27", "2026-05-02", 1000000)])}}

    result = search(period, payload)

    assert [fact["accession"] for fact in result["facts"]] == [accession]


def test_without_an_annual_report_the_filer_labels_stand():
    quarters_only = tuple(row for row in RECORDED_REVENUE if row[1] == "10-Q")
    payload = companyfacts(quarters_only)
    payload["facts"] = {"us-gaap": {CONCEPT: payload["facts"]["us-gaap"][CONCEPT]}}

    stored = {(row["accession"], row["fiscal_year"], row["fiscal_period"])
              for row in fact_rows(CIK, "DAKT", payload)}

    assert ("0001628280-26-014553", 2025, "Q3") in stored
    assert ("0000915779-25-000174", 2025, "Q1") in stored


@pytest.mark.integration
def test_facts_loaded_into_postgres_answer_the_label_the_company_names(
        facts_database_url, monkeypatch):
    cik = f"9{uuid.uuid4().int % 10**9:09d}"  # synthetic, ten digits as a company is named
    monkeypatch.setenv(DATABASE_ENVIRONMENT, facts_database_url)
    load_facts(cik, "TESTDAKT", companyfacts(), database_url=facts_database_url)
    try:
        results = {period: FactsService(CONFIG).search(
            {"company": cik, "concept": CONCEPT, "period": period}, timeout_seconds=30)
            for period in ("Q3 FY2025", "Q3 FY2026")}
    finally:
        engine = create_engine(facts_database_url)
        try:
            with engine.begin() as connection:
                connection.execute(text("DELETE FROM facts WHERE cik = :cik"), {"cik": cik})
        finally:
            engine.dispose()

    assert [(fact["value"], fact["accession"]) for fact in results["Q3 FY2025"]["facts"]] == [
        ("583926000.0000", "0000915779-25-000061")]
    assert [(fact["value"], fact["accession"]) for fact in results["Q3 FY2026"]["facts"]] == [
        ("630096000.0000", "0001628280-26-014553")]
