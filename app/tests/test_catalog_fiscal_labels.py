"""Fiscal labels of catalog filings, from catalog refresh through filings search.

The fiscal year of a quarterly report is the fiscal year its company's annual report names for
the year that report closes. Daktronics (CIK 0000915779, fiscal year ending near May 1) is the
recorded case: SEC company facts (read 2026-12-11) label its 10-Q for the quarter ended
2026-01-31 ``fy`` 2025 ``fp`` Q3, the same label as the 10-Q for the quarter ended 2025-01-25,
while its 10-K for the year ended 2026-05-02 is labelled ``fy`` 2026. Daktronics itself calls the
quarter ended 2026-01-31 the third quarter of fiscal 2026.
"""

import pytest

from sec_rag.catalog import CatalogConfig
from sec_rag.pipeline.catalog_refresh import CatalogRefresher
from sec_rag.pipeline.catalog_search import CatalogSearch
from sec_rag.pipeline.job_store import FakeJobStore
from sec_rag.pipeline.state_stores import MemoryCatalogStore

CIK = "0000915779"
CLOCK = 1_800_000_000.0
CONFIG = CatalogConfig(
    freshness_seconds=3600,
    http_timeout_seconds=20,
    ticker_url="https://www.sec.gov/files/company_tickers.json",
    submissions_url="https://data.sec.gov/submissions/CIK{cik}.json",
    history_url="https://data.sec.gov/submissions/{name}",
    companyfacts_url="https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json",
    primary_document_url="https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}",
)

# (accession, form, report date, company-facts fy, company-facts fp), as SEC published them.
DAKTRONICS_FILINGS = (
    ("0000915779-24-000007", "10-Q", "2024-01-27", 2024, "Q3"),
    ("0000915779-24-000025", "10-K", "2024-04-27", 2024, "FY"),
    ("0000915779-24-000083", "10-Q", "2024-07-27", 2025, "Q1"),
    ("0000915779-25-000061", "10-Q", "2025-01-25", 2025, "Q3"),
    ("0000915779-25-000102", "10-K", "2025-04-26", 2025, "FY"),
    ("0000915779-25-000174", "10-Q", "2025-08-02", 2025, "Q1"),
    ("0001628280-26-014553", "10-Q", "2026-01-31", 2025, "Q3"),
    ("0001628280-26-045262", "10-K", "2026-05-02", 2026, "FY"),
    ("0001628280-26-060057", "10-Q", "2026-08-01", 2026, "Q1"),
)


class RecordedSec:
    """The SEC client of a refresh: submissions and company facts built from ``filings``."""

    def __init__(self, filings):
        submissions = {
            "cik": int(CIK), "name": "DAKTRONICS INC", "tickers": ["DAKT"],
            "filings": {"files": [], "recent": {
                "accessionNumber": [row[0] for row in filings],
                "form": [row[1] for row in filings],
                "reportDate": [row[2] for row in filings],
                "filingDate": [row[2] for row in filings],
                "primaryDocument": ["report.htm" for _ in filings],
            }},
        }
        facts = [{"accn": accession, "form": form, "fy": fy, "fp": fp, "end": report_date, "val": 1}
                 for accession, form, report_date, fy, fp in filings]
        companyfacts = {"facts": {"dei": {"EntityCommonStockSharesOutstanding": {
            "units": {"shares": facts}}}}}
        self.responses = {
            CONFIG.submissions_url.format(cik=CIK): submissions,
            CONFIG.companyfacts_url.format(cik=CIK): companyfacts,
        }

    async def get_json(self, url, priority=None):
        return self.responses[url]


async def search(filings, period, form):
    store = MemoryCatalogStore()
    await CatalogRefresher(CONFIG, RecordedSec(filings), store, clock=lambda: CLOCK).refresh(CIK)
    return await CatalogSearch(store, CONFIG, FakeJobStore(), clock=lambda: CLOCK).search(
        "DAKT", period, form)


@pytest.mark.parametrize(("period", "expected_accession"), (
    ("Q3 FY2025", "0000915779-25-000061"),  # gating case G-DAKT-Q3-FY2025
    ("Q3 FY2026", "0001628280-26-014553"),  # filer label fy 2025; the 10-K closing its year is 2026
    ("Q1 FY2026", "0000915779-25-000174"),  # filer label fy 2025, same defect
    ("Q1 FY2025", "0000915779-24-000083"),  # filer label already the closing 10-K's year
    ("Q3 FY2024", "0000915779-24-000007"),
    ("Q1 FY2027", "0001628280-26-060057"),  # no 10-K closes its year yet: the year after the last one
))
@pytest.mark.asyncio
async def test_a_quarter_takes_the_fiscal_year_of_the_annual_report_that_closes_its_year(
        period, expected_accession):
    result = await search(DAKTRONICS_FILINGS, period, "10-Q")

    assert result["status"] == "ok"
    assert [bundle["accessions"] for bundle in result["bundles"]] == [[expected_accession]]


@pytest.mark.asyncio
async def test_annual_reports_keep_their_company_facts_labels():
    result = await search(DAKTRONICS_FILINGS, "FY2026", "10-K")

    assert result["status"] == "ok"
    assert [bundle["accessions"] for bundle in result["bundles"]] == [["0001628280-26-045262"]]


@pytest.mark.asyncio
async def test_a_quarter_without_a_labelled_annual_report_within_a_year_keeps_its_own_label():
    quarters_only = tuple(row for row in DAKTRONICS_FILINGS if row[1] == "10-Q")

    result = await search(quarters_only, "Q3 FY2025", "10-Q")

    # Without an annual report the filer's labels stand, and two quarters claim Q3 FY2025.
    assert result["status"] == "needs_user_choice"
    assert result["reason"] == "competing_report_bundles"
    assert [bundle["accessions"] for bundle in result["bundles"]] == [
        ["0000915779-25-000061"], ["0001628280-26-014553"]]
