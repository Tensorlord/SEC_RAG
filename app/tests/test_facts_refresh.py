import asyncio

import pytest

from sec_rag.pipeline.facts_refresh import TrackedCompany, load_company_facts, refresh_facts
from sec_rag.pipeline.request_budget import RequestPriority

CIK = "0000000001"
LATEST_FILED = "2025-01-01"


class FakeBudget:
    def __init__(self):
        self.priorities = []

    async def acquire(self, priority):
        self.priorities.append(priority)


class FakeSecClient:
    def __init__(self, submissions):
        self.submissions = submissions
        self.submission_calls = []
        self.companyfacts_calls = []

    async def get_submissions(self, cik):
        self.submission_calls.append(cik)
        return self.submissions[cik]

    async def get_companyfacts(self, cik):
        self.companyfacts_calls.append(cik)
        return {"facts": {}}


def recent_filings(forms, filing_dates):
    return {"filings": {"recent": {"form": forms, "filingDate": filing_dates}}}


def company(cik=CIK, ticker="ONE"):
    return TrackedCompany(cik, ticker, LATEST_FILED)


def refresh(companies, submissions):
    """Run one refresh; return what the SEC client, the budget and the loader saw."""
    client, budget, loaded = FakeSecClient(submissions), FakeBudget(), []

    async def run():
        return await refresh_facts(
            client,
            budget,
            companies=companies,
            database_url="postgresql://fixture",
            fact_loader=lambda cik, ticker, payload, *, database_url: loaded.append(cik) or 1,
        )

    return asyncio.run(run()), client, budget, loaded


def test_refresh_fetches_facts_only_after_new_10k_or_10q_and_uses_background_budget():
    new_quarterly, old_annual, only_other_forms = "0000000001", "0000000002", "0000000003"
    submissions = {
        new_quarterly: recent_filings(["8-K", "10-Q"], ["2025-02-01", "2025-02-02"]),
        old_annual: recent_filings(["10-K"], [LATEST_FILED]),
        only_other_forms: recent_filings(["8-K"], ["2025-02-02"]),
    }
    companies = [company(cik, ticker) for cik, ticker in
                 [(new_quarterly, "NEWQ"), (old_annual, "OLDK"), (only_other_forms, "OTHER")]]

    result, client, budget, loaded = refresh(companies, submissions)

    assert client.submission_calls == [new_quarterly, old_annual, only_other_forms]
    assert client.companyfacts_calls == [new_quarterly]
    assert loaded == [new_quarterly]
    assert result == {new_quarterly: 1}
    # One permit per submissions request and one for the single companyfacts request.
    assert budget.priorities == [RequestPriority.BACKGROUND] * 4


def test_refresh_loads_facts_for_a_10k_filed_after_the_latest_known_filing():
    result, client, _, loaded = refresh([company()], {CIK: recent_filings(["10-K"], ["2025-01-02"])})

    assert result == {CIK: 1}
    assert client.companyfacts_calls == loaded == [CIK]


@pytest.mark.parametrize(
    "recent",
    [
        recent_filings(["8-K"], ["2025-01-02"]),  # newer, but not an annual or quarterly report
        recent_filings(["10-Q"], [LATEST_FILED]),  # a report, but not newer than the latest known
        recent_filings(["10-Q"], []),  # a report without a filing date
    ],
)
def test_refresh_skips_a_company_without_a_new_10k_or_10q(recent):
    result, client, budget, loaded = refresh([company()], {CIK: recent})

    assert result == {}
    assert client.submission_calls == [CIK]
    assert client.companyfacts_calls == loaded == []
    assert budget.priorities == [RequestPriority.BACKGROUND]


def test_named_companies_are_loaded_whether_or_not_they_filed_a_report_lately():
    with_tickers, without_a_ticker = "0000000001", "0000000002"
    client = FakeSecClient({
        with_tickers: {"tickers": ["ONE", "ONE.B"], **recent_filings(["8-K"], ["2025-02-02"])},
        without_a_ticker: {"tickers": [], **recent_filings([], [])},
    })
    loaded = []

    def loader(cik, ticker, payload, *, database_url):
        loaded.append((cik, ticker, payload, database_url))
        return len(loaded)

    result = asyncio.run(load_company_facts(
        client, ["1", without_a_ticker], database_url="postgresql://fixture", fact_loader=loader,
    ))

    assert result == {with_tickers: 1, without_a_ticker: 2}
    assert client.companyfacts_calls == [with_tickers, without_a_ticker]
    assert loaded == [
        (with_tickers, "ONE", {"facts": {}}, "postgresql://fixture"),
        (without_a_ticker, "", {"facts": {}}, "postgresql://fixture"),
    ]


def test_refresh_derives_tracked_companies_from_facts_table(monkeypatch):
    from sec_rag.pipeline import facts_refresh

    expected = [TrackedCompany("0000000001", "ONE", "2025-01-01")]

    class Result:
        def all(self):
            return [("0000000001", "ONE", "2025-01-01")]

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute(self, query):
            return Result()

    class Engine:
        disposed = False

        def connect(self):
            return Connection()

        def dispose(self):
            self.disposed = True

    engine = Engine()
    monkeypatch.setattr(facts_refresh, "_make_engine", lambda _: engine)
    assert facts_refresh.tracked_companies("postgresql://fixture") == expected
    assert engine.disposed
