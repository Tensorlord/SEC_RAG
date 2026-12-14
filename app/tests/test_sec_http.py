"""Contract checks for SEC requests passing through the shared budget."""

import httpx
import pytest

from sec_rag.pipeline.request_budget import RequestPriority
from sec_rag.pipeline.sec_http import PrimaryDocumentFetcher, SecHttpClient

ARCHIVE_URL_TEMPLATE = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"


class RecordingBudget:
    def __init__(self):
        self.acquisitions = []

    async def acquire(self, priority):
        self.acquisitions.append(priority)


@pytest.mark.asyncio
async def test_each_retry_is_budgeted_and_uses_declared_user_agent():
    budget = RecordingBudget()
    paths = []
    delays = []
    outcomes = iter((429, 503, 200))

    async def respond(request):
        paths.append(request.url.path)
        assert request.headers["User-Agent"] == "Research Team contact@example.com"
        status = next(outcomes)
        headers = {"Retry-After": "0.25"} if status == 429 else {}
        return httpx.Response(status, headers=headers, text="ok", request=request)

    async def sleep(delay):
        delays.append(delay)

    client = SecHttpClient(
        budget, timeout_seconds=2, retry_attempts=3, retry_backoff_seconds=1,
        transport=httpx.MockTransport(respond), user_agent="Research Team contact@example.com",
        sleep=sleep, uniform=lambda low, high: high,
    )
    try:
        response = await client.get("https://data.sec.gov/submissions/CIK1.json",
                                   priority=RequestPriority.BACKGROUND)
        assert response.text == "ok"
    finally:
        await client.aclose()

    assert paths == ["/submissions/CIK1.json"] * 3
    assert budget.acquisitions == [RequestPriority.BACKGROUND] * 3
    assert delays == [0.25, 2]


@pytest.mark.asyncio
async def test_primary_fetcher_routes_request_through_injected_http():
    budget = RecordingBudget()
    requests = []

    async def respond(request):
        requests.append(request.url.path)
        return httpx.Response(200, text="filing", request=request)

    client = SecHttpClient(
        budget, timeout_seconds=2, retry_attempts=1, retry_backoff_seconds=1,
        transport=httpx.MockTransport(respond), user_agent="Research contact@example.com",
    )
    fetcher = PrimaryDocumentFetcher(client, ARCHIVE_URL_TEMPLATE)
    filing = {"accession": "0000000001-23-000001", "cik": "1",
              "primary_document": "annual-report.htm"}
    try:
        result = await fetcher.fetch(filing, priority=RequestPriority.BACKGROUND)
    finally:
        await client.aclose()

    assert result == "filing"
    assert requests == ["/Archives/edgar/data/1/000000000123000001/annual-report.htm"]
    assert budget.acquisitions == [RequestPriority.BACKGROUND]


def test_user_agent_is_required():
    with pytest.raises(ValueError, match="SEC_USER_AGENT"):
        SecHttpClient(RecordingBudget(), timeout_seconds=2, retry_attempts=1,
                      retry_backoff_seconds=1, user_agent="missing contact")


def test_runtime_composition_binds_operator_budget_settings(monkeypatch):
    import sec_rag.pipeline.request_budget as budget_module
    from sec_rag.pipeline.sec_http import build_request_budget

    class BuiltBudget:
        def __init__(self, engine, *, total_rate, foreground_share):
            self.args = engine, total_rate, foreground_share

    monkeypatch.setattr(budget_module, "PostgresRequestBudget", BuiltBudget)
    engine = object()
    budget = build_request_budget(engine, {"sec_total_rate": 8, "sec_foreground_share": 6})
    assert budget.args == (engine, 8, 6)
