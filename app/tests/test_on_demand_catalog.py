"""Catalog contract exercised through the production refresh and search classes.

Searches run on CatalogSearch over the in-memory state store, the same class the
runtime composes over Postgres. Expected statuses follow the catalog contract in ON_DEMAND_CLI.md: a plausible
choice or an unverifiable label is ``needs_user_choice``; a single verified
bundle is ``ok``; an absent report in a fresh catalog is ``not_found``.
"""

import json
from pathlib import Path

import httpx
import pytest

from sec_rag.catalog import (
    CatalogConfig,
    _validate_filing,
    validate_accession,
)
from sec_rag.pipeline.catalog_refresh import CatalogRefresher
from sec_rag.pipeline.catalog_search import CatalogSearch
from sec_rag.pipeline.job_store import FakeJobStore
from sec_rag.pipeline.state_stores import MemoryCatalogStore

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures/on_demand/catalog-v1.json").read_text(encoding="utf-8")
)
SEC_FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures/on_demand/catalog-sec-responses-v1.json").read_text(encoding="utf-8")
)
COMPANY_FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures/on_demand/catalog-company-resolution-v1.json").read_text(encoding="utf-8")
)


def make_config():
    return CatalogConfig.from_mapping(FIXTURE["config"])


class FixtureHttp:
    """Async SEC client returning the recorded responses, as SecHttpClient.get_json does."""

    def __init__(self):
        self.responses = dict(SEC_FIXTURE["responses"])
        self.calls = []

    async def get_json(self, url, priority=None):
        self.calls.append(url)
        response = self.responses.get(url, {"status": 404, "body": {}})
        reply = httpx.Response(response["status"], json=response["body"],
                               request=httpx.Request("GET", url))
        reply.raise_for_status()
        return reply.json()


async def seed(store, filing_refs):
    """Store fixture filings as a finished refresh would leave them."""
    company = FIXTURE["company"]
    await store.replace_company(
        company["cik"], company["name"], FIXTURE["clock"], "revision-1",
        [*company["tickers"], company["cik"]],
        [FIXTURE["filings"][ref] for ref in filing_refs],
    )


def make_search(store, clock=None):
    return CatalogSearch(store, make_config(), FakeJobStore(), clock=clock or (lambda: FIXTURE["clock"]))


@pytest.mark.asyncio
async def test_missing_catalog_requires_refresh():
    scenario = FIXTURE["missing_catalog"]
    result = await make_search(MemoryCatalogStore()).search(**scenario["request"])
    assert result["status"] == scenario["expected_status"]
    assert result["freshness"] == "missing"
    assert result["bundles"] == []


@pytest.mark.parametrize("scenario_name", FIXTURE["search_scenarios"])
@pytest.mark.asyncio
async def test_catalog_bundle_search(scenario_name):
    scenario = FIXTURE["search_scenarios"][scenario_name]
    store = MemoryCatalogStore()
    await seed(store, scenario["filing_refs"])
    request = {"form": None, **scenario["request"]}

    result = await make_search(store).search(**request)

    assert result["status"] == scenario["expected_status"]
    assert result.get("reason") == scenario["expected_reason"]
    assert [bundle["accessions"] for bundle in result["bundles"]] == scenario["expected_accessions"]
    saved = await store.get(result["snapshot_id"])
    assert saved["selectable"] is scenario["expected_selectable"]
    assert saved["bundles"] == result["bundles"]


@pytest.mark.parametrize("scenario_name", ("bounded-fiscal-year", "bounded-quarter", "bounded-unverified"))
@pytest.mark.asyncio
async def test_fiscal_search_is_bounded_to_form_and_report_date(scenario_name):
    scenario = FIXTURE["search_scenarios"][scenario_name]
    store = MemoryCatalogStore()
    await seed(store, scenario["filing_refs"])

    result = await make_search(store).search(form=None, **scenario["request"])

    assert result["status"] == scenario["expected_status"]
    assert result.get("reason") == scenario["expected_reason"]
    assert [bundle["accessions"] for bundle in result["bundles"]] == scenario["expected_accessions"]


@pytest.mark.asyncio
async def test_fiscal_search_with_unlabelled_report_in_window_needs_user_choice():
    verified = FIXTURE["filings"]["k-original"]
    unlabelled = FIXTURE["filings"]["unlabelled-current-k"]
    store = MemoryCatalogStore()
    await seed(store, ["k-original"])
    search = make_search(store)
    assert (await search.search("EXAM", "FY2024", None))["status"] == "ok"
    # An unlabelled report of the same window makes the label unverifiable.
    await seed(store, ["k-original", "unlabelled-current-k"])
    result = await search.search("EXAM", "FY2024", None)
    assert result["status"] == "needs_user_choice"
    assert result["reason"] == "fiscal_period_not_verified"
    assert [bundle["accessions"] for bundle in result["bundles"]] == [
        [verified["accession"]], [unlabelled["accession"]]
    ]


@pytest.mark.asyncio
async def test_fiscal_search_only_checks_in_window_amendments():
    original = FIXTURE["filings"]["k-original"]
    in_window = FIXTURE["filings"]["orphan-current-k"]
    old_orphan = {**FIXTURE["filings"]["historical-orphan-amendment"],
                  "accession": "0000123456-97-000012", "form": "10-K/A"}
    company = FIXTURE["company"]

    async def run(filings):
        store = MemoryCatalogStore()
        await store.replace_company(company["cik"], company["name"], FIXTURE["clock"], "revision-1",
                                    ["EXAM"], filings)
        return await make_search(store).search("EXAM", "FY2024", None)

    clean = await run([original, old_orphan])
    assert clean["status"] == "ok"
    assert [bundle["accessions"] for bundle in clean["bundles"]] == [[original["accession"]]]

    flagged = await run([original, in_window, old_orphan])
    assert flagged["status"] == "needs_user_choice"
    assert flagged["reason"] == "ambiguous_amendment_relationship"


@pytest.mark.asyncio
async def test_expired_catalog_cannot_answer_latest_or_absence():
    expected = FIXTURE["stale"]
    scenario = FIXTURE["search_scenarios"][expected["scenario"]]
    store = MemoryCatalogStore()
    await seed(store, scenario["filing_refs"])
    search = make_search(store, clock=lambda: FIXTURE["expired_clock"])

    latest = await search.search(**{"form": None, **scenario["request"]})
    assert latest["status"] == expected["expected_search_status"]
    assert latest["reason"] == expected["expected_reason"]
    assert latest["freshness"] == "stale"

    absent = await search.search("EXAM", "2022-12-31", "10-K")
    assert absent["status"] == "refresh_required"


def test_catalog_metadata_never_returns_provider_answer_text():
    expected = FIXTURE["metadata_isolation"]
    row = {**FIXTURE["filings"][expected["source_filing"]], **expected["provider_fields"]}
    cleaned = _validate_filing(row, FIXTURE["company"]["cik"])
    assert all(field not in cleaned for field in expected["excluded_fields"])
    assert cleaned["accession"] == row["accession"]


@pytest.mark.asyncio
async def test_sec_refresh_reads_recent_and_history_without_text_or_cache():
    config = make_config()
    http, store = FixtureHttp(), MemoryCatalogStore()
    refresher = CatalogRefresher(config, http, store, clock=lambda: FIXTURE["clock"])

    refreshed = await refresher.refresh(SEC_FIXTURE["company"])

    assert refreshed["filing_count"] == SEC_FIXTURE["expected_filing_count"]
    result = await CatalogSearch(store, config, FakeJobStore(), clock=lambda: FIXTURE["clock"]).search(
        **SEC_FIXTURE["request"])
    assert result["status"] == SEC_FIXTURE["expected_status"]
    assert result["bundles"][0]["accessions"] == SEC_FIXTURE["expected_accessions"]
    assert (await store.filing(SEC_FIXTURE["expected_accessions"][0]))["primary_document_url"] == SEC_FIXTURE["expected_document_url"]
    assert await store.filing(SEC_FIXTURE["expected_history_accession"]) is not None
    relationship = SEC_FIXTURE["expected_amendment_relationship"]
    stored = await store.filing(relationship["accession"])
    assert all(stored[field] == value for field, value in relationship.items())
    assert (await store.filing(SEC_FIXTURE["expected_empty_document_accession"]))["primary_document_url"] is None
    assert set(http.calls) >= set(SEC_FIXTURE["responses"])
    http.calls.clear()
    await refresher.refresh(SEC_FIXTURE["company"])
    assert set(http.calls) >= set(SEC_FIXTURE["responses"])


@pytest.mark.parametrize("scenario_name", COMPANY_FIXTURE["scenarios"])
@pytest.mark.asyncio
async def test_company_resolution_returns_typed_public_refresh_result(scenario_name):
    scenario = COMPANY_FIXTURE["scenarios"][scenario_name]
    config = make_config()
    http, store = FixtureHttp(), MemoryCatalogStore()
    http.responses[config.ticker_url] = scenario["ticker_response"]

    result = await CatalogRefresher(config, http, store, clock=lambda: FIXTURE["clock"]).refresh(
        scenario["request"]["company"])

    assert {key: result[key] for key in scenario["expected"]} == scenario["expected"]
    assert http.calls == [config.ticker_url]
    search = await make_search(store).search(form=None, **scenario["request"])
    assert search["status"] == scenario["expected_search_status"]
    assert not search["bundles"]


@pytest.mark.asyncio
async def test_failed_sec_history_refresh_preserves_prior_catalog():
    config = make_config()
    http, store = FixtureHttp(), MemoryCatalogStore()
    refresher = CatalogRefresher(config, http, store, clock=lambda: FIXTURE["clock"])
    await refresher.refresh(SEC_FIXTURE["company"])
    search = CatalogSearch(store, config, FakeJobStore(), clock=lambda: FIXTURE["clock"])
    before = await search.search(**SEC_FIXTURE["request"])
    failure = SEC_FIXTURE["failed_history"]
    http.responses[failure["url"]] = failure["response"]

    with pytest.raises(httpx.HTTPStatusError):
        await refresher.refresh(SEC_FIXTURE["company"])

    after = await search.search(**SEC_FIXTURE["request"])
    assert after["status"] == SEC_FIXTURE["expected_status"]
    assert after["revision"] == before["revision"]
    assert after["bundles"] == before["bundles"]


@pytest.mark.parametrize("failure_name", SEC_FIXTURE["provider_failures"])
@pytest.mark.asyncio
async def test_invalid_sec_metadata_cannot_publish_refresh(failure_name):
    config = make_config()
    http, store = FixtureHttp(), MemoryCatalogStore()
    refresher = CatalogRefresher(config, http, store, clock=lambda: FIXTURE["clock"])
    await refresher.refresh(SEC_FIXTURE["company"])
    search = CatalogSearch(store, config, FakeJobStore(), clock=lambda: FIXTURE["clock"])
    before = await search.search(**SEC_FIXTURE["request"])
    failure = SEC_FIXTURE["provider_failures"][failure_name]
    http.responses[failure["url"]] = failure["response"]

    with pytest.raises(ValueError):
        await refresher.refresh(SEC_FIXTURE["company"])

    after = await search.search(**SEC_FIXTURE["request"])
    assert after["status"] == SEC_FIXTURE["expected_status"]
    assert after["revision"] == before["revision"]


@pytest.mark.parametrize("failure_name", FIXTURE["invalid_config_scenarios"])
def test_invalid_config_rejected_at_loading_boundary(tmp_path, failure_name):
    scenario = FIXTURE["invalid_config_scenarios"][failure_name]
    config = dict(FIXTURE["config"])
    if "remove" in scenario:
        del config[scenario["remove"]]
    else:
        config[scenario["field"]] = scenario["value"]
    path = tmp_path / FIXTURE["config_filename"]
    path.write_text(json.dumps({"schema_version": FIXTURE["schema_version"], "catalog": config}), encoding="utf-8")
    with pytest.raises(ValueError):
        CatalogConfig.load(path)


@pytest.mark.parametrize("accession", FIXTURE["invalid_accessions"])
def test_invalid_accession_is_rejected(accession):
    with pytest.raises(ValueError):
        validate_accession(accession)

