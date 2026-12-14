"""Offline tests for the Voyage hosted reranker adapter."""

import json

import httpx
import pytest

from sec_rag.pipeline.reranker import RerankCandidate, RerankerUnavailable, VoyageReranker

# Authored in the shape of the response documented at https://docs.voyageai.com/reference/reranker-api.
RESPONSE = {"data": [{"index": 1, "relevance_score": 0.91}, {"index": 0, "relevance_score": 0.42}]}
RERANKER_ENDPOINT = "https://reranker.example.test/v1/rerank"
RERANKER_MODEL = "configured-model"


@pytest.fixture
def candidates():
    return [RerankCandidate("private-id-a", "Revenue increased."),
            RerankCandidate("private-id-b", "Operating costs declined.")]


@pytest.mark.asyncio
async def test_voyage_sends_only_query_and_candidate_text_and_orders_by_the_response(candidates):
    async def respond(request: httpx.Request) -> httpx.Response:
        assert request.url == RERANKER_ENDPOINT
        assert request.headers["Authorization"] == "Bearer test-voyage-secret"
        assert json.loads(request.content) == {
            "query": "What happened to revenue?",
            "documents": [candidate.text for candidate in candidates],
            "model": RERANKER_MODEL,
        }
        return httpx.Response(200, json=RESPONSE)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await VoyageReranker(
            endpoint=RERANKER_ENDPOINT, model=RERANKER_MODEL,
            api_key="test-voyage-secret", client=client,
        ).rerank(
            "What happened to revenue?", candidates
        )

    assert [candidate.candidate_id for candidate in result] == ["private-id-b", "private-id-a"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [
    httpx.TimeoutException("provider timeout"),
    httpx.HTTPStatusError("provider error", request=httpx.Request("POST", "https://example.test"),
                          response=httpx.Response(503)),
])
async def test_provider_failures_map_to_safe_unavailable(candidates, failure):
    async def respond(request: httpx.Request) -> httpx.Response:
        raise failure

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        reranker = VoyageReranker(
            endpoint=RERANKER_ENDPOINT, model=RERANKER_MODEL,
            api_key="test-voyage-secret", client=client,
        )
        with pytest.raises(RerankerUnavailable) as error:
            await reranker.rerank("query", candidates)

    assert "test-voyage-secret" not in str(error.value)
    assert "provider" not in str(error.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    {"data": [{"index": 0, "relevance_score": 0.5}]},
    {"data": [{"index": 0, "relevance_score": 0.5},
              {"index": 0, "relevance_score": 0.4}]},
    {"data": [{"index": 3, "relevance_score": 0.5},
              {"index": 1, "relevance_score": 0.4}]},
    {"data": [{"index": 0, "relevance_score": "high"},
              {"index": 1, "relevance_score": 0.4}]},
    {"unexpected": []},
])
async def test_malformed_response_maps_to_unavailable(candidates, body):
    async def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(RerankerUnavailable):
            await VoyageReranker(
                endpoint=RERANKER_ENDPOINT, model=RERANKER_MODEL,
                api_key="test-voyage-secret", client=client,
            ).rerank(
                "query", candidates
            )


@pytest.mark.asyncio
async def test_missing_secret_maps_to_unavailable_without_fallback(candidates, monkeypatch):
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    with pytest.raises(RerankerUnavailable):
        await VoyageReranker(endpoint=RERANKER_ENDPOINT, model=RERANKER_MODEL).rerank(
            "query", candidates
        )


@pytest.mark.asyncio
async def test_adapter_reads_key_from_required_secret_environment(candidates, monkeypatch):
    monkeypatch.setenv("VOYAGE_API_KEY", "resolved-from-secret-store")

    async def respond(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer resolved-from-secret-store"
        return httpx.Response(200, json={"data": [
            {"index": 0, "relevance_score": 0.7},
            {"index": 1, "relevance_score": 0.2},
        ]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await VoyageReranker(
            endpoint=RERANKER_ENDPOINT, model=RERANKER_MODEL, client=client
        ).rerank("query", candidates)

    assert result == candidates


@pytest.mark.asyncio
async def test_total_request_deadline_maps_to_unavailable(candidates, monkeypatch):
    import asyncio

    monkeypatch.setattr("sec_rag.pipeline.reranker._CALL_TIMEOUT_SECONDS", 0.001)

    async def respond(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1)
        return httpx.Response(200, json={"data": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(RerankerUnavailable):
            await VoyageReranker(
                endpoint=RERANKER_ENDPOINT, model=RERANKER_MODEL,
                api_key="test-voyage-secret", client=client,
            ).rerank(
                "query", candidates
            )
