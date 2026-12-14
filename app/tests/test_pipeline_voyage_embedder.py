"""Offline tests for the Voyage embeddings adapter against a recorded-response double."""

import json

import httpx
import pytest

from sec_rag.pipeline.embedder import EmbeddingError
from sec_rag.pipeline.voyage_embedder import VoyageEmbedder

ENDPOINT = "https://embeddings.example.test/v1/embeddings"
MODEL = "configured-voyage-model"
SECRET = "test-voyage-secret"


def recorded_response(vectors, *, indexes=None):
    """The shape of the response documented at https://docs.voyageai.com/reference/embeddings-api."""
    order = indexes if indexes is not None else range(len(vectors))
    return {
        "object": "list",
        "data": [{"object": "embedding", "embedding": vector, "index": index}
                 for vector, index in zip(vectors, order, strict=True)],
        "model": MODEL,
        "usage": {"total_tokens": 8},
    }


def embedder(handler, *, dimensions=3, api_key=SECRET, output_dimension_supported=True):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return VoyageEmbedder(
        endpoint=ENDPOINT, model=MODEL, dimensions=dimensions, api_key=api_key, client=client,
        output_dimension_supported=output_dimension_supported)


@pytest.mark.asyncio
@pytest.mark.parametrize(("method", "input_type"),
                         [("embed_documents", "document"), ("embed_queries", "query")])
async def test_the_request_names_model_input_type_dimensions_and_carries_only_the_texts(method, input_type):
    seen = []

    async def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=recorded_response([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]))

    vectors = await getattr(embedder(respond), method)(["first text", "second text"])

    assert len(seen) == 1
    assert str(seen[0].url) == ENDPOINT
    assert seen[0].headers["Authorization"] == f"Bearer {SECRET}"
    assert json.loads(seen[0].content) == {
        "input": ["first text", "second text"], "model": MODEL, "input_type": input_type,
        "output_dimension": 3, "output_dtype": "float",
    }
    assert vectors == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]


@pytest.mark.asyncio
async def test_a_model_without_the_dimension_option_is_called_without_it_and_keeps_its_native_size():
    seen = []

    async def respond(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        if "output_dimension" in seen[-1]:
            return httpx.Response(400, json={"detail": "output_dimension is not supported"})
        return httpx.Response(200, json=recorded_response([[0.1, 0.2, 0.3]]))

    adapter = embedder(respond, output_dimension_supported=False)

    assert await adapter.embed_documents(["text"]) == [[0.1, 0.2, 0.3]]
    assert seen == [{"input": ["text"], "model": MODEL, "input_type": "document",
                     "output_dtype": "float"}]


@pytest.mark.asyncio
async def test_a_model_without_the_dimension_option_still_must_return_the_configured_size():
    async def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=recorded_response([[0.1, 0.2]]))

    with pytest.raises(EmbeddingError, match="invalid response"):
        await embedder(respond, output_dimension_supported=False).embed_queries(["text"])


@pytest.mark.asyncio
async def test_vectors_are_returned_in_input_order_whatever_the_response_order():
    async def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=recorded_response(
            [[2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]], indexes=[1, 0, 2]))

    assert await embedder(respond).embed_queries(["a", "b", "c"]) == [
        [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]


@pytest.mark.asyncio
async def test_a_large_input_is_sent_in_batches(monkeypatch):
    monkeypatch.setattr("sec_rag.pipeline.voyage_embedder._BATCH_SIZE", 2)
    batches = []

    async def respond(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        batches.append(texts)
        return httpx.Response(200, json=recorded_response([[float(len(t)), 0.0, 0.0] for t in texts]))

    vectors = await embedder(respond).embed_documents(["a", "bb", "ccc"])

    assert batches == [["a", "bb"], ["ccc"]]
    assert [vector[0] for vector in vectors] == [1.0, 2.0, 3.0]


def test_the_adapter_reports_provider_model_and_dimensions():
    adapter = VoyageEmbedder(
        endpoint=ENDPOINT, model=MODEL, dimensions=1024, api_key=SECRET,
        output_dimension_supported=True)
    assert (adapter.provider, adapter.model, adapter.dimensions) == ("voyage", MODEL, 1024)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [
    httpx.TimeoutException("provider timeout"),
    httpx.HTTPStatusError("provider error", request=httpx.Request("POST", ENDPOINT),
                          response=httpx.Response(429)),
])
async def test_provider_failures_map_to_a_safe_error(failure):
    async def respond(request: httpx.Request) -> httpx.Response:
        raise failure

    with pytest.raises(EmbeddingError) as error:
        await embedder(respond).embed_queries(["query"])

    assert str(error.value) == "Embedding provider request failed"


@pytest.mark.asyncio
async def test_an_error_status_maps_to_a_safe_error():
    async def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"detail": f"bad request with {SECRET}"})

    with pytest.raises(EmbeddingError) as error:
        await embedder(respond).embed_documents(["text"])

    assert SECRET not in str(error.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    {"unexpected": []},
    {"data": "not a list"},
    recorded_response([[0.1, 0.2, 0.3]]),  # one vector for two inputs
    recorded_response([[0.1, 0.2], [0.3, 0.4]]),  # wrong dimensions
    recorded_response([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], indexes=[0, 0]),
    recorded_response([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], indexes=[0, 5]),
    recorded_response([[0.1, 0.2, "x"], [0.4, 0.5, 0.6]]),
    recorded_response([[0.1, 0.2, float("inf")], [0.4, 0.5, 0.6]]),
    {"data": [{"embedding": [0.1, 0.2, 0.3], "index": 0}, "junk"]},
])
async def test_a_malformed_response_is_refused(body):
    async def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=json.dumps(body, allow_nan=True))

    with pytest.raises(EmbeddingError, match="invalid response"):
        await embedder(respond).embed_documents(["first", "second"])


@pytest.mark.asyncio
async def test_without_an_api_key_no_request_is_sent(monkeypatch):
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    calls = []

    async def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=recorded_response([[0.1, 0.2, 0.3]]))

    with pytest.raises(EmbeddingError):
        await embedder(respond, api_key=None).embed_queries(["query"])
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("texts", [[], [""], ["  "], [1]])
async def test_empty_input_is_refused_before_any_request(texts):
    async def respond(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    with pytest.raises(ValueError):
        await embedder(respond).embed_documents(texts)


@pytest.mark.parametrize("arguments", [
    {"endpoint": ""}, {"model": " "}, {"dimensions": 0}, {"dimensions": 1.5},
    {"output_dimension_supported": None}, {"output_dimension_supported": 1},
])
def test_invalid_construction_is_refused(arguments):
    valid = {"endpoint": ENDPOINT, "model": MODEL, "dimensions": 3, "api_key": SECRET,
             "output_dimension_supported": True}
    with pytest.raises(ValueError):
        VoyageEmbedder(**{**valid, **arguments})
