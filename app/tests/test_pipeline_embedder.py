"""Embedding port and adapter behavior tests."""

import json
from types import SimpleNamespace

import httpx
import pytest
from openai import AsyncOpenAI

from sec_rag.config import Settings
from sec_rag.pipeline.embedder import EmbeddingError, FakeEmbedder, OpenAIEmbedder

MODEL = "text-embedding-3-small"
DIMENSIONS = 1536


def _openai(settings, client) -> OpenAIEmbedder:
    return OpenAIEmbedder(settings, model=MODEL, dimensions=DIMENSIONS, client=client)


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        OPENAI_API_KEY="test-key-never-log",
        SEC_USER_AGENT="Test Runner test@example.com",
        QDRANT_URL="http://127.0.0.1:6333",
        DATABASE_URL="postgresql+psycopg://user:password@localhost/sec_rag",
    )


@pytest.mark.asyncio
async def test_fake_keeps_query_and_document_paths_separate():
    embedder = FakeEmbedder(dimensions=2)

    documents = await embedder.embed_documents(["document text"])
    queries = await embedder.embed_queries(["query text"])

    assert documents == [[13.0, 0.0]]
    assert queries == [[10.0, 0.0]]
    assert embedder.document_calls == [["document text"]]
    assert embedder.query_calls == [["query text"]]


@pytest.mark.asyncio
async def test_openai_adapter_sends_batches_and_orders_returned_vectors(monkeypatch):
    calls = []

    class Embeddings:
        async def create(self, *, input, model, dimensions, encoding_format):
            assert encoding_format == "float"
            calls.append((input, model, dimensions))
            return SimpleNamespace(
                data=[
                    SimpleNamespace(index=index, embedding=[float(len(text))] * dimensions)
                    for index, text in reversed(list(enumerate(input)))
                ]
            )

    class Client:
        embeddings = Embeddings()

    embedder = _openai(_settings(), Client())
    monkeypatch.setattr("sec_rag.pipeline.embedder._BATCH_SIZE", 2)
    vectors = await embedder.embed_documents(["a", "bb", "ccc"])

    assert [len(vector) for vector in vectors] == [1536, 1536, 1536]
    assert [vector[0] for vector in vectors] == [1.0, 2.0, 3.0]
    assert calls == [
        (["a", "bb"], "text-embedding-3-small", 1536),
        (["ccc"], "text-embedding-3-small", 1536),
    ]


@pytest.mark.asyncio
async def test_openai_adapter_uses_the_configured_model_and_size_not_settings():
    calls = []

    class Embeddings:
        async def create(self, *, input, model, dimensions, encoding_format):
            calls.append((model, dimensions))
            return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[0.0] * dimensions)])

    class Client:
        embeddings = Embeddings()

    settings = _settings().model_copy(update={"EMBEDDING_MODEL": "text-embedding-3-large"})
    embedder = OpenAIEmbedder(settings, model="configured-model", dimensions=3, client=Client())
    await embedder.embed_queries(["q"])

    assert (embedder.provider, embedder.model, embedder.dimensions) == ("openai", "configured-model", 3)
    assert calls == [("configured-model", 3)]


@pytest.mark.asyncio
async def test_openai_adapter_parses_a_provider_response_without_network():
    # Authored in the shape of the documented embeddings response (not captured from the provider).
    recorded = {
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3] + [0.0] * 1533}],
        "model": "text-embedding-3-small",
        "usage": {"prompt_tokens": 5, "total_tokens": 5},
    }

    async def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        body = json.loads(request.content)
        assert body == {
            "input": ["A recorded filing chunk"],
            "model": "text-embedding-3-small",
            "dimensions": 1536,
            "encoding_format": "float",
        }
        return httpx.Response(200, json=recorded)

    transport = httpx.MockTransport(respond)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = AsyncOpenAI(api_key="test-key-never-log", http_client=http_client)
        try:
            vectors = await _openai(_settings(), client).embed_queries(
                ["A recorded filing chunk"]
            )
        finally:
            await client.close()

    assert len(vectors) == 1
    assert len(vectors[0]) == 1536
    assert vectors[0][:3] == [0.1, 0.2, 0.3]


@pytest.mark.asyncio
async def test_provider_error_text_does_not_expose_configured_secret():
    secret = "test-key-never-log"

    class Embeddings:
        async def create(self, **kwargs):
            raise RuntimeError(f"request failed with {secret}")

    class Client:
        embeddings = Embeddings()

    with pytest.raises(EmbeddingError) as error:
        await _openai(_settings(), Client()).embed_queries(["query"])

    assert secret not in str(error.value)
