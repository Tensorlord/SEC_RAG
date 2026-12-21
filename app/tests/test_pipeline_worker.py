from __future__ import annotations

import asyncio
import os
import sys
import time
import uuid
from typing import Any

import pytest

from sec_rag.bulk.parsing import ParsingConfig
from sec_rag.pipeline.chunk_index import InMemoryChunkIndex
from sec_rag.pipeline.chunker import CharacterChunker
from sec_rag.pipeline.deferred_chunk_index import DeferredChunkIndex
from sec_rag.pipeline.embedder import EmbeddingError, FakeEmbedder
from sec_rag.pipeline.job_store import FakeJobStore
from sec_rag.pipeline.parser import FilingSection, HtmlFilingParser, ParsedFiling
from sec_rag.pipeline.worker import MAX_LEASE_RECLAIMS, Pipeline, PipelineConfig
from sec_rag.pipeline.worker_service import run_worker
from tests.chunker_builders import fixed_chunker


class Fetcher:
    async def fetch(self, request: dict[str, Any], budget: Any) -> tuple[bytes, dict[str, Any]]:
        return b"filing", request


class Parser:
    def parse(self, raw: bytes, metadata: dict[str, Any]) -> ParsedFiling:
        source = raw.decode()
        return ParsedFiling(metadata["accession"], source, (FilingSection("Item 1", 0, len(source)),), metadata)


class CrashOnceIndex(InMemoryChunkIndex):
    def __init__(self) -> None:
        super().__init__()
        self.crash = True

    async def write(self, chunks: Any) -> None:
        if self.crash:
            self.crash = False
            await super().write(chunks)
            raise asyncio.CancelledError
        await super().write(chunks)


def _run(awaitable: Any) -> Any:
    if sys.platform == "win32":
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            return runner.run(awaitable)
    return asyncio.run(awaitable)


def test_worker_resumes_after_embed_without_reembedding_and_cleans_old_generation() -> None:
    async def run() -> None:
        store, embedder, index = FakeJobStore(), FakeEmbedder(dimensions=2), CrashOnceIndex()
        pipeline = Pipeline(
            store=store, fetcher=Fetcher(), parser=Parser(), chunker=fixed_chunker(3),
            embedder=embedder, index=index, budget=object(), config=PipelineConfig(vector_size=2, lease_seconds=1),
        )
        await pipeline.submit("filing-1", {"accession": "a", "cik": "1", "form": "10-K", "year": 2025})
        try:
            await pipeline.run_once("first")
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("worker should simulate abrupt cancellation")
        assert len(embedder.document_calls) == 1
        finished = await pipeline.run_once("second")
        assert finished is not None and finished.status == "ready"
        assert len(embedder.document_calls) == 1
        assert await index.count(finished.generation) == 2
        assert await index.count() == 2
        assert finished.abandoned_generations == ()

    _run(run())


def test_filing_is_not_ready_until_generation_verifies() -> None:
    async def run() -> None:
        store, index = FakeJobStore(), InMemoryChunkIndex()

        class InvalidVerifier(InMemoryChunkIndex):
            async def verify(self, generation: str, *, expected_count: int) -> bool:
                return False

        index = InvalidVerifier()
        pipeline = Pipeline(
            store=store, fetcher=Fetcher(), parser=Parser(), chunker=fixed_chunker(20),
            embedder=FakeEmbedder(dimensions=2), index=index, budget=object(),
            config=PipelineConfig(vector_size=2, lease_seconds=2),
        )
        job = await pipeline.submit("filing-2", {"accession": "b", "cik": "1", "form": "10-K", "year": 2025})
        try:
            await pipeline.run_once("worker")
        except RuntimeError:
            pass
        else:
            raise AssertionError("invalid index must fail verification")
        assert (await store.get(job.id)).status != "ready"

    _run(run())


def test_worker_fails_malformed_job_and_continues_to_next_job() -> None:
    async def run() -> None:
        store = FakeJobStore()
        pipeline = Pipeline(
            store=store, fetcher=Fetcher(), parser=Parser(), chunker=fixed_chunker(20),
            embedder=FakeEmbedder(dimensions=2), index=InMemoryChunkIndex(), budget=object(),
            config=PipelineConfig(vector_size=2, lease_seconds=2),
        )
        malformed = await pipeline.submit("missing-cik", {"accession": "a"})
        valid = await pipeline.submit(
            "valid-job", {"accession": "b", "cik": "1", "form": "10-K", "year": 2025}
        )
        stop = asyncio.Event()
        original_run_once = pipeline.run_once
        processed = 0

        async def stop_after_queue(worker_id: str):
            nonlocal processed
            result = await original_run_once(worker_id)
            if result is not None:
                processed += 1
            if processed == 2:
                stop.set()
            return result

        pipeline.run_once = stop_after_queue
        await run_worker(pipeline, stop, worker_id="test-worker")

        failed = await store.get(malformed.id)
        assert failed.status == "failed"
        assert failed.error == {"code": "invalid_job_payload"}
        assert (await store.get(valid.id)).status == "ready"

    _run(run())


def _pipeline(store: FakeJobStore, *, parser: Any = None, fetcher: Any = None, lease_seconds: float = 2,
              index: Any = None) -> Pipeline:
    return Pipeline(
        store=store, fetcher=fetcher or Fetcher(), parser=parser or Parser(),
        chunker=fixed_chunker(20), embedder=FakeEmbedder(dimensions=2),
        index=index or InMemoryChunkIndex(), budget=object(),
        config=PipelineConfig(vector_size=2, lease_seconds=lease_seconds),
    )


def _request(accession: str) -> dict[str, Any]:
    return {"accession": accession, "cik": "1", "form": "10-K", "year": 2025}


def test_parse_longer_than_the_lease_keeps_heartbeating_and_the_job_becomes_ready() -> None:
    lease_seconds, parse_seconds = 0.4, 1.0

    class BlockingParser(Parser):
        def parse(self, raw: bytes, metadata: dict[str, Any]) -> ParsedFiling:
            time.sleep(parse_seconds)  # synchronous CPU-bound work, as a real HTML parse is
            return super().parse(raw, metadata)

    class CountingStore(FakeJobStore):
        heartbeats = 0

        async def heartbeat(self, *args: Any, **kwargs: Any) -> Any:
            self.heartbeats += 1
            return await super().heartbeat(*args, **kwargs)

    async def run() -> None:
        store = CountingStore()
        pipeline = _pipeline(store, parser=BlockingParser(), lease_seconds=lease_seconds)
        job = await pipeline.submit("slow-parse", _request("a"))
        finished = await pipeline.run_once("worker")
        assert finished is not None and finished.status == "ready"
        assert (await store.get(job.id)).status == "ready"
        # The lease is renewed every third of its length while the parser blocks a thread.
        assert store.heartbeats >= 2

    _run(run())


def test_job_that_keeps_losing_its_lease_fails_with_an_error_and_does_not_starve_newer_jobs() -> None:
    async def run() -> None:
        store, index = FakeJobStore(), InMemoryChunkIndex()
        pipeline = _pipeline(store, index=index)
        poison = await pipeline.submit("poison", _request("old"))
        newer = await pipeline.submit("newer", _request("new"))
        # Each worker takes the oldest job and dies; its lease expires unrenewed.
        for _ in range(MAX_LEASE_RECLAIMS + 1):
            claimed = await store.claim("dying-worker", lease_seconds=0.01)
            assert claimed is not None and claimed.id == poison.id
            await asyncio.sleep(0.03)

        failed = await pipeline.run_once("worker")
        assert failed is not None and failed.id == poison.id and failed.status == "failed"
        assert failed.error == {"code": "lease_reclaim_limit"}

        finished = await pipeline.run_once("worker")
        assert finished is not None and finished.id == newer.id and finished.status == "ready"

        # A new request for the failed filing gets a fresh budget of attempts.
        retried = await pipeline.submit("poison", _request("old"))
        assert retried.id == poison.id and retried.status == "queued" and retried.reclaims == 0
        done = await pipeline.run_once("worker")
        assert done is not None and done.id == poison.id and done.status == "ready"

    _run(run())


# --- a retry after the vector store came back empty ---


class ExternalStoreIndex(InMemoryChunkIndex):
    """A store outside the worker process: it can be unreachable and can lose its collection.

    As Qdrant does, it refuses to read, write or delete while the collection does not exist.
    """

    def __init__(self) -> None:
        super().__init__()
        self.reachable = True
        self.has_collection = False

    def lose_data(self) -> None:
        self._chunks = {}
        self.has_collection = False

    async def initialize(self, *, vector_size: int) -> None:
        self._connect()
        await super().initialize(vector_size=vector_size)
        self.has_collection = True

    async def write(self, chunks: Any) -> None:
        self._require_collection()
        await super().write(chunks)

    async def delete_generation(self, generation: str) -> None:
        self._require_collection()
        await super().delete_generation(generation)

    async def count(self, generation: str | None = None) -> int:
        self._require_collection()
        return await super().count(generation)

    def _connect(self) -> None:
        if not self.reachable:
            raise ConnectionError("All connection attempts failed")

    def _require_collection(self) -> None:
        self._connect()
        if not self.has_collection:
            raise RuntimeError("404 Not Found: the collection does not exist")


@pytest.mark.parametrize("worker_restarted", [True, False], ids=["restarted_worker", "running_worker"])
def test_retry_of_a_job_that_failed_on_an_unreachable_store_is_ready_on_an_empty_store(
    worker_restarted: bool,
) -> None:
    async def run() -> None:
        store, external = FakeJobStore(), ExternalStoreIndex()

        def worker() -> Pipeline:
            return _pipeline(store, index=DeferredChunkIndex(lambda: external))

        pipeline = worker()
        await pipeline.submit("earlier", _request("earlier"))
        assert (await pipeline.run_once("worker")).status == "ready"

        external.reachable = False
        job = await pipeline.submit("filing", _request("a"))
        with pytest.raises(ConnectionError):
            await pipeline.run_once("worker")
        assert (await store.get(job.id)).status == "failed"

        external.reachable = True
        external.lose_data()
        if worker_restarted:
            pipeline = worker()
        await pipeline.submit("filing", _request("a"))
        finished = await pipeline.run_once("worker")

        assert finished is not None and finished.id == job.id and finished.status == "ready"
        assert await external.count(finished.generation) == finished.manifest["chunks"]
        assert finished.abandoned_generations == ()

    _run(run())


@pytest.mark.skipif("QDRANT_URL" not in os.environ, reason="set QDRANT_URL to disposable Qdrant")
def test_retry_of_a_failed_job_is_ready_on_a_qdrant_without_the_collection() -> None:
    from sec_rag.pipeline.qdrant_chunk_index import QdrantChunkIndex

    class UnavailableEmbedder(FakeEmbedder):
        async def embed_documents(self, texts: Any) -> Any:
            raise EmbeddingError("Embedding provider request failed")

    async def run() -> None:
        store, collection = FakeJobStore(), f"retry_{uuid.uuid4().hex}"
        backend = QdrantChunkIndex(os.environ["QDRANT_URL"], collection)

        def worker(embedder: FakeEmbedder) -> Pipeline:
            return Pipeline(
                store=store, fetcher=Fetcher(), parser=Parser(), chunker=fixed_chunker(20),
                embedder=embedder, index=DeferredChunkIndex(lambda: backend), budget=object(),
                config=PipelineConfig(vector_size=2, lease_seconds=30),
            )

        # The first attempt fails before it writes, so no collection exists for the retry.
        failing = worker(UnavailableEmbedder(dimensions=2))
        job = await failing.submit("filing", _request("a"))
        with pytest.raises(EmbeddingError):
            await failing.run_once("worker")

        try:
            pipeline = worker(FakeEmbedder(dimensions=2))
            await pipeline.submit("filing", _request("a"))
            finished = await pipeline.run_once("worker")
            assert finished is not None and finished.id == job.id and finished.status == "ready"
            assert await backend.count(finished.generation) == finished.manifest["chunks"]
        finally:
            await backend._client.delete_collection(collection)
            await backend.close()

    _run(run())


# --- the job key covers every index-variant parameter ---

REQUEST = {"accession": "a", "cik": "1", "form": "10-K", "year": 2025}


class ConfiguredEmbedder(FakeEmbedder):
    def __init__(self, *, provider: str, model: str, dimensions: int) -> None:
        super().__init__(dimensions=dimensions)
        self._provider, self._model = provider, model

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def model(self) -> str:
        return self._model


def _job_key(*, parser=None, chunker=None, embedder=None) -> str:
    embedder = embedder or ConfiguredEmbedder(provider="openai", model="model-a", dimensions=4)

    async def run() -> str:
        pipeline = Pipeline(
            store=FakeJobStore(), fetcher=Fetcher(), parser=parser or Parser(),
            chunker=chunker or CharacterChunker(
                max_characters=100, overlap_characters=10, boundary="block",
                boundary_window_characters=20),
            embedder=embedder, index=InMemoryChunkIndex(), budget=object(),
            config=PipelineConfig(vector_size=embedder.dimensions),
        )
        return (await pipeline.submit("filing", REQUEST)).idempotency_key

    return _run(run())


def test_the_job_key_is_stable_for_equal_parameters() -> None:
    assert _job_key() == _job_key()


def test_the_job_key_changes_with_the_parser_version() -> None:
    def versioned(parser_version):
        return HtmlFilingParser(ParsingConfig(
            schema_version=1, parser_version=parser_version, allowed_forms=("10-K",),
            fallback_encoding="windows-1252"))

    assert _job_key(parser=versioned("parser-1")) == _job_key(parser=versioned("parser-1"))
    assert _job_key(parser=versioned("parser-1")) != _job_key(parser=versioned("parser-2"))


def test_the_job_key_changes_with_each_chunker_and_embedder_parameter() -> None:
    def variant(**changes):
        parameters = {"max_characters": 100, "overlap_characters": 10, "boundary": "block",
                      "boundary_window_characters": 20, **changes}
        return _job_key(chunker=CharacterChunker(**parameters))

    keys = {
        "base": _job_key(),
        "max_characters": variant(max_characters=101),
        "overlap_characters": variant(overlap_characters=11),
        "boundary": variant(boundary="fixed"),
        "boundary_window_characters": variant(boundary_window_characters=21),
        "provider": _job_key(embedder=ConfiguredEmbedder(provider="voyage", model="model-a", dimensions=4)),
        "model": _job_key(embedder=ConfiguredEmbedder(provider="openai", model="model-b", dimensions=4)),
        "dimensions": _job_key(embedder=ConfiguredEmbedder(provider="openai", model="model-a", dimensions=5)),
    }
    assert len(set(keys.values())) == len(keys), keys
