"""Disposable-Qdrant adapter contract and collection configuration checks."""

from __future__ import annotations

import asyncio
import os
import uuid

import httpx
import pytest
from qdrant_client import models
from qdrant_client.http.exceptions import UnexpectedResponse

from sec_rag.pipeline.chunk_index import ChunkFilters, ChunkRecord, stable_point_id
from sec_rag.pipeline.qdrant_chunk_index import QdrantChunkIndex
from tests.test_pipeline_chunk_index import chunk_index_contract

_QDRANT_URL = os.environ.get("QDRANT_URL")


def _chunk(
    accession: str,
    start: int,
    vector: tuple[float, ...] = (1.0, 0.0),
    *,
    generation: str = "generation-a",
    cik: str = "0000000001",
    form: str = "10-K",
    year: int = 2025,
    text: str | None = None,
) -> ChunkRecord:
    content = text if text is not None else f"text {start}"
    return ChunkRecord(
        generation=generation,
        accession=accession,
        start=start,
        end=start + len(content),
        label="Item 1",
        text=content,
        vector=vector,
        cik=cik,
        form=form,
        year=year,
    )


def _make_index() -> QdrantChunkIndex:
    assert _QDRANT_URL is not None
    return QdrantChunkIndex(
        _QDRANT_URL, f"chunk_contract_{uuid.uuid4().hex}"
    )


@pytest.mark.skipif(_QDRANT_URL is None, reason="set QDRANT_URL to disposable Qdrant")
def test_qdrant_chunk_index_contract() -> None:
    chunk_index_contract(_make_index)


@pytest.mark.skipif(_QDRANT_URL is None, reason="set QDRANT_URL to disposable Qdrant")
def test_collection_configuration_point_id_and_lexical_search() -> None:
    async def exercise() -> None:
        index = _make_index()
        try:
            await index.initialize(vector_size=2)
            collection = await index._client.get_collection(index._collection_name)
            dense = collection.config.params.vectors["dense"]
            assert dense.size == 2
            assert dense.distance == models.Distance.COSINE
            assert dense.on_disk is True
            assert dense.hnsw_config.m == 16
            assert dense.hnsw_config.ef_construct == 128
            assert dense.quantization_config.scalar.type == models.ScalarType.INT8
            assert dense.quantization_config.scalar.always_ram is True
            assert collection.config.params.sparse_vectors["lexical"].modifier == models.Modifier.IDF
            assert collection.payload_schema["cik"].data_type == "keyword"
            assert collection.payload_schema["form"].data_type == "keyword"
            assert collection.payload_schema["year"].data_type == "integer"

            first = _chunk("0000000001-25-000001", 0, (1.0, 0.0))
            second = _chunk(
                "0000000002-25-000001", 0, (0.0, 1.0),
                generation="generation-b",
                cik="0000000002",
                text="cash balance declined",
            )
            expected_id = "29b19676-a67c-54e8-bb1f-623d01a6f345"
            assert stable_point_id(first) == expected_id
            await index.write([first, second])
            stored, _ = await index._client.scroll(
                collection_name=index._collection_name, limit=10, with_payload=False
            )
            assert {str(point.id) for point in stored} == {
                expected_id,
                "6571f30e-1a35-5b04-bec1-477a78cf83b5",
            }
            lexical = await index.search(
                (1.0, 0.0),
                filters=ChunkFilters(),
                limit=1,
                lexical_query="text",
            )
            assert lexical[0].chunk == first
        finally:
            await index._client.delete_collection(index._collection_name)
            await index.close()

    asyncio.run(exercise())


class _RecordingClient:
    """Stands in for the Qdrant client: records upsert batch sizes, counts stored points."""

    def __init__(self, *, drop_last: int = 0) -> None:
        self.batches: list[int] = []
        self.stored: set = set()
        self.drop_last = drop_last

    async def upsert(self, *, collection_name, points, wait):
        self.batches.append(len(points))
        self.stored.update(point.id for point in points)

    async def count(self, *, collection_name, count_filter, exact):
        return models.CountResult(count=len(self.stored) - self.drop_last)


def _offline_index(client: _RecordingClient) -> QdrantChunkIndex:
    index = QdrantChunkIndex("http://qdrant.invalid:6333", "unused")
    index._client = client
    index._vector_size = 2
    return index


class _FailingClient:
    """Stands in for the Qdrant client: every count and query is answered with an HTTP error."""

    def __init__(self, *, status_code: int, has_collection: bool) -> None:
        self.status_code = status_code
        self.has_collection = has_collection

    async def count(self, **_: object):
        raise UnexpectedResponse(self.status_code, "error", b"", httpx.Headers())

    query_points = count

    async def collection_exists(self, collection_name):
        return self.has_collection


@pytest.mark.parametrize("lexical_query", [None, "revenue"], ids=["dense", "lexical"])
def test_lost_collection_has_no_passages_and_holds_no_generation(lexical_query) -> None:
    index = _offline_index(_FailingClient(status_code=404, has_collection=False))

    async def exercise() -> None:
        found = await index.search(
            (1.0, 0.0), filters=ChunkFilters(), limit=1, lexical_query=lexical_query)
        assert found == []
        assert not await index.holds("generation-a", expected_count=1)

    asyncio.run(exercise())


@pytest.mark.parametrize(("status_code", "has_collection"), [(404, True), (500, False)],
                         ids=["not_found_with_the_collection", "server_error"])
def test_other_failures_of_the_store_stay_errors(status_code, has_collection) -> None:
    index = _offline_index(
        _FailingClient(status_code=status_code, has_collection=has_collection))

    async def exercise() -> None:
        with pytest.raises(UnexpectedResponse):
            await index.search((1.0, 0.0), filters=ChunkFilters(), limit=1)
        with pytest.raises(UnexpectedResponse):
            await index.holds("generation-a", expected_count=1)

    asyncio.run(exercise())


def _filing(count: int) -> list[ChunkRecord]:
    return [_chunk("0000000001-25-000001", start * 10) for start in range(count)]


def test_write_of_more_than_one_batch_issues_several_requests_and_verifies_the_count() -> None:
    client = _RecordingClient()
    asyncio.run(_offline_index(client).write(_filing(600)))
    assert client.batches == [256, 256, 88]
    assert len(client.stored) == 600


def test_write_of_one_batch_is_one_request() -> None:
    client = _RecordingClient()
    asyncio.run(_offline_index(client).write(_filing(256)))
    assert client.batches == [256]


def test_write_fails_when_the_stored_count_falls_short() -> None:
    client = _RecordingClient(drop_last=1)
    with pytest.raises(RuntimeError, match="holds 599 points after writing 600"):
        asyncio.run(_offline_index(client).write(_filing(600)))


@pytest.mark.skipif(_QDRANT_URL is None, reason="set QDRANT_URL to disposable Qdrant")
def test_filing_above_the_single_request_limit_indexes() -> None:
    dimensions = 1536  # the deployed vector size; one point is about 25 KB on the wire
    chunk_count = 1600  # above the 32 MiB request limit when sent in one upsert

    async def exercise() -> None:
        index = _make_index()
        try:
            await index.initialize(vector_size=dimensions)
            text = "Competition and supply constraints may affect results. " * 8
            vector = tuple(1.0 / (1 + position) for position in range(dimensions))
            chunks = [
                ChunkRecord(
                    generation="large-filing", accession="0000000001-25-000001",
                    start=start * len(text), end=(start + 1) * len(text), label="Item 1",
                    text=text, vector=vector, cik="0000000001", form="10-K", year=2025,
                )
                for start in range(chunk_count)
            ]
            await index.write(chunks)
            assert await index.verify("large-filing", expected_count=chunk_count)
        finally:
            await index._client.delete_collection(index._collection_name)
            await index.close()

    asyncio.run(exercise())


@pytest.mark.skipif(_QDRANT_URL is None, reason="set QDRANT_URL to disposable Qdrant")
def test_lexical_channel_changes_the_ranking_and_keeps_the_filters_and_generations() -> None:
    """Hybrid search through the real index: the lexical term lifts a chunk that the dense
    vector ranks second, and the accession and generation filters bind both channels."""

    async def exercise() -> None:
        index = _make_index()
        try:
            await index.initialize(vector_size=2)
            dense_best = _chunk("0000000001-25-000001", 0, (1.0, 0.0), text="cash and equivalents")
            lexical_best = _chunk("0000000001-25-000001", 100, (0.6, 0.8), text="segment revenue grew")
            stale = _chunk("0000000001-25-000001", 200, (1.0, 0.0), generation="generation-old",
                           text="revenue revenue revenue")
            foreign = _chunk("0000000009-25-000001", 0, (1.0, 0.0), cik="0000000009",
                             text="revenue revenue revenue")
            await index.write([dense_best, lexical_best, stale, foreign])
            scope = ChunkFilters(accessions=("0000000001-25-000001",), generations=("generation-a",))

            dense_only = await index.search((1.0, 0.0), filters=scope, limit=1)
            hybrid = await index.search((1.0, 0.0), filters=scope, limit=1, lexical_query="revenue")
            hybrid_pool = await index.search((1.0, 0.0), filters=scope, limit=5, lexical_query="revenue")

            assert [result.chunk for result in dense_only] == [dense_best]
            assert [result.chunk for result in hybrid] == [lexical_best]
            # the stale generation and the other accession never enter either channel
            assert {result.chunk.start for result in hybrid_pool} == {0, 100}
            assert {result.chunk.generation for result in hybrid_pool} == {"generation-a"}
            assert {result.chunk.accession for result in hybrid_pool} == {"0000000001-25-000001"}
        finally:
            await index._client.delete_collection(index._collection_name)
            await index.close()

    asyncio.run(exercise())
