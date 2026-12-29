"""Shared behavioral contract for ChunkIndex implementations."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable

import pytest

from sec_rag.pipeline.chunk_index import (
    ChunkFilters,
    ChunkIndex,
    ChunkRecord,
    stable_point_id,
)


def _run(awaitable):
    return asyncio.run(awaitable)


def _chunk(
    accession: str,
    start: int,
    vector: tuple[float, ...] = (1.0, 0.0),
    *,
    generation: str = "generation-a",
    cik: str = "0000000001",
    form: str = "10-K",
    year: int = 2025,
) -> ChunkRecord:
    return ChunkRecord(
        generation=generation,
        accession=accession,
        start=start,
        end=start + len(f"text {start}"),
        label="Item 1",
        text=f"text {start}",
        vector=vector,
        cik=cik,
        form=form,
        year=year,
    )


def chunk_index_contract(make_index: Callable[[], ChunkIndex]) -> None:
    """Assertions reusable by the in-memory fake and storage adapters."""

    async def exercise() -> None:
        index = make_index()
        await index.initialize(vector_size=2)
        first = _chunk("0000000001-25-000001", 0)
        second = _chunk("0000000002-25-000001", 5, (0.0, 1.0), cik="0000000002")
        other_generation = _chunk("0000000001-25-000001", 0, (0.0, 1.0), generation="generation-b")

        first_id = stable_point_id(first)
        assert first_id == stable_point_id(first)
        assert first_id != stable_point_id(other_generation)
        await index.write([first, second, other_generation])
        await index.write([first, second, other_generation])
        assert await index.count() == 3
        assert await index.verify("generation-a", expected_count=2)
        assert not await index.verify("generation-a", expected_count=3)
        assert await index.holds("generation-a", expected_count=2)
        assert not await index.holds("generation-a", expected_count=3)

        scoped = await index.search(
            (1.0, 0.0),
            filters=ChunkFilters(accessions=("0000000002-25-000001",)),
            limit=10,
        )
        assert [result.chunk.accession for result in scoped] == ["0000000002-25-000001"]
        assert (
            await index.search((1.0, 0.0), filters=ChunkFilters(cik="0000000002"), limit=10)
            == scoped
        )
        unfiltered = await index.search((1.0, 0.0), filters=ChunkFilters(), limit=10)
        assert (
            await index.search((1.0, 0.0), filters=ChunkFilters(form="10-K"), limit=10)
            == unfiltered
        )
        assert (
            await index.search((1.0, 0.0), filters=ChunkFilters(year=2025), limit=10) == unfiltered
        )
        assert await index.search((1.0, 0.0), filters=ChunkFilters(form="10-Q"), limit=10) == []
        assert await index.search((1.0, 0.0), filters=ChunkFilters(year=2024), limit=10) == []

        only_b = await index.search(
            (1.0, 0.0), filters=ChunkFilters(generations=("generation-b",)), limit=10
        )
        assert [result.chunk for result in only_b] == [other_generation]
        both = await index.search(
            (1.0, 0.0), filters=ChunkFilters(generations=("generation-b", "generation-a")), limit=10
        )
        assert len(both) == 3
        assert await index.search(
            (1.0, 0.0), filters=ChunkFilters(generations=("generation-z",)), limit=10
        ) == []

        await index.delete_generation("generation-a")
        assert await index.count() == 1
        assert await index.verify("generation-b", expected_count=1)
        remaining = await index.search(
            (0.0, 1.0), filters=ChunkFilters(generation="generation-b"), limit=10
        )
        assert len(remaining) == 1 and remaining[0].chunk == other_generation

    _run(exercise())


def test_in_memory_chunk_index_contract() -> None:
    from sec_rag.pipeline.chunk_index import InMemoryChunkIndex

    chunk_index_contract(InMemoryChunkIndex)


def test_in_memory_search_orders_by_cosine_similarity() -> None:
    from sec_rag.pipeline.chunk_index import InMemoryChunkIndex

    async def exercise() -> None:
        index = InMemoryChunkIndex()
        await index.initialize(vector_size=2)
        await index.write([_chunk("a", 0, (0.0, 1.0)), _chunk("b", 0, (3.0, 4.0))])
        results = await index.search((1.0, 0.0), filters=ChunkFilters(), limit=2)
        assert [result.chunk.accession for result in results] == ["b", "a"]
        assert results[0].score == pytest.approx(0.6)
        assert results[1].score == pytest.approx(0.0)

    _run(exercise())


@pytest.mark.parametrize(
    "invalid",
    [
        lambda: _chunk("", 0),
        lambda: _chunk("a", -1),
        lambda: _chunk("a", 0, (math.nan, 0.0)),
        lambda: _chunk("a", 0, (0.0, 0.0)),
    ],
)
def test_write_rejects_invalid_records(invalid) -> None:
    from sec_rag.pipeline.chunk_index import InMemoryChunkIndex

    async def exercise() -> None:
        index = InMemoryChunkIndex()
        await index.initialize(vector_size=2)
        with pytest.raises(ValueError):
            await index.write([invalid()])
        assert await index.count() == 0

    _run(exercise())


def test_search_rejects_invalid_queries() -> None:
    from sec_rag.pipeline.chunk_index import InMemoryChunkIndex

    async def exercise() -> None:
        index = InMemoryChunkIndex()
        await index.initialize(vector_size=2)
        for vector, limit in [((1.0,), 1), ((math.inf, 0.0), 1), ((0.0, 0.0), 1), ((1.0, 0.0), 0)]:
            with pytest.raises(ValueError):
                await index.search(vector, filters=ChunkFilters(), limit=limit)

    _run(exercise())


def test_write_validates_entire_batch_before_storing_any_chunk() -> None:
    from sec_rag.pipeline.chunk_index import InMemoryChunkIndex

    async def exercise() -> None:
        index = InMemoryChunkIndex()
        await index.initialize(vector_size=2)
        with pytest.raises(ValueError):
            await index.write([_chunk("valid", 0), _chunk("invalid", 0, (1.0,))])
        assert await index.count() == 0

    _run(exercise())
