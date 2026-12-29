"""Chunk index that builds its backend on first use."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence

from sec_rag.pipeline.chunk_index import ChunkFilters, ChunkIndex, ChunkRecord, SearchResult


class DeferredChunkIndex:
    """Delay backend construction and initialization until an operation needs them.

    Commands that never read or write chunks neither import the vector-store client
    nor contact the store. `initialize` only records the requested vector size; the
    backend is built and initialized by the first operation that uses it, except
    `holds`, which builds it without initializing it.
    """

    def __init__(self, factory: Callable[[], ChunkIndex]) -> None:
        self._factory = factory
        self._backend: ChunkIndex | None = None
        self._vector_size: int | None = None
        self._initialized = False
        self._lock = asyncio.Lock()

    async def initialize(self, *, vector_size: int) -> None:
        if type(vector_size) is not int or vector_size < 1:
            raise ValueError("vector_size must be a positive integer")
        async with self._lock:
            if self._vector_size is not None and self._vector_size != vector_size:
                raise ValueError("index is already initialized with a different vector size")
            self._vector_size = vector_size
            if self._backend is not None:
                await self._backend.initialize(vector_size=vector_size)
                self._initialized = True

    async def close(self) -> None:
        backend = self._backend
        close = getattr(backend, "close", None)
        if close is not None:
            await close()

    async def write(self, chunks: Sequence[ChunkRecord]) -> None:
        await (await self._ready()).write(chunks)

    async def verify(self, generation: str, *, expected_count: int) -> bool:
        return await (await self._ready()).verify(generation, expected_count=expected_count)

    async def holds(self, generation: str, *, expected_count: int) -> bool:
        # Not through _ready: asking what the store holds must not create its collection.
        return await self._built().holds(generation, expected_count=expected_count)

    async def search(self, vector: Sequence[float], *, filters: ChunkFilters, limit: int,
                     lexical_query: str | None = None) -> list[SearchResult]:
        return await (await self._ready()).search(
            vector, filters=filters, limit=limit, lexical_query=lexical_query)

    async def delete_generation(self, generation: str) -> None:
        await (await self._ready()).delete_generation(generation)

    async def count(self, generation: str | None = None) -> int:
        return await (await self._ready()).count(generation)

    async def _ready(self) -> ChunkIndex:
        async with self._lock:
            backend = self._built()
            if self._vector_size is not None and not self._initialized:
                await backend.initialize(vector_size=self._vector_size)
                self._initialized = True
            return backend

    def _built(self) -> ChunkIndex:
        if self._backend is None:
            self._backend = self._factory()
        return self._backend
