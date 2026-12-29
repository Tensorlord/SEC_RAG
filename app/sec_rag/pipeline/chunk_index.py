"""Backend-neutral vector index port and its deterministic in-memory adapter."""

from __future__ import annotations

import math
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

_POINT_NAMESPACE = uuid.UUID("1d36d85f-617c-4efa-9f83-4bde0ed47bb8")
# The one collection of primary-filing chunks; the Qdrant URL (per environment) comes from Settings.
CHUNK_COLLECTION_NAME = "sec_primary_chunks_v1"


class IndexVerificationFailed(RuntimeError):
    """A written generation does not hold the chunks that were written to it."""


@dataclass(frozen=True)
class ChunkRecord:
    """A chunk and its dense vector, ready to be written to one generation."""

    generation: str
    accession: str
    start: int
    end: int
    label: str
    text: str
    vector: tuple[float, ...]
    cik: str
    form: str
    year: int


@dataclass(frozen=True)
class ChunkFilters:
    """Optional exact-match filters supported by semantic search."""

    accessions: tuple[str, ...] = ()
    cik: str | None = None
    form: str | None = None
    year: int | None = None
    generation: str | None = None
    generations: tuple[str, ...] = ()


@dataclass(frozen=True)
class SearchResult:
    chunk: ChunkRecord
    score: float


def stable_point_id(chunk: ChunkRecord) -> str:
    """Return a deterministic ID, isolated by generation for safe rebuilds."""
    key = f"{chunk.generation}\0{chunk.accession}\0{chunk.start}\0{chunk.end}"
    return str(uuid.uuid5(_POINT_NAMESPACE, key))


class ChunkIndex(Protocol):
    """Storage operations required by indexing and retrieval; no vendor concepts."""

    async def initialize(self, *, vector_size: int) -> None: ...

    async def write(self, chunks: Sequence[ChunkRecord]) -> None: ...

    async def verify(self, generation: str, *, expected_count: int) -> bool: ...

    async def holds(self, generation: str, *, expected_count: int) -> bool:
        """Like ``verify``, for a generation published earlier that the store may have lost.

        A store that has lost its collection answers False, and the question never creates it.
        """
        ...

    async def search(
        self,
        vector: Sequence[float],
        *,
        filters: ChunkFilters,
        limit: int,
        lexical_query: str | None = None,
    ) -> list[SearchResult]: ...

    async def delete_generation(self, generation: str) -> None: ...

    async def count(self, generation: str | None = None) -> int: ...


class InMemoryChunkIndex:
    """Small contract adapter using cosine similarity and deterministic IDs."""

    def __init__(self) -> None:
        self._vector_size: int | None = None
        self._chunks: dict[str, ChunkRecord] = {}

    async def initialize(self, *, vector_size: int) -> None:
        if type(vector_size) is not int or vector_size < 1:
            raise ValueError("vector_size must be a positive integer")
        if self._vector_size is not None and self._vector_size != vector_size:
            raise ValueError("index is already initialized with a different vector size")
        self._vector_size = vector_size

    async def write(self, chunks: Sequence[ChunkRecord]) -> None:
        self._require_initialized()
        prepared = [(stable_point_id(chunk), chunk) for chunk in chunks]
        for _, chunk in prepared:
            self._validate_chunk(chunk)
        for point_id, chunk in prepared:
            self._chunks[point_id] = chunk

    async def verify(self, generation: str, *, expected_count: int) -> bool:
        if not generation or type(expected_count) is not int or expected_count < 0:
            raise ValueError("generation and a non-negative expected_count are required")
        return await self.count(generation) == expected_count

    async def holds(self, generation: str, *, expected_count: int) -> bool:
        return await self.verify(generation, expected_count=expected_count)

    async def search(
        self,
        vector: Sequence[float],
        *,
        filters: ChunkFilters,
        limit: int,
        lexical_query: str | None = None,
    ) -> list[SearchResult]:
        self._require_initialized()
        query = self._validated_vector(vector)
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        if not isinstance(filters, ChunkFilters):
            raise TypeError("filters must be ChunkFilters")
        if lexical_query is not None and not isinstance(lexical_query, str):
            raise TypeError("lexical_query must be a string or None")

        results = [
            SearchResult(chunk, self._cosine(query, chunk.vector))
            for chunk in self._chunks.values()
            if self._matches(chunk, filters)
        ]
        results.sort(key=lambda result: (-result.score, stable_point_id(result.chunk)))
        return results[:limit]

    async def delete_generation(self, generation: str) -> None:
        if not generation:
            raise ValueError("generation must not be empty")
        self._chunks = {
            point_id: chunk
            for point_id, chunk in self._chunks.items()
            if chunk.generation != generation
        }

    async def count(self, generation: str | None = None) -> int:
        if generation is None:
            return len(self._chunks)
        return sum(chunk.generation == generation for chunk in self._chunks.values())

    def _validate_chunk(self, chunk: ChunkRecord) -> None:
        if not isinstance(chunk, ChunkRecord):
            raise TypeError("chunks must contain ChunkRecord values")
        if (
            not chunk.generation
            or not chunk.accession
            or not chunk.cik
            or not chunk.form
            or not chunk.label
            or type(chunk.year) is not int
            or type(chunk.start) is not int
            or type(chunk.end) is not int
            or chunk.start < 0
            or chunk.end <= chunk.start
            or not chunk.text
            or len(chunk.text) != chunk.end - chunk.start
        ):
            raise ValueError("chunk identifiers, metadata, text, and span must be valid")
        self._validated_vector(chunk.vector)

    def _validated_vector(self, vector: Sequence[float]) -> tuple[float, ...]:
        if len(vector) != self._vector_size:
            raise ValueError(f"vectors must have {self._vector_size} dimensions")
        values = tuple(float(value) for value in vector)
        if any(not math.isfinite(value) for value in values):
            raise ValueError("vector values must be finite")
        if not any(value != 0 for value in values):
            raise ValueError("vectors must have non-zero magnitude")
        return values

    def _require_initialized(self) -> None:
        if self._vector_size is None:
            raise RuntimeError("initialize the index before use")

    @staticmethod
    def _matches(chunk: ChunkRecord, filters: ChunkFilters) -> bool:
        return (
            (not filters.accessions or chunk.accession in filters.accessions)
            and (filters.cik is None or chunk.cik == filters.cik)
            and (filters.form is None or chunk.form == filters.form)
            and (filters.year is None or chunk.year == filters.year)
            and (filters.generation is None or chunk.generation == filters.generation)
            and (not filters.generations or chunk.generation in filters.generations)
        )

    @staticmethod
    def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
        dot = sum(a * b for a, b in zip(left, right, strict=True))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        return dot / (left_norm * right_norm)
