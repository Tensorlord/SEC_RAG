"""Qdrant-backed ChunkIndex with dense and IDF-weighted lexical retrieval."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from sec_rag.pipeline.chunk_index import (
    ChunkFilters,
    ChunkRecord,
    SearchResult,
    stable_point_id,
)

_DENSE = "dense"
_LEXICAL = "lexical"
_TOKEN_PATTERN = re.compile(r"[\w]+", re.UNICODE)
_HNSW_M = 16
_HNSW_EF_CONSTRUCT = 128
_QUANTIZATION_OVERSAMPLING = 2.0
_LEXICAL_OVERSAMPLING = 2
# One point serialises to about 25 KB (1536 floats, sparse vector, text) and Qdrant
# rejects request bodies above 32 MiB, so a whole filing cannot go in one upsert.
_WRITE_BATCH_POINTS = 256


class QdrantChunkIndex:
    """Store chunks in Qdrant; collection name identifies one index version."""

    def __init__(self, url: str, collection_name: str) -> None:
        if not url or not collection_name:
            raise ValueError("url and collection_name are required")
        self._client = AsyncQdrantClient(url=url, timeout=60)
        self._collection_name = collection_name
        self._vector_size: int | None = None

    async def close(self) -> None:
        await self._client.close()

    async def initialize(self, *, vector_size: int) -> None:
        if type(vector_size) is not int or vector_size < 1:
            raise ValueError("vector_size must be a positive integer")
        if self._vector_size is not None and self._vector_size != vector_size:
            raise ValueError("index is already initialized with a different vector size")
        if not await self._client.collection_exists(self._collection_name):
            await self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config={
                    _DENSE: models.VectorParams(
                        size=vector_size,
                        distance=models.Distance.COSINE,
                        on_disk=True,
                        hnsw_config=models.HnswConfigDiff(m=_HNSW_M, ef_construct=_HNSW_EF_CONSTRUCT),
                        quantization_config=models.ScalarQuantization(
                            scalar=models.ScalarQuantizationConfig(
                                type=models.ScalarType.INT8, always_ram=True
                            )
                        ),
                    )
                },
                sparse_vectors_config={
                    _LEXICAL: models.SparseVectorParams(
                        index=models.SparseIndexParams(on_disk=True),
                        modifier=models.Modifier.IDF,
                    )
                },
            )
        await self._ensure_payload_indexes()
        self._vector_size = vector_size

    async def write(self, chunks: Sequence[ChunkRecord]) -> None:
        self._require_initialized()
        for chunk in chunks:
            self._validate_chunk(chunk)
        expected: dict[str, set[str]] = {}
        for chunk in chunks:
            expected.setdefault(chunk.generation, set()).add(stable_point_id(chunk))
        for offset in range(0, len(chunks), _WRITE_BATCH_POINTS):
            batch = [self._point(chunk) for chunk in chunks[offset : offset + _WRITE_BATCH_POINTS]]
            await self._client.upsert(
                collection_name=self._collection_name, points=batch, wait=True
            )
        for generation, point_ids in expected.items():
            stored = await self.count(generation)
            if stored < len(point_ids):
                raise RuntimeError(
                    f"generation {generation} holds {stored} points after writing {len(point_ids)}"
                )

    @staticmethod
    def _point(chunk: ChunkRecord) -> models.PointStruct:
        vectors: dict[str, Any] = {_DENSE: list(chunk.vector)}
        sparse = _sparse_vector(chunk.text)
        if sparse is not None:
            vectors[_LEXICAL] = sparse
        return models.PointStruct(
            id=stable_point_id(chunk),
            vector=vectors,
            payload={
                "generation": chunk.generation,
                "accession": chunk.accession,
                "start": chunk.start,
                "end": chunk.end,
                "label": chunk.label,
                "text": chunk.text,
                "cik": chunk.cik,
                "form": chunk.form,
                "year": chunk.year,
            },
        )

    async def verify(self, generation: str, *, expected_count: int) -> bool:
        if not generation or type(expected_count) is not int or expected_count < 0:
            raise ValueError("generation and a non-negative expected_count are required")
        return await self.count(generation) == expected_count

    async def holds(self, generation: str, *, expected_count: int) -> bool:
        try:
            return await self.verify(generation, expected_count=expected_count)
        except UnexpectedResponse as error:
            if not await self._is_missing_collection(error):
                raise
            return False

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

        query_filter = self._filter(filters)
        quantization = models.SearchParams(
            quantization=models.QuantizationSearchParams(
                rescore=True, oversampling=_QUANTIZATION_OVERSAMPLING
            )
        )
        sparse_query = _sparse_vector(lexical_query) if lexical_query else None
        try:
            if sparse_query is None:
                response = await self._client.query_points(
                    collection_name=self._collection_name,
                    query=list(query),
                    using=_DENSE,
                    query_filter=query_filter,
                    search_params=quantization,
                    limit=limit,
                    with_payload=True,
                    with_vectors=[_DENSE],
                )
            else:
                response = await self._client.query_points(
                    collection_name=self._collection_name,
                    prefetch=[
                        models.Prefetch(
                            query=list(query),
                            using=_DENSE,
                            filter=query_filter,
                            params=quantization,
                            limit=limit * _LEXICAL_OVERSAMPLING,
                        ),
                        models.Prefetch(
                            query=sparse_query,
                            using=_LEXICAL,
                            filter=query_filter,
                            limit=limit * _LEXICAL_OVERSAMPLING,
                        ),
                    ],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=limit,
                    with_payload=True,
                    with_vectors=[_DENSE],
                )
        except UnexpectedResponse as error:
            # A store that lost its data has no passages, like one without the generation.
            if not await self._is_missing_collection(error):
                raise
            return []
        return [
            SearchResult(
                chunk=self._chunk_from_payload(point.payload, point.vector),
                score=float(point.score),
            )
            for point in response.points
        ]

    async def delete_generation(self, generation: str) -> None:
        if not generation:
            raise ValueError("generation must not be empty")
        await self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="generation", match=models.MatchValue(value=generation))]
                )
            ),
            wait=True,
        )

    async def count(self, generation: str | None = None) -> int:
        count_filter = None
        if generation is not None:
            count_filter = models.Filter(
                must=[models.FieldCondition(key="generation", match=models.MatchValue(value=generation))]
            )
        result = await self._client.count(
            collection_name=self._collection_name, count_filter=count_filter, exact=True
        )
        return result.count

    async def _is_missing_collection(self, error: UnexpectedResponse) -> bool:
        """Whether a request failed because the collection does not exist (and no other 404)."""
        return (error.status_code == 404
                and not await self._client.collection_exists(self._collection_name))

    async def _ensure_payload_indexes(self) -> None:
        collection = await self._client.get_collection(self._collection_name)
        indexed = collection.payload_schema or {}
        for field, schema in (
            ("cik", models.PayloadSchemaType.KEYWORD),
            ("form", models.PayloadSchemaType.KEYWORD),
            ("year", models.PayloadSchemaType.INTEGER),
            ("accession", models.PayloadSchemaType.KEYWORD),
            ("generation", models.PayloadSchemaType.KEYWORD),
        ):
            if field not in indexed:
                await self._client.create_payload_index(
                    collection_name=self._collection_name,
                    field_name=field,
                    field_schema=schema,
                )

    @staticmethod
    def _filter(filters: ChunkFilters) -> models.Filter | None:
        must: list[models.Condition] = []
        if filters.accessions:
            must.append(
                models.FieldCondition(key="accession", match=models.MatchAny(any=list(filters.accessions)))
            )
        if filters.generations:
            must.append(
                models.FieldCondition(
                    key="generation", match=models.MatchAny(any=list(filters.generations))
                )
            )
        for field in ("cik", "form", "year", "generation"):
            value = getattr(filters, field)
            if value is not None:
                must.append(models.FieldCondition(key=field, match=models.MatchValue(value=value)))
        return models.Filter(must=must) if must else None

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
        if any(not math.isfinite(value) for value in values) or not any(values):
            raise ValueError("vector values must be finite and have non-zero magnitude")
        return values

    def _chunk_from_payload(self, payload: dict[str, Any] | None, vectors: Any) -> ChunkRecord:
        if payload is None or not isinstance(vectors, dict) or _DENSE not in vectors:
            raise ValueError("Qdrant returned a point without its chunk payload")
        return ChunkRecord(
            generation=payload["generation"],
            accession=payload["accession"],
            start=payload["start"],
            end=payload["end"],
            label=payload["label"],
            text=payload["text"],
            vector=tuple(vectors[_DENSE]),
            cik=payload["cik"],
            form=payload["form"],
            year=payload["year"],
        )

    def _require_initialized(self) -> None:
        if self._vector_size is None:
            raise RuntimeError("initialize the index before use")


def _sparse_vector(text: str) -> models.SparseVector | None:
    tokens = _TOKEN_PATTERN.findall(text.casefold())
    if not tokens:
        return None
    frequencies: Counter[int] = Counter()
    for token, count in Counter(tokens).items():
        frequencies[_term_index(token)] += count
    ordered = sorted(frequencies.items())
    return models.SparseVector(
        indices=[index for index, _ in ordered],
        values=[float(count) for _, count in ordered],
    )


def _term_index(token: str) -> int:
    return int.from_bytes(hashlib.blake2s(token.encode("utf-8"), digest_size=4).digest(), "little")
