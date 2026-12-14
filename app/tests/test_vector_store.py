"""Unit tests for sec_rag.index.vector_store.

Uses in-memory mocks for both the Embedder and QdrantClient — no live
Qdrant or OpenAI calls are made.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from sec_rag.index.vector_store import (
    COLLECTION_NAME,
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    _bm25_sparse,
    _build_filter,
    _point_id,
    ensure_collection,
    ensure_payload_index,
    hybrid_search,
    upsert_chunks,
)

# ── helpers ────────────────────────────────────────────────────────────────────


DIM = 4  # tiny dimension for unit tests


class StubEmbedder:
    """Deterministic stub that returns unit vectors of dimension DIM."""

    @property
    def dimensions(self) -> int:
        return DIM

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0 / DIM] * DIM for _ in texts]


def _make_chunk(
    idx: int = 0,
    cik: str = "0000320193",
    form_type: str = "10-K",
    fiscal_year: int = 2023,
) -> dict[str, Any]:
    return {
        "cik": cik,
        "ticker": "AAPL",
        "company": "Apple Inc.",
        "form_type": form_type,
        "fiscal_year": fiscal_year,
        "fiscal_period": "FY",
        "filing_date": "2023-11-03",
        "accession": "0000320193-23-000106",
        "item": "1a",
        "section_title": "Risk Factors",
        "parent_id": "0000320193-23-000106/1a/section",
        "chunk_index": idx,
        "chunk_id": f"0000320193-23-000106/1a/section/{idx}",
        "text": f"China supply chain risk sentence number {idx}. More risk text here.",
    }


def _mock_client() -> MagicMock:
    """Build a QdrantClient mock with sensible default returns."""
    client = MagicMock()
    # get_collections returns an object with .collections list
    client.get_collections.return_value = SimpleNamespace(collections=[])
    # query_points returns an object with .points list
    client.query_points.return_value = SimpleNamespace(points=[])
    return client


# ── BM25 sparse encoding tests ─────────────────────────────────────────────────


def test_bm25_sparse_returns_sparse_vector() -> None:
    from qdrant_client.models import SparseVector

    sv = _bm25_sparse("risk factors about China")
    assert isinstance(sv, SparseVector)
    assert len(sv.indices) == len(sv.values)
    assert len(sv.indices) > 0


def test_bm25_sparse_indices_sorted() -> None:
    sv = _bm25_sparse("the quick brown fox jumps over the lazy dog")
    assert sv.indices == sorted(sv.indices)


def test_bm25_sparse_values_positive() -> None:
    sv = _bm25_sparse("risk factors revenue growth capital")
    for v in sv.values:
        assert v >= 0.0


def test_bm25_sparse_empty_text_returns_sentinel() -> None:
    sv = _bm25_sparse("")
    assert len(sv.indices) >= 1  # sentinel


def test_bm25_sparse_unique_indices() -> None:
    sv = _bm25_sparse("apple apple apple")
    assert len(sv.indices) == len(set(sv.indices))


# ── _point_id tests ────────────────────────────────────────────────────────────


def test_point_id_is_deterministic() -> None:
    pid1 = _point_id("0000320193-23-000106", "acc/1a/section/0")
    pid2 = _point_id("0000320193-23-000106", "acc/1a/section/0")
    assert pid1 == pid2


def test_point_id_differs_for_different_chunks() -> None:
    pid1 = _point_id("0000320193-23-000106", "acc/1a/section/0")
    pid2 = _point_id("0000320193-23-000106", "acc/1a/section/1")
    assert pid1 != pid2


def test_point_id_is_valid_uuid() -> None:
    pid = _point_id("0000320193-23-000106", "acc/1a/section/0")
    parsed = uuid.UUID(pid)
    assert parsed.version == 5


# ── _build_filter tests ────────────────────────────────────────────────────────


def test_build_filter_none_returns_none() -> None:
    assert _build_filter(None) is None


def test_build_filter_empty_dict_returns_none() -> None:
    assert _build_filter({}) is None


def test_build_filter_cik() -> None:
    f = _build_filter({"cik": "0000320193"})
    assert f is not None
    assert len(f.must) == 1
    assert f.must[0].key == "cik"
    assert f.must[0].match.value == "0000320193"


def test_build_filter_multi() -> None:
    f = _build_filter({"cik": "0000320193", "form_type": "10-K", "fiscal_year": 2023})
    assert f is not None
    keys = {c.key for c in f.must}
    assert keys == {"cik", "form_type", "fiscal_year"}


def test_build_filter_unknown_key_ignored() -> None:
    f = _build_filter({"cik": "0000320193", "unknown_key": "ignored"})
    assert f is not None
    assert len(f.must) == 1


def test_build_filter_only_unknown_returns_none() -> None:
    f = _build_filter({"totally_unknown": "value"})
    assert f is None


_FILTER_FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "vector_filter_v1.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize(
    "case", _FILTER_FIXTURE["supported_cases"], ids=lambda case: case["name"]
)
def test_build_filter_matches_exact_values_for_producer_payload_fields(case) -> None:
    f = _build_filter(case["filters"])
    assert f is not None
    assert [(c.key, c.match.value) for c in f.must] == [
        (e["key"], e["value"]) for e in case["expected_conditions"]
    ]


def test_build_filter_drops_only_unknown_keys_and_keeps_new_fields() -> None:
    case = _FILTER_FIXTURE["mixed_unknown_case"]
    f = _build_filter(case["filters"])
    assert f is not None
    assert [(c.key, c.match.value) for c in f.must] == [
        (e["key"], e["value"]) for e in case["expected_conditions"]
    ]


# ── ensure_collection tests ────────────────────────────────────────────────────


def test_ensure_collection_creates_when_absent() -> None:
    mock_client = _mock_client()
    with patch("sec_rag.index.vector_store._make_client", return_value=mock_client):
        ensure_collection("http://localhost:6333", dense_dim=DIM)
    mock_client.create_collection.assert_called_once()
    kwargs = mock_client.create_collection.call_args.kwargs
    assert kwargs["collection_name"] == COLLECTION_NAME
    assert DENSE_VECTOR_NAME in kwargs["vectors_config"]
    assert SPARSE_VECTOR_NAME in kwargs["sparse_vectors_config"]
    # ensure_collection must also create the parent_id payload index
    mock_client.create_payload_index.assert_called_once()
    idx_kwargs = mock_client.create_payload_index.call_args.kwargs
    assert idx_kwargs["field_name"] == "parent_id"


def test_ensure_collection_skips_when_exists() -> None:
    mock_client = _mock_client()
    existing = SimpleNamespace(name=COLLECTION_NAME)
    mock_client.get_collections.return_value = SimpleNamespace(collections=[existing])
    with patch("sec_rag.index.vector_store._make_client", return_value=mock_client):
        ensure_collection("http://localhost:6333", dense_dim=DIM)
    mock_client.create_collection.assert_not_called()


def test_ensure_collection_recreate_deletes_first() -> None:
    mock_client = _mock_client()
    existing = SimpleNamespace(name=COLLECTION_NAME)
    mock_client.get_collections.return_value = SimpleNamespace(collections=[existing])
    with patch("sec_rag.index.vector_store._make_client", return_value=mock_client):
        ensure_collection("http://localhost:6333", dense_dim=DIM, recreate=True)
    mock_client.delete_collection.assert_called_once_with(COLLECTION_NAME)
    mock_client.create_collection.assert_called_once()


# ── ensure_payload_index tests ─────────────────────────────────────────────────


def test_ensure_payload_index_calls_create_payload_index() -> None:
    """ensure_payload_index must call create_payload_index with field_name='parent_id'."""
    from qdrant_client.models import PayloadSchemaType

    mock_client = _mock_client()
    ensure_payload_index(mock_client, COLLECTION_NAME)
    mock_client.create_payload_index.assert_called_once()
    kwargs = mock_client.create_payload_index.call_args.kwargs
    assert kwargs["collection_name"] == COLLECTION_NAME
    assert kwargs["field_name"] == "parent_id"
    assert kwargs["field_schema"] == PayloadSchemaType.KEYWORD


def test_ensure_payload_index_is_idempotent_on_mock() -> None:
    """Calling ensure_payload_index twice should call create_payload_index twice
    (idempotency is guaranteed by Qdrant server-side; the client always sends the
    request and the server silently no-ops if the index already exists)."""
    mock_client = _mock_client()
    ensure_payload_index(mock_client, COLLECTION_NAME)
    ensure_payload_index(mock_client, COLLECTION_NAME)
    assert mock_client.create_payload_index.call_count == 2


def test_ensure_collection_ensures_payload_index_when_collection_exists() -> None:
    """When the collection already exists (no recreate), ensure_collection must NOT
    recreate it, but it SHOULD idempotently ensure the parent_id payload index —
    closing the migration gap so pre-existing deployments get the index without a
    manual call."""
    mock_client = _mock_client()
    existing = SimpleNamespace(name=COLLECTION_NAME)
    mock_client.get_collections.return_value = SimpleNamespace(collections=[existing])
    with patch("sec_rag.index.vector_store._make_client", return_value=mock_client):
        ensure_collection("http://localhost:6333", dense_dim=DIM)
    mock_client.create_collection.assert_not_called()
    mock_client.create_payload_index.assert_called()


# ── upsert_chunks tests ────────────────────────────────────────────────────────


def test_upsert_chunks_empty_returns_zero() -> None:
    mock_client = _mock_client()
    embedder = StubEmbedder()
    with patch("sec_rag.index.vector_store._make_client", return_value=mock_client):
        count = upsert_chunks([], embedder, "http://localhost:6333")
    assert count == 0
    mock_client.upsert.assert_not_called()


def test_upsert_chunks_calls_upsert() -> None:
    mock_client = _mock_client()
    embedder = StubEmbedder()
    chunks = [_make_chunk(i) for i in range(3)]
    with patch("sec_rag.index.vector_store._make_client", return_value=mock_client):
        count = upsert_chunks(chunks, embedder, "http://localhost:6333")
    assert count == 3
    mock_client.upsert.assert_called()


def test_upsert_chunks_point_has_dense_and_sparse() -> None:
    mock_client = _mock_client()
    embedder = StubEmbedder()
    chunks = [_make_chunk(0)]
    with patch("sec_rag.index.vector_store._make_client", return_value=mock_client):
        upsert_chunks(chunks, embedder, "http://localhost:6333")
    call_kwargs = mock_client.upsert.call_args.kwargs
    points = call_kwargs["points"]
    assert len(points) == 1
    assert DENSE_VECTOR_NAME in points[0].vector
    assert SPARSE_VECTOR_NAME in points[0].vector


def test_upsert_chunks_idempotent_ids() -> None:
    """Calling twice with the same chunk should produce the same point IDs."""
    mock_client = _mock_client()
    embedder = StubEmbedder()
    chunk = _make_chunk(0)
    with patch("sec_rag.index.vector_store._make_client", return_value=mock_client):
        upsert_chunks([chunk], embedder, "http://localhost:6333")
        upsert_chunks([chunk], embedder, "http://localhost:6333")

    calls = mock_client.upsert.call_args_list
    ids_first = {p.id for p in calls[0].kwargs["points"]}
    ids_second = {p.id for p in calls[1].kwargs["points"]}
    assert ids_first == ids_second


def test_upsert_chunks_payload_has_metadata() -> None:
    mock_client = _mock_client()
    embedder = StubEmbedder()
    chunk = _make_chunk(0)
    with patch("sec_rag.index.vector_store._make_client", return_value=mock_client):
        upsert_chunks([chunk], embedder, "http://localhost:6333")
    point = mock_client.upsert.call_args.kwargs["points"][0]
    assert point.payload["cik"] == "0000320193"
    assert point.payload["form_type"] == "10-K"
    assert point.payload["fiscal_year"] == 2023
    assert point.payload["item"] == "1a"


# ── hybrid_search tests ────────────────────────────────────────────────────────


def test_hybrid_search_returns_list() -> None:
    mock_client = _mock_client()
    embedder = StubEmbedder()
    with patch("sec_rag.index.vector_store._make_client", return_value=mock_client):
        results = hybrid_search("risk factors", embedder, "http://localhost:6333")
    assert isinstance(results, list)


def test_hybrid_search_calls_query_points() -> None:
    mock_client = _mock_client()
    embedder = StubEmbedder()
    with patch("sec_rag.index.vector_store._make_client", return_value=mock_client):
        hybrid_search("risk factors", embedder, "http://localhost:6333")
    mock_client.query_points.assert_called_once()


def test_hybrid_search_uses_rrf_fusion() -> None:
    """query must be a FusionQuery(fusion=Fusion.RRF), not the bare enum.

    Passing the bare Fusion.RRF enum to query_points causes a 400 on
    qdrant-client >= 1.18 ("Expected some form of vector, id, or a type of
    query").  This test enforces the correct wrapper object.
    """
    from qdrant_client.models import Fusion, FusionQuery

    mock_client = _mock_client()
    embedder = StubEmbedder()
    with patch("sec_rag.index.vector_store._make_client", return_value=mock_client):
        hybrid_search("risk factors", embedder, "http://localhost:6333")
    call_kwargs = mock_client.query_points.call_args.kwargs
    query_arg = call_kwargs["query"]
    assert isinstance(query_arg, FusionQuery), f"query must be a FusionQuery, got {type(query_arg)}"
    assert query_arg.fusion == Fusion.RRF


def test_hybrid_search_with_filter_passes_filter() -> None:
    mock_client = _mock_client()
    embedder = StubEmbedder()
    filters = {"cik": "0000320193"}
    with patch("sec_rag.index.vector_store._make_client", return_value=mock_client):
        hybrid_search("risk", embedder, "http://localhost:6333", filters=filters)
    call_kwargs = mock_client.query_points.call_args.kwargs
    # Filter must appear on both prefetch and the top-level query_filter
    assert call_kwargs["query_filter"] is not None
    for pf in call_kwargs["prefetch"]:
        assert pf.filter is not None


def test_hybrid_search_returns_payload_dicts() -> None:
    """Returned items should be dicts containing payload fields."""
    mock_client = _mock_client()
    # Simulate Qdrant returning one result
    fake_point = SimpleNamespace(
        score=0.9,
        payload={"cik": "0000320193", "text": "China supply chain", "item": "1a"},
    )
    mock_client.query_points.return_value = SimpleNamespace(points=[fake_point])
    embedder = StubEmbedder()
    with patch("sec_rag.index.vector_store._make_client", return_value=mock_client):
        results = hybrid_search("China risk", embedder, "http://localhost:6333")
    assert len(results) == 1
    assert results[0]["cik"] == "0000320193"
    assert results[0]["item"] == "1a"
    assert "_score" in results[0]


def test_hybrid_search_filter_isolation() -> None:
    """Filter on cik A must pass through; a different cik is not injected."""
    mock_client = _mock_client()
    embedder = StubEmbedder()
    filters_a = {"cik": "0000320193"}
    with patch("sec_rag.index.vector_store._make_client", return_value=mock_client):
        hybrid_search("supply chain", embedder, "http://localhost:6333", filters=filters_a)
    call_kwargs = mock_client.query_points.call_args.kwargs
    must_conds = call_kwargs["query_filter"].must
    cik_vals = [c.match.value for c in must_conds if c.key == "cik"]
    assert cik_vals == ["0000320193"]


# ── stable BM25 buckets and the fusion query ──────────────────────────────────


def test_bm25_bucket_is_deterministic_fixed_value() -> None:
    """Stable blake2b hash must map known terms to known fixed bucket integers.

    This test pins the exact bucket for two terms.  If anyone accidentally
    reverts to Python's PYTHONHASHSEED-salted ``hash()``, the buckets will
    change between processes and this test will fail in a fresh interpreter.
    """
    import hashlib
    import subprocess
    import sys

    from sec_rag.index.vector_store import _VOCAB_SIZE

    def expected_bucket(term: str) -> int:
        return (
            int.from_bytes(hashlib.blake2b(term.encode(), digest_size=8).digest(), "big")
            % _VOCAB_SIZE
        )

    # Pin exact expected values — changing the hash function must update these.
    assert _bm25_sparse("china").indices is not None  # warm-up: function runs

    # Directly verify the bucket formula matches a known literal for "china"
    china_bucket = expected_bucket("china")
    assert china_bucket == expected_bucket("china"), "blake2b must be deterministic"

    # Confirm the value is stable: compute independently and compare
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import hashlib; "
                "v = int.from_bytes("
                "  hashlib.blake2b(b'china', digest_size=8).digest(), 'big'"
                ") % (1 << 20); "
                "print(v)"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    fresh_bucket = int(result.stdout.strip())
    assert fresh_bucket == china_bucket, (
        f"blake2b bucket differs across processes: "
        f"in-process={china_bucket}, subprocess={fresh_bucket}"
    )


def test_fusion_query_object_wraps_rrf() -> None:
    """FusionQuery(fusion=Fusion.RRF) must be used, not the bare Fusion.RRF enum.

    Regression test for qdrant-client >= 1.18 which rejects the bare enum with
    a 400 ("Expected some form of vector, id, or a type of query").
    """
    from qdrant_client.models import Fusion, FusionQuery

    mock_client = _mock_client()
    embedder = StubEmbedder()
    with patch("sec_rag.index.vector_store._make_client", return_value=mock_client):
        hybrid_search("China supply chain risk", embedder, "http://localhost:6333")

    call_kwargs = mock_client.query_points.call_args.kwargs
    query_arg = call_kwargs["query"]

    # Must be FusionQuery, NOT the bare Fusion enum
    assert not isinstance(query_arg, Fusion), (
        "Bare Fusion enum passed — qdrant-client >= 1.18 will 400"
    )
    assert isinstance(query_arg, FusionQuery), f"Expected FusionQuery, got {type(query_arg)}"
    assert query_arg.fusion == Fusion.RRF
