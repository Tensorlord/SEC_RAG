"""Qdrant vector store with dense + sparse (BM25-style) vectors.

Provides:

* :func:`ensure_collection` — idempotently create the Qdrant collection with
  named dense and sparse vector configs.
* :func:`upsert_chunks` — embed + BM25-encode chunks and upsert to Qdrant;
  keyed by ``(accession, chunk_id)`` (deterministic UUID5).
* :func:`hybrid_search` — fuse dense ANN and sparse BM25 results via RRF,
  apply optional exact-match metadata pre-filters (``cik``, ``form_type``,
  ``fiscal_year``, ``accession``, ``item``, ``section_id``), and return top-k
  payload dicts.

BM25-style sparse encoding
---------------------------
``fastembed`` is not a dependency.  A lightweight TF-IDF / BM25 approximation is
implemented directly:

1. Tokenise each text into lower-cased alpha tokens.
2. Apply BM25 term-frequency saturation (k1=1.5, b=0.75).
3. Emit a :class:`~qdrant_client.models.SparseVector` whose ``indices`` are
   stable ``blake2b(term) % VOCAB_SIZE`` integers (process-independent) and
   ``values`` are BM25 TF scores.  (IDF is query-time approximation; full
   corpus IDF is out of scope.)

Dimension note: Qdrant sparse vectors do not require a fixed vocabulary size —
the ``indices`` may be any non-negative integers.  We cap at 2^20 to keep
the collision probability low.

Usage::

    from sec_rag.index.vector_store import ensure_collection, upsert_chunks, hybrid_search
    from sec_rag.index.embedder import OpenAIEmbedder
    from sec_rag.config import get_settings

    cfg = get_settings()
    embedder = OpenAIEmbedder(cfg)
    ensure_collection(cfg.QDRANT_URL, embedder.dimensions)
    upsert_chunks(chunks, embedder, cfg.QDRANT_URL)
    results = hybrid_search("risk factors about China", embedder, cfg.QDRANT_URL,
                            filters={"cik": "0000320193"}, top_k=5)
"""

from __future__ import annotations

import hashlib
import logging
import re
import uuid
from collections import Counter
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    Prefetch,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from sec_rag.index.embedder import Embedder

logger = logging.getLogger(__name__)

# ── constants ──────────────────────────────────────────────────────────────────

COLLECTION_NAME = "sec_chunks"
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"

# BM25 hyper-parameters
_BM25_K1 = 1.5
_BM25_B = 0.75
# Average document length estimate (in tokens) used when b > 0
_AVG_DOC_LEN = 400

# Vocabulary hash space (avoids needing an external vocabulary file)
_VOCAB_SIZE = 1 << 20  # 2^20 = ~1M buckets

# Upsert batch size
_UPSERT_BATCH = 64


# ── BM25 sparse encoding ───────────────────────────────────────────────────────


def _tokenise(text: str) -> list[str]:
    """Lower-case alpha token splitter."""
    return re.findall(r"[a-z]+", text.lower())


def _bm25_sparse(text: str) -> SparseVector:
    """Compute a BM25-style TF sparse vector for *text*.

    Returns a :class:`~qdrant_client.models.SparseVector` where each unique
    term maps to a bucket ``blake2b(term) % VOCAB_SIZE`` (stable across
    processes) and the value is the
    BM25 TF component::

        tf_bm25(t, d) = tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))

    IDF is elided (we'd need corpus statistics); applying RRF fusion at query
    time compensates for the missing global weighting.

    Args:
        text: Plain text to encode.

    Returns:
        SparseVector with sorted indices.
    """
    tokens = _tokenise(text)
    if not tokens:
        # Return a trivial vector with a single sentinel to avoid empty-vector
        # rejection by Qdrant (which requires at least one element).
        return SparseVector(indices=[0], values=[0.0])

    doc_len = len(tokens)
    tf = Counter(tokens)

    indices: list[int] = []
    values: list[float] = []
    seen_buckets: set[int] = set()

    for term, freq in tf.items():
        bucket = (
            int.from_bytes(hashlib.blake2b(term.encode(), digest_size=8).digest(), "big")
            % _VOCAB_SIZE
        )
        if bucket in seen_buckets:
            # Collision: skip (rare enough at 1M buckets)
            continue
        seen_buckets.add(bucket)

        # BM25 TF saturation
        tf_bm25 = (freq * (_BM25_K1 + 1)) / (
            freq + _BM25_K1 * (1 - _BM25_B + _BM25_B * doc_len / _AVG_DOC_LEN)
        )
        indices.append(bucket)
        values.append(tf_bm25)

    # Qdrant requires indices to be sorted
    paired = sorted(zip(indices, values, strict=True), key=lambda x: x[0])
    indices, values = zip(*paired, strict=True) if paired else ([], [])

    return SparseVector(indices=list(indices), values=list(values))


# ── deterministic point ID ─────────────────────────────────────────────────────

_NS = uuid.UUID("b35e9a7c-9f4d-4e3b-a8f1-2c5d6e7f8a9b")


def _point_id(accession: str, chunk_id: str) -> str:
    """Stable UUID5 keyed by (accession, chunk_id)."""
    return str(uuid.uuid5(_NS, f"{accession}|{chunk_id}"))


# ── collection management ──────────────────────────────────────────────────────


def _make_client(qdrant_url: str) -> QdrantClient:
    """Build a Qdrant client from a URL string."""
    # Parse host/port from http(s)://host:port pattern
    match = re.match(r"https?://([^:/]+)(?::(\d+))?", qdrant_url)
    if match:
        host = match.group(1)
        port = int(match.group(2)) if match.group(2) else 6333
        return QdrantClient(host=host, port=port)
    return QdrantClient(url=qdrant_url)


def ensure_payload_index(
    client: QdrantClient,
    collection_name: str = COLLECTION_NAME,
) -> None:
    """Idempotently create a keyword payload index on ``parent_id``.

    Without this index every ``MatchAny`` scroll in
    :func:`~sec_rag.retrieve.parent._gather_from_qdrant` performs a
    full-collection scan, which becomes the dominant latency source on
    collections with more than a few hundred points and causes the
    ``expand_to_parents`` call to time out in production.

    A keyword index lets Qdrant resolve ``MatchAny`` in O(k) (one hash-lookup
    per requested value) rather than O(N) (full scan), dropping the scroll
    from ~60 ms to ~1 ms for a 1300-point collection.

    This function is idempotent: Qdrant silently ignores ``create_payload_index``
    when an index of the same type already exists for the field.

    Args:
        client: An already-connected :class:`~qdrant_client.QdrantClient`.
        collection_name: Target collection (default: ``COLLECTION_NAME``).
    """
    client.create_payload_index(
        collection_name=collection_name,
        field_name="parent_id",
        field_schema=PayloadSchemaType.KEYWORD,
    )
    logger.info("Payload index on 'parent_id' ensured for collection %s.", collection_name)


def ensure_collection(
    qdrant_url: str,
    dense_dim: int,
    *,
    collection_name: str = COLLECTION_NAME,
    recreate: bool = False,
) -> None:
    """Idempotently create the Qdrant collection.

    Creates a collection with:
    - A named dense vector (cosine distance, *dense_dim* dimensions).
    - A named sparse vector (inner-product, on-disk index).

    Args:
        qdrant_url: Qdrant REST endpoint.
        dense_dim: Output dimension of the dense embedder.
        collection_name: Target collection name.
        recreate: If ``True``, delete and recreate the collection.

    Returns:
        ``None``; raises on Qdrant errors.
    """
    client = _make_client(qdrant_url)

    existing = {c.name for c in client.get_collections().collections}

    if collection_name in existing:
        if recreate:
            logger.warning("recreate=True: deleting collection %s", collection_name)
            client.delete_collection(collection_name)
        else:
            logger.info("Collection %s already exists; skipping creation.", collection_name)
            # Ensure the parent_id payload index exists even on pre-existing
            # collections (idempotent) — closes the migration gap so older
            # deployments get the index without a manual call.
            ensure_payload_index(client, collection_name)
            return

    logger.info("Creating Qdrant collection %s (dense_dim=%d)", collection_name, dense_dim)
    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            DENSE_VECTOR_NAME: VectorParams(
                size=dense_dim,
                distance=Distance.COSINE,
            ),
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: SparseVectorParams(
                index=SparseIndexParams(on_disk=False),
            ),
        },
    )
    logger.info("Collection %s created.", collection_name)
    ensure_payload_index(client, collection_name)


# ── upsert ─────────────────────────────────────────────────────────────────────


def upsert_chunks(
    chunks: list[dict[str, Any]],
    embedder: Embedder,
    qdrant_url: str,
    *,
    collection_name: str = COLLECTION_NAME,
) -> int:
    """Embed *chunks* and upsert them to Qdrant.

    Each chunk must be a dict with at minimum the fields emitted by
    :meth:`~sec_rag.parse.chunk.Chunk.to_dict` (``accession``, ``chunk_id``,
    ``text``, and the metadata fields).

    The operation is idempotent: calling with the same chunks twice
    overwrites previous points (same UUID5 key).

    Args:
        chunks: List of chunk dicts (see :class:`~sec_rag.parse.chunk.Chunk`).
        embedder: Any object satisfying the :class:`~sec_rag.index.embedder.Embedder`
            protocol.
        qdrant_url: Qdrant REST endpoint.
        collection_name: Target collection name.

    Returns:
        Total number of points upserted.
    """
    if not chunks:
        return 0

    client = _make_client(qdrant_url)
    texts = [c["text"] for c in chunks]
    dense_vectors = embedder.embed_texts(texts)

    total = 0
    for i in range(0, len(chunks), _UPSERT_BATCH):
        batch_chunks = chunks[i : i + _UPSERT_BATCH]
        batch_dense = dense_vectors[i : i + _UPSERT_BATCH]

        points: list[PointStruct] = []
        for chunk, dvec in zip(batch_chunks, batch_dense, strict=True):
            point_id = _point_id(chunk["accession"], chunk["chunk_id"])
            sparse_vec = _bm25_sparse(chunk["text"])

            # Payload = all chunk metadata including the text body (needed for retrieval)
            payload: dict[str, Any] = {k: v for k, v in chunk.items()}

            points.append(
                PointStruct(
                    id=point_id,
                    vector={
                        DENSE_VECTOR_NAME: dvec,
                        SPARSE_VECTOR_NAME: sparse_vec,
                    },
                    payload=payload,
                )
            )

        client.upsert(collection_name=collection_name, points=points)
        total += len(points)
        logger.debug("Upserted %d points (batch %d)", len(points), i // _UPSERT_BATCH)

    logger.info("Upserted %d chunks to Qdrant collection %s", total, collection_name)
    return total


# ── filter builder ─────────────────────────────────────────────────────────────


def _build_filter(filters: dict[str, Any] | None) -> Filter | None:
    """Convert a simple key→value dict to a Qdrant :class:`Filter`.

    Supported keys (exact ``MatchValue``): ``cik``, ``form_type``,
    ``fiscal_year``, ``accession``, ``item`` and ``section_id``. Unknown keys
    are silently ignored for compatibility with existing callers; bounded
    local-pilot profiles validate their filter keys before calling this.
    Filter fields carry no Qdrant payload index in the bulk-runner collection
    (only ``parent_id`` is indexed by :func:`ensure_payload_index`); filtering
    is still exact, an index would only change latency at larger scale.

    Args:
        filters: Optional metadata filter dict, e.g.
            ``{"cik": "0000320193", "form_type": "10-K"}``.

    Returns:
        A Qdrant :class:`~qdrant_client.models.Filter` or ``None``.
    """
    if not filters:
        return None

    conditions: list[FieldCondition] = []
    _SUPPORTED = {"cik", "form_type", "fiscal_year", "accession", "item", "section_id"}
    for key, value in filters.items():
        if key not in _SUPPORTED:
            logger.debug("Ignoring unknown filter key: %s", key)
            continue
        conditions.append(FieldCondition(key=key, match=MatchValue(value=value)))

    if not conditions:
        return None

    return Filter(must=conditions)


# ── hybrid search ──────────────────────────────────────────────────────────────


def hybrid_search(
    query: str,
    embedder: Embedder,
    qdrant_url: str,
    *,
    filters: dict[str, Any] | None = None,
    top_k: int = 10,
    collection_name: str = COLLECTION_NAME,
    client: QdrantClient | None = None,
) -> list[dict[str, Any]]:
    """Hybrid dense + sparse search with optional metadata pre-filtering.

    Runs two prefetch queries (dense ANN + sparse BM25) and fuses their
    results with Reciprocal Rank Fusion (RRF), applying the metadata filter
    to both legs so all candidates and the final result set are always
    pre-filtered.

    Args:
        query: Natural-language query string.
        embedder: Any :class:`~sec_rag.index.embedder.Embedder` instance.
        qdrant_url: Qdrant REST endpoint.
        filters: Optional exact-match payload filter dict. Supported keys:
            ``cik``, ``form_type``, ``fiscal_year``, ``accession``, ``item``
            and ``section_id``; unsupported keys are ignored (see
            :func:`_build_filter`). The same filter is applied to both
            prefetch legs and to the final fusion query.
        top_k: Number of results to return.
        collection_name: Target collection name.

    Returns:
        List of payload dicts (most-relevant first), each containing the full
        chunk metadata and text.  Length <= *top_k*.
    """
    client = client if client is not None else _make_client(qdrant_url)
    qdrant_filter = _build_filter(filters)

    # Dense query vector
    # Local encoders have different document and query instructions.  Keep
    # embed_texts-only legacy providers working while honoring explicit roles.
    encode_query = getattr(embedder, "embed_query", None)
    dense_vec = encode_query(query) if callable(encode_query) else embedder.embed_texts([query])[0]
    # Sparse query vector
    sparse_vec = _bm25_sparse(query)

    # Prefetch more candidates so RRF has good material to fuse
    prefetch_limit = max(top_k * 3, 30)

    prefetch = [
        Prefetch(
            query=dense_vec,
            using=DENSE_VECTOR_NAME,
            filter=qdrant_filter,
            limit=prefetch_limit,
        ),
        Prefetch(
            query=sparse_vec,
            using=SPARSE_VECTOR_NAME,
            filter=qdrant_filter,
            limit=prefetch_limit,
        ),
    ]

    results = client.query_points(
        collection_name=collection_name,
        prefetch=prefetch,
        query=FusionQuery(fusion=Fusion.RRF),
        with_payload=True,
        limit=top_k,
        query_filter=qdrant_filter,
    )

    payloads: list[dict[str, Any]] = []
    for point in results.points:
        payload = dict(point.payload or {})
        payload["_score"] = point.score
        payloads.append(payload)

    logger.info(
        "hybrid_search('%s', filters=%s) -> %d results",
        query[:60],
        filters,
        len(payloads),
    )
    return payloads
