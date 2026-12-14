"""Embedder interface and default OpenAI implementation.

The :class:`Embedder` protocol defines a small, swappable contract:

    embed_texts(texts: list[str]) -> list[list[float]]

The default :class:`OpenAIEmbedder` uses ``text-embedding-3-small`` (or
whatever model is configured in ``Settings.EMBEDDING_MODEL``).  Swapping
to a local model (e.g. BAAI/bge-small via sentence-transformers) only
requires implementing the same :class:`Embedder` protocol.

Unit tests that don't want to call OpenAI should pass a mock/stub that
satisfies the protocol.

Usage::

    from sec_rag.index.embedder import OpenAIEmbedder
    from sec_rag.config import get_settings

    cfg = get_settings()
    embedder = OpenAIEmbedder(cfg)
    vectors = embedder.embed_texts(["Hello world", "Risk factors"])
"""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

from openai import OpenAI

from sec_rag.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Batch size for OpenAI embedding requests (max 2048 inputs per request).
_EMBED_BATCH_SIZE = 512


@runtime_checkable
class Embedder(Protocol):
    """Protocol that any embedder must satisfy.

    This is the sole coupling point between the indexing layer and the
    embedding backend.  A stub or a local-model implementation only needs
    to implement :meth:`embed_texts`.
    """

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed *texts* and return one vector per input.

        Args:
            texts: Non-empty list of plain-text strings.

        Returns:
            List of float vectors, same length as *texts*.
            Each inner list length equals the model's output dimension.
        """
        ...

    @property
    def dimensions(self) -> int:
        """Output vector dimension (needed when creating the Qdrant collection)."""
        ...


@runtime_checkable
class RetrievalEmbedder(Embedder, Protocol):
    """Role-aware contract for retrieval; legacy indexing callers retain Embedder."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed unformatted corpus documents."""
        ...

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        """Embed unformatted retrieval questions using the model's query treatment."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed one unformatted retrieval question."""
        ...


class OpenAIEmbedder:
    """Embedder backed by the OpenAI Embeddings API.

    Args:
        settings: Application settings.  Defaults to the cached singleton.
        client: Optional pre-built :class:`openai.OpenAI` client for testing.
    """

    # text-embedding-3-small output dimension
    _DIMENSION_MAP: dict[str, int] = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: OpenAI | None = None,
    ) -> None:
        self._cfg = settings or get_settings()
        self._model = self._cfg.EMBEDDING_MODEL
        self._client = client or OpenAI(api_key=self._cfg.OPENAI_API_KEY)

    @property
    def dimensions(self) -> int:
        """Return the output dimension for the configured model."""
        return self._DIMENSION_MAP.get(self._model, 1536)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed *texts* in batches and return a flat list of vectors.

        Args:
            texts: Non-empty list of plain-text strings.

        Returns:
            List of float vectors (len == len(texts)).

        Raises:
            ValueError: If *texts* is empty.
        """
        if not texts:
            raise ValueError("embed_texts requires at least one text.")

        all_vectors: list[list[float]] = []
        for i in range(0, len(texts), _EMBED_BATCH_SIZE):
            batch = texts[i : i + _EMBED_BATCH_SIZE]
            logger.debug(
                "Embedding batch %d-%d / %d via %s",
                i,
                i + len(batch),
                len(texts),
                self._model,
            )
            response = self._client.embeddings.create(
                input=batch,
                model=self._model,
            )
            # response.data is sorted by index
            vectors = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
            all_vectors.extend(vectors)

        return all_vectors
