"""Unit tests for sec_rag.index.embedder.

Uses a mock OpenAI client — no real API calls are made.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from sec_rag.index.embedder import Embedder, OpenAIEmbedder  # noqa: F401

# ── helpers ────────────────────────────────────────────────────────────────────


def _make_mock_client(dim: int = 1536, batch_size: int = 512) -> MagicMock:
    """Return a mock openai.OpenAI whose embeddings.create() returns fake vectors."""

    def _fake_create(input: list[str], model: str) -> SimpleNamespace:  # noqa: A002
        data = [SimpleNamespace(embedding=[0.1] * dim, index=i) for i, _ in enumerate(input)]
        return SimpleNamespace(data=data)

    mock_client = MagicMock()
    mock_client.embeddings.create.side_effect = _fake_create
    return mock_client


def _make_embedder(dim: int = 1536) -> OpenAIEmbedder:
    """Return an OpenAIEmbedder with a mocked OpenAI client."""
    with patch("sec_rag.index.embedder.get_settings") as mock_cfg:
        mock_cfg.return_value = SimpleNamespace(
            OPENAI_API_KEY="sk-test",
            EMBEDDING_MODEL="text-embedding-3-small",
        )
        embedder = OpenAIEmbedder(client=_make_mock_client(dim=dim))
    return embedder


# ── protocol check ─────────────────────────────────────────────────────────────


def test_openai_embedder_satisfies_protocol() -> None:
    embedder = _make_embedder()
    assert isinstance(embedder, Embedder)


# ── dimensions ─────────────────────────────────────────────────────────────────


def test_dimensions_small() -> None:
    embedder = _make_embedder()
    assert embedder.dimensions == 1536


def test_dimensions_unknown_model_defaults_1536() -> None:
    with patch("sec_rag.index.embedder.get_settings") as mock_cfg:
        mock_cfg.return_value = SimpleNamespace(
            OPENAI_API_KEY="sk-test",
            EMBEDDING_MODEL="text-embedding-unknown-xyz",
        )
        embedder = OpenAIEmbedder(client=_make_mock_client())
    assert embedder.dimensions == 1536


# ── embed_texts ────────────────────────────────────────────────────────────────


def test_embed_texts_single() -> None:
    embedder = _make_embedder()
    result = embedder.embed_texts(["Hello world"])
    assert len(result) == 1
    assert len(result[0]) == 1536
    assert isinstance(result[0][0], float)


def test_embed_texts_multiple() -> None:
    embedder = _make_embedder()
    texts = ["First text", "Second text", "Third text"]
    result = embedder.embed_texts(texts)
    assert len(result) == 3
    for vec in result:
        assert len(vec) == 1536


def test_embed_texts_empty_raises() -> None:
    embedder = _make_embedder()
    with pytest.raises(ValueError, match="at least one text"):
        embedder.embed_texts([])


def test_embed_texts_calls_openai_once_for_small_batch() -> None:
    mock_client = _make_mock_client()
    with patch("sec_rag.index.embedder.get_settings") as mock_cfg:
        mock_cfg.return_value = SimpleNamespace(
            OPENAI_API_KEY="sk-test",
            EMBEDDING_MODEL="text-embedding-3-small",
        )
        embedder = OpenAIEmbedder(client=mock_client)

    texts = ["a", "b", "c"]
    embedder.embed_texts(texts)
    # All three fit in one batch (batch_size=512)
    assert mock_client.embeddings.create.call_count == 1


def test_embed_texts_batches_large_input() -> None:
    """Input >512 texts should be split into multiple API calls."""
    mock_client = _make_mock_client()
    with patch("sec_rag.index.embedder.get_settings") as mock_cfg:
        mock_cfg.return_value = SimpleNamespace(
            OPENAI_API_KEY="sk-test",
            EMBEDDING_MODEL="text-embedding-3-small",
        )
        embedder = OpenAIEmbedder(client=mock_client)

    # Produce 513 texts — should trigger 2 batches
    texts = [f"text {i}" for i in range(513)]
    result = embedder.embed_texts(texts)
    assert len(result) == 513
    assert mock_client.embeddings.create.call_count == 2
