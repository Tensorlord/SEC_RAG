"""Embedding port, in-memory fake, OpenAI adapter and the configured-provider factory."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from sec_rag.config import Settings, get_settings
from sec_rag.errors import ConfigurationError
from sec_rag.pipeline.provider_usage import WithTokens, total_tokens

OPENAI_PROVIDER = "openai"
VOYAGE_PROVIDER = "voyage"
PROVIDERS = (OPENAI_PROVIDER, VOYAGE_PROVIDER)
_BATCH_SIZE = 512
# The vector size of the in-memory fake when a test does not choose one.
_FAKE_DIMENSIONS = 1536


class Embedder(Protocol):
    """Separate document and query embedding paths.

    The provider, the model and the vector size describe one embedding space; changing any
    of them changes the index.
    """

    @property
    def provider(self) -> str: ...

    @property
    def model(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]: ...


class EmbeddedVectors(WithTokens):
    """The vectors of one embedding call, in input order, with the tokens the provider reported."""


class EmbeddingError(RuntimeError):
    """A safe provider or response error that contains no credential details."""


class FakeEmbedder:
    """Deterministic in-memory embedder that records document and query inputs.

    It reports one token per whitespace-separated word of each text as its provider usage.
    """

    def __init__(self, dimensions: int = _FAKE_DIMENSIONS) -> None:
        if type(dimensions) is not int or dimensions < 1:
            raise ValueError("dimensions must be a positive integer")
        self._dimensions = dimensions
        self.document_calls: list[list[str]] = []
        self.query_calls: list[list[str]] = []

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def provider(self) -> str:
        return "fake"

    @property
    def model(self) -> str:
        return "fake"

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        batch = validated_texts(texts)
        self.document_calls.append(batch)
        return self._embedded(batch)

    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        batch = validated_texts(texts)
        self.query_calls.append(batch)
        return self._embedded(batch)

    def _embedded(self, batch: list[str]) -> list[list[float]]:
        return EmbeddedVectors(
            (self._vector(text) for text in batch),
            tokens=sum(len(text.split()) for text in batch))

    def _vector(self, text: str) -> list[float]:
        return [float(len(text)), *([0.0] * (self._dimensions - 1))]


class OpenAIEmbedder:
    """Async OpenAI embeddings adapter using the configured application secret."""

    def __init__(
        self, settings: Settings | None = None, *, model: str, dimensions: int, client=None
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a nonempty string")
        if type(dimensions) is not int or dimensions < 1:
            raise ValueError("dimensions must be a positive integer")
        self._settings = settings or get_settings()
        self._model = model
        self._dimensions = dimensions
        self._client = client

    @property
    def provider(self) -> str:
        return OPENAI_PROVIDER

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model(self) -> str:
        return self._model

    def _provider_client(self):
        # The provider SDK is a large import; commands that never embed must not pay for it.
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key=self._settings.OPENAI_API_KEY)
        return self._client

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed(texts)

    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed(texts)

    async def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        inputs = validated_texts(texts)
        vectors: list[list[float]] = []
        tokens: list[int | None] = []
        for start in range(0, len(inputs), _BATCH_SIZE):
            batch = inputs[start : start + _BATCH_SIZE]
            try:
                response = await self._provider_client().embeddings.create(
                    input=batch,
                    model=self._model,
                    dimensions=self._dimensions,
                    encoding_format="float",
                )
                data = sorted(response.data, key=lambda item: item.index)
                batch_vectors = [list(item.embedding) for item in data]
                if len(batch_vectors) != len(batch) or any(
                    len(vector) != self._dimensions for vector in batch_vectors
                ):
                    raise EmbeddingError("Embedding provider returned an invalid response")
                vectors.extend(batch_vectors)
                reported = getattr(getattr(response, "usage", None), "total_tokens", None)
                tokens.append(reported if type(reported) is int and reported >= 0 else None)
            except EmbeddingError:
                raise
            except Exception:
                raise EmbeddingError("Embedding provider request failed") from None
        return EmbeddedVectors(vectors, tokens=total_tokens(tokens))


def validated_texts(texts: Sequence[str]) -> list[str]:
    if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Provide at least one nonempty text")
    return list(texts)


@dataclass(frozen=True)
class EmbeddingConfig:
    """The ``retrieval.embedding`` section: exactly these keys, no default of its own.

    ``endpoint`` is the provider's URL for a provider that is called over plain HTTP (Voyage)
    and null for one that its SDK reaches (OpenAI). ``output_dimension_supported`` says whether
    the Voyage model takes the ``output_dimension`` request option (some models only produce
    their native size and refuse the option); it is null for OpenAI, which always takes
    ``dimensions``.
    """

    provider: str
    model: str
    dimensions: int
    endpoint: str | None
    output_dimension_supported: bool | None

    def __post_init__(self) -> None:
        if self.provider not in PROVIDERS:
            raise ConfigurationError("retrieval.embedding.provider must be 'openai' or 'voyage'")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ConfigurationError("retrieval.embedding.model must be a nonempty string")
        if type(self.dimensions) is not int or self.dimensions < 1:
            raise ConfigurationError("retrieval.embedding.dimensions must be a positive integer")
        if self.provider == VOYAGE_PROVIDER:
            if not isinstance(self.endpoint, str) or not self.endpoint.strip():
                raise ConfigurationError("retrieval.embedding.endpoint must be a URL for voyage")
            if type(self.output_dimension_supported) is not bool:
                raise ConfigurationError(
                    "retrieval.embedding.output_dimension_supported must be true or false for voyage")
        else:
            if self.endpoint is not None:
                raise ConfigurationError("retrieval.embedding.endpoint must be null for openai")
            if self.output_dimension_supported is not None:
                raise ConfigurationError(
                    "retrieval.embedding.output_dimension_supported must be null for openai")

    @classmethod
    def from_mapping(cls, values) -> EmbeddingConfig:
        names = ("provider", "model", "dimensions", "endpoint", "output_dimension_supported")
        if not isinstance(values, dict):
            raise ConfigurationError("retrieval.embedding must be an object")
        for name in names:
            if name not in values:
                raise ConfigurationError(f"retrieval.embedding.{name} is missing")
        extra = sorted(set(values) - set(names))
        if extra:
            raise ConfigurationError(f"retrieval.embedding.{extra[0]} is not a known key")
        return cls(**{name: values[name] for name in names})


def build_embedder(config: EmbeddingConfig, settings: Settings | None = None) -> Embedder:
    """The embedder a configuration names; the provider's secret is read by the adapter."""
    if config.provider == VOYAGE_PROVIDER:
        from sec_rag.pipeline.voyage_embedder import VoyageEmbedder

        assert config.endpoint is not None
        assert config.output_dimension_supported is not None
        return VoyageEmbedder(
            endpoint=config.endpoint, model=config.model, dimensions=config.dimensions,
            output_dimension_supported=config.output_dimension_supported)
    return OpenAIEmbedder(settings, model=config.model, dimensions=config.dimensions)
