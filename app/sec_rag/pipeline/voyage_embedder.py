"""Voyage embeddings adapter over the hosted HTTP API."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence

import httpx

from sec_rag.pipeline.embedder import EmbeddedVectors, EmbeddingError, validated_texts
from sec_rag.pipeline.provider_usage import tokens_of_payload, total_tokens

# The API accepts at most 1,000 inputs per request; a smaller batch keeps a request well
# below the per-request token limit of every model.
_BATCH_SIZE = 128
_CALL_TIMEOUT_SECONDS = 60.0
_DOCUMENT = "document"
_QUERY = "query"
_PROVIDER = "voyage"


class VoyageEmbedder:
    """Embed texts with a Voyage model; documents and queries use their own ``input_type``.

    Only the texts leave this process. A model configured as supporting the option gets
    ``output_dimension`` equal to the configured dimensions in every request; a model that
    does not (it refuses the option) is called without it and produces its native size. Either
    way a response whose vectors differ from the configured dimensions is refused, so the
    vectors always match the collection.
    """

    def __init__(
        self,
        *,
        endpoint: str,
        model: str,
        dimensions: int,
        output_dimension_supported: bool,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not isinstance(endpoint, str) or not endpoint.strip():
            raise ValueError("endpoint must be a nonempty string")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a nonempty string")
        if type(dimensions) is not int or dimensions < 1:
            raise ValueError("dimensions must be a positive integer")
        if type(output_dimension_supported) is not bool:
            raise ValueError("output_dimension_supported must be true or false")
        self._endpoint = endpoint
        self._model = model
        self._dimensions = dimensions
        self._output_dimension_supported = output_dimension_supported
        self._api_key = api_key if api_key is not None else os.environ.get("VOYAGE_API_KEY")
        self._client = client
        self._owns_client = client is None

    @property
    def provider(self) -> str:
        return _PROVIDER

    @property
    def model(self) -> str:
        return self._model

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _http_client(self) -> httpx.AsyncClient:
        # Building the client loads the CA bundle, so it waits for the first call.
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=_CALL_TIMEOUT_SECONDS)
        return self._client

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed(texts, _DOCUMENT)

    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed(texts, _QUERY)

    async def aclose(self) -> None:
        """Close the HTTP client when this adapter created it."""
        if self._owns_client and self._client is not None:
            await self._client.aclose()

    async def _embed(self, texts: Sequence[str], input_type: str) -> list[list[float]]:
        inputs = validated_texts(texts)
        if not self._api_key:
            raise EmbeddingError("Embedding provider is not configured")
        vectors: list[list[float]] = []
        tokens: list[int | None] = []
        for start in range(0, len(inputs), _BATCH_SIZE):
            batch = inputs[start : start + _BATCH_SIZE]
            try:
                response = await self._http_client().post(
                    self._endpoint,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json=self._request_body(batch, input_type),
                    timeout=_CALL_TIMEOUT_SECONDS,
                )
                response.raise_for_status()
                payload = response.json()
                vectors.extend(self._ordered_vectors(payload, len(batch)))
                tokens.append(tokens_of_payload(payload))
            except EmbeddingError:
                raise
            except Exception:
                # Provider exceptions may include request headers, including the API key.
                raise EmbeddingError("Embedding provider request failed") from None
        return EmbeddedVectors(vectors, tokens=total_tokens(tokens))

    def _request_body(self, batch: list[str], input_type: str) -> dict[str, object]:
        body: dict[str, object] = {"input": batch, "model": self._model, "input_type": input_type}
        if self._output_dimension_supported:
            body["output_dimension"] = self._dimensions
        body["output_dtype"] = "float"
        return body

    def _ordered_vectors(self, payload: object, expected: int) -> list[list[float]]:
        """The vectors of a response in input order, or ``EmbeddingError`` for a bad response."""
        invalid = EmbeddingError("Embedding provider returned an invalid response")
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise invalid
        items = payload["data"]
        if len(items) != expected:
            raise invalid
        by_index: dict[int, list[float]] = {}
        for item in items:
            if not isinstance(item, dict):
                raise invalid
            index, vector = item.get("index"), item.get("embedding")
            if (
                type(index) is not int
                or not 0 <= index < expected
                or index in by_index
                or not isinstance(vector, list)
                or len(vector) != self._dimensions
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in vector)
            ):
                raise invalid
            by_index[index] = [float(value) for value in vector]
        return [by_index[index] for index in range(expected)]
