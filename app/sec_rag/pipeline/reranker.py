"""Port and deterministic fake for ordering retrieval candidates by relevance."""

from __future__ import annotations

import asyncio
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import httpx

from sec_rag.pipeline.provider_usage import WithTokens, tokens_of_payload

# Keep this provider call bounded below the retrieval operation's 30-second budget.
_CALL_TIMEOUT_SECONDS = 20.0

@dataclass(frozen=True)
class RerankCandidate:
    """Text sent to a reranker together with its caller-owned identifier."""

    candidate_id: str
    text: str


class RankedCandidates(WithTokens):
    """Candidates ordered by relevance, with the tokens the provider reported for the call."""


class RerankerUnavailable(RuntimeError):
    """Raised when a reranker cannot provide a ranking."""


class Reranker(Protocol):
    """Order candidates from most to least relevant, preserving input order on ties."""

    async def rerank(
        self, query: str, candidates: Sequence[RerankCandidate]
    ) -> list[RerankCandidate]: ...


class FakeReranker:
    """In-memory reranker with explicit scores for contract tests and local use."""

    def __init__(
        self,
        scores: Mapping[str, float],
        *,
        unavailable: bool = False,
        tokens: int | None = None,
    ) -> None:
        self._scores = dict(scores)
        self._unavailable = unavailable
        self._tokens = tokens  # the usage this fake reports for every call

    async def rerank(
        self, query: str, candidates: Sequence[RerankCandidate]
    ) -> list[RerankCandidate]:
        del query  # The fake's ranking is configured explicitly by candidate id.
        if self._unavailable:
            raise RerankerUnavailable("reranker is unavailable")
        if any(candidate.candidate_id not in self._scores for candidate in candidates):
            raise ValueError("fake reranker has no score for a candidate")
        return RankedCandidates(
            sorted(
                candidates,
                key=lambda candidate: self._scores[candidate.candidate_id],
                reverse=True,
            ),
            tokens=self._tokens,
        )


class VoyageReranker:
    """Hosted reranker adapter. Only query and candidate text leave this process."""

    def __init__(
        self,
        *,
        endpoint: str,
        model: str,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
    ):
        self._endpoint = endpoint
        self._model = model
        self._api_key = api_key if api_key is not None else os.environ.get("VOYAGE_API_KEY")
        self._client = client
        self._owns_client = client is None

    def _http_client(self) -> httpx.AsyncClient:
        # Building the client loads the CA bundle, so it waits for the first call.
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=_CALL_TIMEOUT_SECONDS)
        return self._client

    async def rerank(
        self, query: str, candidates: Sequence[RerankCandidate]
    ) -> list[RerankCandidate]:
        if not self._api_key:
            raise RerankerUnavailable("reranker is unavailable")
        if not query.strip() or any(not candidate.text.strip() for candidate in candidates):
            raise ValueError("query and candidate texts must be nonempty")
        if not candidates:
            return []

        try:
            async with asyncio.timeout(_CALL_TIMEOUT_SECONDS):
                response = await self._http_client().post(
                    self._endpoint,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json={
                        "query": query,
                        "documents": [candidate.text for candidate in candidates],
                        "model": self._model,
                    },
                    timeout=_CALL_TIMEOUT_SECONDS,
                )
            response.raise_for_status()
            payload = response.json()
            return RankedCandidates(
                _ranked_candidates(payload, candidates), tokens=tokens_of_payload(payload))
        except RerankerUnavailable:
            raise
        except Exception:
            # Provider exceptions may include request headers, including the API key.
            raise RerankerUnavailable("reranker is unavailable") from None

    async def aclose(self) -> None:
        """Close the HTTP client when this adapter created it."""
        if self._owns_client and self._client is not None:
            await self._client.aclose()


def _ranked_candidates(
    payload: object, candidates: Sequence[RerankCandidate]
) -> list[RerankCandidate]:
    """Validate the provider response as a full, ordered permutation of candidates."""
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise RerankerUnavailable("reranker is unavailable")

    ranked: list[RerankCandidate] = []
    seen: set[int] = set()
    try:
        for result in payload["data"]:
            if not isinstance(result, dict):
                raise ValueError
            index = result["index"]
            score = result["relevance_score"]
            if (
                type(index) is not int
                or index < 0
                or index >= len(candidates)
                or index in seen
                or type(score) not in (float, int)
                or not math.isfinite(score)
            ):
                raise ValueError
            seen.add(index)
            ranked.append(candidates[index])
        if len(ranked) != len(candidates):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise RerankerUnavailable("reranker is unavailable") from None
    return ranked
