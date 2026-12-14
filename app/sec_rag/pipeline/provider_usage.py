"""Provider-reported token usage carried by the results of the embedder and reranker ports."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


class WithTokens(list):
    """A list result that also carries the tokens the provider reported for the call.

    It behaves as the plain list a port always returned, so callers that ignore usage are
    unchanged. ``tokens`` is None when the provider reported nothing.
    """

    tokens: int | None

    def __init__(self, items: Iterable[Any] = (), *, tokens: int | None = None) -> None:
        super().__init__(items)
        self.tokens = tokens


def reported_tokens(result: object) -> int | None:
    """The tokens a port result reports, or None for a result that carries no usage."""
    tokens = getattr(result, "tokens", None)
    return tokens if type(tokens) is int and tokens >= 0 else None


def tokens_of_payload(payload: object) -> int | None:
    """``usage.total_tokens`` of a Voyage response body, or None when absent or malformed."""
    usage = payload.get("usage") if isinstance(payload, dict) else None
    value = usage.get("total_tokens") if isinstance(usage, dict) else None
    return value if type(value) is int and value >= 0 else None


def total_tokens(parts: Iterable[int | None]) -> int | None:
    """The sum of per-request tokens; None when any request did not report its usage."""
    counted = list(parts)
    if not counted or any(part is None for part in counted):
        return None
    return sum(part for part in counted if part is not None)
