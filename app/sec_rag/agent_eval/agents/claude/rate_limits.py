"""What the rate-limit events of a Claude session say about the windows of the subscription.

The CLI reports a ``rate_limit_event`` with the window it concerns (``rateLimitType``) and, per
window, the utilization, the time it resets and its status. The utilization is in
``unifiedWindows`` and, at a warning, also at the top level of the event. Only what an event
carries is kept: a value it lacks stays ``None``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from sec_rag.agent_eval.trace import RateLimitReading, RateLimitWindow

_WINDOWS = "unifiedWindows"


def window_readings(info: Mapping[str, Any]) -> dict[str, RateLimitReading]:
    """The readings of one rate-limit event, by window name."""
    readings: dict[str, RateLimitReading] = {}
    windows = info.get(_WINDOWS)
    if isinstance(windows, Mapping):
        for name, window in windows.items():
            if isinstance(name, str) and isinstance(window, Mapping):
                readings[name] = _reading(window)
    named = info.get("rateLimitType")
    if isinstance(named, str):
        # The top level describes the window the event names; it fills what that window lacks.
        top, own = _reading(info), readings.get(named)
        readings[named] = top if own is None else _merged(own, top)
    return readings


def _reading(fields: Mapping[str, Any]) -> RateLimitReading:
    status = fields.get("status")
    return RateLimitReading(
        utilization=_utilization(fields.get("utilization")),
        resets_at=_moment(fields.get("resetsAt")),
        status=status if isinstance(status, str) else None,
    )


def _merged(own: RateLimitReading, other: RateLimitReading) -> RateLimitReading:
    return RateLimitReading(
        utilization=own.utilization if own.utilization is not None else other.utilization,
        resets_at=own.resets_at if own.resets_at is not None else other.resets_at,
        status=own.status if own.status is not None else other.status,
    )


def _utilization(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


def _moment(value: Any) -> datetime | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        return datetime.fromtimestamp(value, UTC)
    except (OverflowError, OSError, ValueError):
        return None


class RateLimitLog:
    """The first and the last reading of each window over the events of a session."""

    def __init__(self) -> None:
        self._first: dict[str, RateLimitReading] = {}
        self._last: dict[str, RateLimitReading] = {}

    def add(self, info: Mapping[str, Any]) -> None:
        for name, reading in window_readings(info).items():
            self._first.setdefault(name, reading)
            self._last[name] = reading

    def windows(self) -> tuple[RateLimitWindow, ...]:
        return tuple(
            RateLimitWindow(window=name, first=self._first[name], last=self._last[name])
            for name in sorted(self._first)
        )
