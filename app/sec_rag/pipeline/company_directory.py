"""Company directory: the SEC ticker catalog, searched by words or looked up by a whole value.

``search`` lists the entries whose name or tickers hold the words of a query; ``listed_as`` gives
the entries that list a value, whole, as a ticker or as a full name. The directory decides
nothing about what the text means: it does not rank, fuzzy-match, expand abbreviations or drop
legal suffixes, and it holds no list of words.
The catalog is the parsed SEC ``company_tickers.json``, downloaded by an injected async callable,
kept in memory for ``ttl_seconds`` and rebuilt on the first lookup after that.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, fields
from datetime import UTC, datetime

from sec_rag.catalog import add_ticker_file_entry
from sec_rag.errors import CompanyDirectoryUnavailable, ConfigurationError

logger = logging.getLogger(__name__)

# No new download for this long after a failed attempt, so that a SEC outage does not add
# ``download_wait_seconds`` to every lookup.
_PAUSE_AFTER_FAILURE_SECONDS = 60
# The bounds of ``max_response_bytes``: the empty answer is 101 bytes and the client reads
# at most 4 MiB.
_MIN_RESPONSE_BYTES = 1024
_MAX_RESPONSE_BYTES = 1048576
_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def _is_integer(value) -> bool:
    return type(value) is int


def _is_positive_finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


@dataclass(frozen=True)
class CompanyDirectoryConfig:
    """The ``company_directory`` section: exactly these keys, no default of its own."""

    max_matches: int
    max_response_bytes: int
    ttl_seconds: float
    download_wait_seconds: float

    def __post_init__(self):
        if not _is_integer(self.max_matches) or self.max_matches < 1:
            raise ConfigurationError("company_directory.max_matches must be an integer of at least 1")
        if (not _is_integer(self.max_response_bytes)
                or not _MIN_RESPONSE_BYTES <= self.max_response_bytes <= _MAX_RESPONSE_BYTES):
            raise ConfigurationError("company_directory.max_response_bytes is out of range")
        if not _is_positive_finite(self.ttl_seconds):
            raise ConfigurationError("company_directory.ttl_seconds must be a positive finite number")
        if not _is_positive_finite(self.download_wait_seconds):
            raise ConfigurationError(
                "company_directory.download_wait_seconds must be a positive finite number")

    @classmethod
    def from_mapping(cls, values) -> CompanyDirectoryConfig:
        """Build from the section; a missing key or a key this class does not read is an error."""
        names = {field.name for field in fields(cls)}
        if not isinstance(values, dict) or set(values) != names:
            raise ConfigurationError("The company_directory section must hold exactly its keys")
        return cls(**{name: values[name] for name in names})


def normalized_words(text: str) -> list[str]:
    """Normalize a query or company name: lower-case, every non-alphanumeric character a blank, split."""
    lowered = text.lower()
    return "".join(character if character.isalnum() else " " for character in lowered).split()


@dataclass(frozen=True)
class _Entry:
    record: dict  # {cik, name, tickers}: what a match shows
    name: str  # the normalized name, words separated by one blank; may be empty
    tickers: tuple[str, ...]  # lower-cased
    identifiers: frozenset[str]  # every ticker and full name of the CIK, stripped and case-folded


@dataclass(frozen=True)
class _Form:
    entries: tuple[_Entry, ...]
    fetched_at: str


def _check_member(member) -> None:
    if not isinstance(member, dict):
        raise ValueError("A catalog member is not an object")
    cik = member.get("cik_str")
    if type(cik) is not int or cik <= 0:
        raise ValueError("A catalog member has no positive integer cik_str")
    for key in ("ticker", "title"):
        value = member.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"A catalog member has no {key}")


def _build_entries(file) -> tuple[_Entry, ...]:
    """Check the downloaded file and fold it into one entry per CIK, in order of first appearance."""
    if not isinstance(file, dict) or not file:
        raise ValueError("The catalog file is not a non-empty object")
    records: dict[str, dict] = {}
    identifiers: dict[str, set[str]] = {}
    for member in file.values():
        _check_member(member)
        add_ticker_file_entry(records, member)
        # A record keeps the first title of its CIK; a lookup by name knows every title.
        identifiers.setdefault(str(member["cik_str"]).zfill(10), set()).update(
            (_identifier(member["ticker"]), _identifier(member["title"])))
    return tuple(
        _Entry(record=record, name=" ".join(normalized_words(record["name"])),
               tickers=tuple(ticker.lower() for ticker in record["tickers"]),
               identifiers=frozenset(identifiers[cik]))
        for cik, record in records.items()
    )


def _identifier(value: str) -> str:
    """A ticker, a full name or a value looked up among them, in the form they are compared in."""
    return value.strip().casefold()


def _copy(record: dict) -> dict:
    return {"cik": record["cik"], "name": record["name"], "tickers": list(record["tickers"])}


def _json_size(value) -> int:
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))


class CompanyDirectory:
    """Search and whole-value lookup over the SEC ticker catalog, kept in memory.

    ``download`` is an async callable without arguments that returns the parsed catalog file;
    ``clock`` returns epoch seconds. At most one download runs at a time and it belongs to the
    directory, not to the lookup that started it: a lookup that is cancelled leaves it running
    for the others.
    """

    def __init__(self, config: CompanyDirectoryConfig,
                 download: Callable[[], Awaitable[dict]], clock: Callable[[], float] = time.time):
        self.config, self._download, self._clock = config, download, clock
        self._form: _Form | None = None
        self._fetched_epoch = 0.0
        self._failed_at: float | None = None
        self._inflight: asyncio.Task | None = None

    async def search(self, query: str) -> dict:
        """The ``companies search`` response body for ``query``; ``CompanyDirectoryUnavailable`` without a catalog."""
        words = list(dict.fromkeys(normalized_words(query)))
        if not words:
            raise ValueError("The query has no letter or digit")
        form = await self._current_form()
        matches = [entry.record for entry in form.entries
                   if all(word in entry.name or any(word in ticker for ticker in entry.tickers)
                          for word in words)]
        return self._body(matches, form.fetched_at)

    async def listed_as(self, value: str) -> list[dict]:
        """The ``{cik, name, tickers}`` of each CIK that lists ``value``, in the order of the CIKs.

        The stripped value is compared with each ticker and each full name of each entry, whole and
        without regard to case, never as a part of a longer text. The lookup uses the list
        ``search`` uses and downloads it only when ``search`` would;
        ``CompanyDirectoryUnavailable`` without a catalog.
        """
        wanted = _identifier(value)
        form = await self._current_form()
        return sorted((_copy(entry.record) for entry in form.entries if wanted in entry.identifiers),
                      key=lambda record: record["cik"])

    def _body(self, matches: list[dict], fetched_at: str) -> dict:
        """At most ``max_matches`` rows, the largest prefix whose body fits ``max_response_bytes``."""
        total = len(matches)

        def empty_size(truncated: bool) -> int:
            return _json_size({"matches": [], "total_matches": total, "truncated": truncated,
                               "catalog_fetched_at": fetched_at})

        # The body with k rows is the empty body plus the rows and the ", " between them; a row
        # serializes the same inside the body as alone. ``truncated`` is true unless every match is in.
        count, size = 0, empty_size(total > 0)
        for row in matches[:self.config.max_matches]:
            grown = size + _json_size(row) + (2 if count else 0)
            if count + 1 == total:
                grown += empty_size(False) - empty_size(True)
            if grown > self.config.max_response_bytes:
                break
            count, size = count + 1, grown
        return {"matches": [_copy(row) for row in matches[:count]],
                "total_matches": total, "truncated": count < total,
                "catalog_fetched_at": fetched_at}

    async def _current_form(self) -> _Form:
        now = self._clock()
        if self._form is not None and now - self._fetched_epoch < self.config.ttl_seconds:
            return self._form
        task = self._inflight
        if task is None or task.done():
            if self._failed_at is not None and now - self._failed_at < _PAUSE_AFTER_FAILURE_SECONDS:
                return self._older_form()
            task = self._inflight = asyncio.create_task(self._refresh())
        try:
            # The shield keeps a cancelled waiter from cancelling the download the others wait for.
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.cancelled() or asyncio.current_task().cancelling():
                raise
            # The shared download itself was cancelled, not this lookup: it counts as a failed one.
        return self._older_form()

    def _older_form(self) -> _Form:
        if self._form is None:
            raise CompanyDirectoryUnavailable
        return self._form

    async def _refresh(self) -> None:
        """Download and check the file and replace the form; a failure only starts the pause."""
        try:
            file = await asyncio.wait_for(self._download(), self.config.download_wait_seconds)
            entries = _build_entries(file)
        except Exception as exc:
            self._failed_at = self._clock()
            logger.warning("The company directory download failed: %s", type(exc).__name__, exc_info=exc)
            return
        self._fetched_epoch = self._clock()
        self._form = _Form(
            entries=entries,
            fetched_at=datetime.fromtimestamp(self._fetched_epoch, tz=UTC).strftime(_TIME_FORMAT))
