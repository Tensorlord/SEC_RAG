"""Single SEC HTTP boundary with a shared, persistent cross-process budget.

All bulk workers and retry/redirect attempts must use this boundary. Existing
edgartools clients do not share this budget and must not run concurrently.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx
from dotenv import dotenv_values


@dataclass(frozen=True)
class FetchResult:
    content: bytes
    url: str
    status_code: int
    retrieved_at: str
    sha256: str
    headers: dict[str, str]


class SharedSecBudget:
    """Serialize request starts across threads/processes sharing one SQLite file."""

    def __init__(self, config: dict):
        rate = config["requests_per_second"]
        if not 0 < rate <= config["policy_max_requests_per_second"]:
            raise ValueError("SEC request budget exceeds configured policy maximum")
        self.interval = 1 / rate
        self.path = Path(config["budget_database"])
        self.timeout = config["sqlite_timeout_seconds"]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=self.timeout)) as connection, connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS budget (id INTEGER PRIMARY KEY CHECK(id=1), last_start REAL NOT NULL)"
            )
            connection.execute("INSERT OR IGNORE INTO budget VALUES (1, 0)")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS budget_policy (id INTEGER PRIMARY KEY CHECK(id=1), interval REAL NOT NULL)"
            )
            connection.execute(
                "INSERT OR IGNORE INTO budget_policy VALUES (1, ?)", (self.interval,)
            )
            if (
                connection.execute("SELECT interval FROM budget_policy WHERE id=1").fetchone()[0]
                != self.interval
            ):
                raise ValueError(
                    "Shared SEC budget configuration mismatch; coordinate all callers before changing rate"
                )

    def acquire(self) -> None:
        """Consume a shared slot (use request_slot around actual HTTP calls)."""
        with self.request_slot():
            pass

    @contextmanager
    def request_slot(self):
        # Keep the shared lock across the actual request, so a paused caller
        # cannot dispatch late into another worker's slot. Spacing after each
        # completion is intentionally conservative and allows no burst.
        with closing(sqlite3.connect(self.path, timeout=self.timeout)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            last = connection.execute("SELECT last_start FROM budget WHERE id=1").fetchone()[0]
            wait = last + self.interval - time.time()
            if wait > 0:
                time.sleep(wait)
            try:
                yield
            finally:
                connection.execute("UPDATE budget SET last_start=? WHERE id=1", (time.time(),))
                connection.commit()


class SecHttpClient:
    """Configured SEC-only GET client. No secret values appear in errors/logs.

    ``get(url) -> FetchResult`` raises httpx.HTTPStatusError on terminal HTTP
    outcomes (including 403/404), and never rotates identities to bypass denial.
    Pass an httpx transport only for offline fixtures.
    """

    def __init__(self, config: dict, *, transport: httpx.BaseTransport | None = None):
        self.config = config
        identity = os.environ.get(config["identity_environment_variable"])
        if not identity and config["identity_env_file"]:
            identity = dotenv_values(config["identity_env_file"]).get(
                config["identity_environment_variable"]
            )
        if not identity or not re.search(r"[^\s@]+@[^\s@]+\.[^\s@]+", identity):
            raise ValueError("SEC declared identity is absent/invalid in configured secret storage")
        if (
            config["max_attempts"] < 1
            or len(config["backoff_seconds"]) < config["max_attempts"] - 1
        ):
            raise ValueError("Invalid retry configuration")
        self.budget = SharedSecBudget(config)
        self.client = httpx.Client(
            headers={"User-Agent": identity},
            timeout=config["timeout_seconds"],
            follow_redirects=False,
            transport=transport,
        )

    def __enter__(self) -> SecHttpClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.client.close()

    def _validate_url(self, url: str) -> None:
        parsed = urlparse(url)
        if (
            parsed.scheme != "https"
            or parsed.hostname not in self.config["allowed_hosts"]
            or parsed.username
            or parsed.password
        ):
            raise ValueError("Request/redirect outside configured SEC HTTPS hosts")

    def get(self, url: str) -> FetchResult:
        for attempt in range(self.config["max_attempts"]):
            current, redirects = url, 0
            try:
                while True:
                    self._validate_url(current)
                    with self.budget.request_slot():
                        response = self.client.get(current)
                    if response.is_redirect:
                        if redirects >= self.config["max_redirects"]:
                            raise ValueError("SEC redirect limit exceeded")
                        current = urljoin(current, response.headers["location"])
                        redirects += 1
                        continue
                    break
            except httpx.TransportError:
                if attempt + 1 == self.config["max_attempts"]:
                    raise
                time.sleep(self.config["backoff_seconds"][attempt])
                continue
            if (
                response.status_code in self.config["retry_statuses"]
                and attempt + 1 < self.config["max_attempts"]
            ):
                wait = self.config["backoff_seconds"][attempt]
                retry_after = response.headers.get("retry-after")
                if retry_after:
                    try:
                        delay = float(retry_after)
                    except ValueError:
                        delay = (
                            parsedate_to_datetime(retry_after) - datetime.now(UTC)
                        ).total_seconds()
                    if delay > self.config["max_retry_after_seconds"]:
                        response.raise_for_status()
                    wait = max(wait, delay)
                time.sleep(wait)
                continue
            response.raise_for_status()
            content = response.content
            return FetchResult(
                content,
                current,
                response.status_code,
                datetime.now(UTC).isoformat(),
                hashlib.sha256(content).hexdigest(),
                {
                    k: v
                    for k, v in response.headers.items()
                    if k in ("date", "last-modified", "etag", "content-type", "content-length")
                },
            )
        raise RuntimeError("SEC retry attempts exhausted")


def load_access_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
