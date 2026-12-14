"""Shared pytest fixtures for the SEC-RAG test suite.

Provides the ``pg_database_url`` fixture used by Postgres integration tests.
It resolves the DATABASE_URL via the application's Settings (which loads from
app/.env), falling back to the OS environment.  The fixture performs a quick
connectivity check and skips the test if Postgres is genuinely unreachable.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import create_engine, text

from sec_rag.pipeline.database import create_pipeline_engine


def _run_async(awaitable: Any) -> Any:
    import asyncio

    if sys.platform == "win32":
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            return runner.run(awaitable)
    return asyncio.run(awaitable)


class _MemoryPipelineConnection:
    async def execute(self, statement: Any) -> Any:
        assert str(statement) == "SELECT 1"
        return SimpleNamespace(scalar_one=lambda: 1)


class _MemoryPipelineEngine:
    def connect(self) -> Any:
        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def connection_scope() -> Any:
            yield _MemoryPipelineConnection()

        return connection_scope()

    def begin(self) -> Any:
        return self.connect()


@pytest.fixture(params=["memory", "postgres"], ids=["memory", "postgres"])
def pipeline_contract_engine(request: pytest.FixtureRequest) -> Any:
    """Shared backend for connection and future persistence contract suites."""
    if request.param == "memory":
        yield _MemoryPipelineEngine()
        return

    database_url = os.environ.get("SECRAG_PIPELINE_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("set SECRAG_PIPELINE_TEST_DATABASE_URL to a disposable PostgreSQL database")
    engine = create_pipeline_engine(database_url)
    try:
        yield engine
    finally:
        _run_async(engine.dispose())


def _resolve_db_url() -> str | None:
    """Return DATABASE_URL from Settings or the OS env, or None if absent."""
    # Try Settings first — they load app/.env via pydantic-settings, so the URL
    # is available even when it has NOT been exported to the OS environment.
    try:
        from sec_rag.config import get_settings

        return get_settings().DATABASE_URL
    except Exception:  # noqa: BLE001
        pass
    # Fall back to OS env in case the caller has already exported it.
    return os.environ.get("DATABASE_URL")


def _pg_reachable(url: str) -> bool:
    """Return True when Postgres is up and the facts table is accessible."""
    try:
        engine = create_engine(url, pool_pre_ping=True)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1 FROM facts LIMIT 1"))
        return True
    except Exception:  # noqa: BLE001
        return False


def _assert_facts_at_head(url: str) -> None:
    from pathlib import Path

    from alembic.config import Config
    from alembic.runtime.migration import MigrationContext
    from alembic.script import ScriptDirectory

    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    head = ScriptDirectory.from_config(config).get_current_head()
    engine = create_engine(url)
    try:
        with engine.connect() as connection:
            current = MigrationContext.configure(connection).get_current_revision()
    finally:
        engine.dispose()
    if current != head:
        pytest.fail(
            f"facts database is at revision {current}, expected head {head}; "
            "run 'alembic upgrade head'"
        )


@pytest.fixture
def facts_database_url() -> str:
    """Return a configured database only after verifying its Alembic head."""
    url = _resolve_db_url()
    if url is None:
        pytest.skip(
            "DATABASE_URL not configured — set it in app/.env or export it to "
            "the environment to run Postgres integration tests"
        )
    _assert_facts_at_head(url)
    return url


@pytest.fixture(scope="session")
def pg_database_url() -> str:
    """Session-scoped fixture that yields the DATABASE_URL for integration tests.

    Resolution order:
      1. ``get_settings().DATABASE_URL`` (loads ``app/.env`` via pydantic-settings)
      2. ``os.environ["DATABASE_URL"]`` (explicit export, useful in CI)

    Skips the test immediately with a clear reason when:
    - Neither source provides a URL, or
    - The URL is set but Postgres is not reachable / the facts table is absent.
    """
    url = _resolve_db_url()
    if url is None:
        pytest.skip(
            "DATABASE_URL not configured — set it in app/.env or export it to "
            "the environment to run Postgres integration tests"
        )
    if not _pg_reachable(url):
        pytest.skip(
            f"Postgres unreachable at configured DATABASE_URL ({url[:30]}...) — "
            "start the database or check your connection settings"
        )
    return url
