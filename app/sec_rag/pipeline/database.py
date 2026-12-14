"""Async PostgreSQL connection lifecycle for pipeline persistence."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine


def create_pipeline_engine(database_url: str | None = None) -> AsyncEngine:
    """Create an async psycopg engine; the caller owns and must dispose it."""
    if database_url is None:
        from sec_rag.config import get_settings

        database_url = get_settings().DATABASE_URL

    url = make_url(database_url)
    if url.get_backend_name() != "postgresql":
        raise ValueError("Pipeline persistence requires a PostgreSQL URL")
    if url.drivername == "postgresql":
        url = url.set(drivername="postgresql+psycopg")
    elif url.drivername != "postgresql+psycopg":
        raise ValueError("Pipeline persistence requires the psycopg 3 driver")
    return create_async_engine(url)


@asynccontextmanager
async def pipeline_connection(engine: AsyncEngine) -> AsyncIterator[AsyncConnection]:
    """Yield a connection and always return it to the engine's pool."""
    async with engine.connect() as connection:
        yield connection


@asynccontextmanager
async def pipeline_transaction(engine: AsyncEngine) -> AsyncIterator[AsyncConnection]:
    """Yield a transaction-scoped connection, committing or rolling back on exit."""
    async with engine.begin() as connection:
        yield connection
