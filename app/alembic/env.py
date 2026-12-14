"""Alembic environment — reads DATABASE_URL from sec_rag.config.Settings."""

from __future__ import annotations

import os
from logging.config import fileConfig

from pydantic import ValidationError
from sqlalchemy import pool
from sqlalchemy.ext.asyncio import async_engine_from_config

from alembic import context

# ---------------------------------------------------------------------------
# Alembic config object (gives access to alembic.ini values)
# ---------------------------------------------------------------------------
config = context.config

# Set up Python logging from the ini file.
if config.config_file_name is not None:
    # Keep the application loggers that already exist enabled: running migrations in a
    # process that has loggers must not silence them.
    fileConfig(config.config_file_name, disable_existing_loggers=False)


# ---------------------------------------------------------------------------
# Inject DATABASE_URL from Settings so we don't hard-code it in alembic.ini.
# We fall back to the env var directly if Settings can't be instantiated
# (e.g. during CI where only DATABASE_URL is set, not all required fields).
# ---------------------------------------------------------------------------
def _get_database_url() -> str:
    """Return the database URL from the application settings or env."""
    configured_url = config.get_main_option("sqlalchemy.url")
    if configured_url:
        return configured_url
    try:
        from sec_rag.config import get_settings  # noqa: PLC0415

        return get_settings().DATABASE_URL
    except ValidationError as exc:
        # Fall back to bare env-var for CI where only DATABASE_URL is set.
        url = os.environ.get("DATABASE_URL")
        if not url:
            raise RuntimeError(
                "DATABASE_URL must be set either in .env or as an environment variable."
            ) from exc
        return url


# Override the sqlalchemy.url in the ini with our dynamic value.
config.set_main_option("sqlalchemy.url", _get_database_url())

# ---------------------------------------------------------------------------
# Metadata — import Base from sec_rag.index.facts_store so that autogenerate
# works for the `facts` table.
# ---------------------------------------------------------------------------
try:
    from sec_rag.index.facts_store import Base  # noqa: PLC0415

    target_metadata = Base.metadata
except ImportError:
    # Fallback: no metadata available (e.g. first-run before package install)
    target_metadata = None


# ---------------------------------------------------------------------------
# Migration runners
# ---------------------------------------------------------------------------


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (emit SQL to stdout, no live DB)."""
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Run migrations through psycopg's asynchronous SQLAlchemy driver."""
    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    def do_run_migrations(connection) -> None:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()

    try:
        async with connectable.connect() as connection:
            await connection.run_sync(do_run_migrations)
    finally:
        await connectable.dispose()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode (requires a live DB connection)."""
    import asyncio

    if os.name == "nt":
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            runner.run(run_async_migrations())
    else:
        asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
