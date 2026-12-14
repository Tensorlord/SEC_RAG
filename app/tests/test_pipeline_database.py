"""Migration and async connection contract checks for pipeline persistence."""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, text
from sqlalchemy.ext.asyncio import create_async_engine

from alembic import command
from sec_rag.pipeline.database import (
    pipeline_connection,
    pipeline_transaction,
)

APP_DIR = Path(__file__).resolve().parents[1]
PRE_PIPELINE_REVISION = "b2c3d4e5f6a1"


def _run_async(awaitable: Any) -> Any:
    import asyncio

    if sys.platform == "win32":
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            return runner.run(awaitable)
    return asyncio.run(awaitable)


def _alembic_config(database_url: str) -> Config:
    config = Config(str(APP_DIR / "alembic.ini"))
    config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    return config


def _current_revision(database_url: str) -> str | None:
    engine = create_engine(database_url)
    try:
        with engine.connect() as connection:
            return MigrationContext.configure(connection).get_current_revision()
    finally:
        engine.dispose()


def _move_to(config: Config, database_url: str, revision: str) -> None:
    """Move the disposable database to a revision from any point in its history."""
    current = _current_revision(database_url)
    script = ScriptDirectory.from_config(config)
    target_is_ancestor = current is not None and revision in {
        item.revision for item in script.iterate_revisions(current, "base")
    }
    if target_is_ancestor:
        command.downgrade(config, revision)
    else:
        command.upgrade(config, revision)


def _pipeline_test_url() -> str | None:
    """Use only an explicit disposable-test DSN; never load app/.env here."""
    return os.environ.get("SECRAG_PIPELINE_TEST_DATABASE_URL")


def _database_schema(database_url: str) -> tuple[tuple[str, str, str, str], ...]:
    engine = create_async_engine(database_url)

    async def read_schema() -> tuple[tuple[str, str, str, str], ...]:
        async with engine.connect() as connection:
            result = await connection.execute(
                text(
                    """
                    SELECT schema_name, table_name, column_name, data_type
                    FROM (
                        SELECT schema_name, '' AS table_name, '' AS column_name,
                               '' AS data_type, 0 AS sort_order
                        FROM information_schema.schemata
                        WHERE schema_name NOT IN ('information_schema', 'pg_catalog')
                        UNION ALL
                        SELECT table_schema, table_name, column_name, data_type,
                               ordinal_position AS sort_order
                        FROM information_schema.columns
                        WHERE table_schema NOT IN ('information_schema', 'pg_catalog')
                          AND table_name <> 'alembic_version'
                    ) schema_state
                    ORDER BY schema_name, table_name, sort_order
                    """
                )
            )
            return tuple(tuple(row) for row in result.all())

    try:
        return _run_async(read_schema())
    finally:
        _run_async(engine.dispose())


def _seed_fact(database_url: str, accession: str) -> None:
    engine = create_async_engine(database_url)

    async def seed() -> None:
        async with engine.begin() as connection:
            await connection.execute(
                text(
                    """
                    INSERT INTO public.facts
                        (cik, ticker, taxonomy, concept, unit, end_date, accession)
                    VALUES ('0000000001', 'TST', 'us-gaap', 'Assets', 'USD',
                            '2025-12-31', :accession)
                    ON CONFLICT (cik, taxonomy, concept, unit, end_date, accession)
                    DO NOTHING
                    """
                ),
                {"accession": accession},
            )

    try:
        _run_async(seed())
    finally:
        _run_async(engine.dispose())


@pytest.mark.integration
def test_pipeline_migration_round_trip_preserves_existing_schema_and_facts() -> None:
    database_url = _pipeline_test_url()
    if not database_url:
        pytest.skip("set SECRAG_PIPELINE_TEST_DATABASE_URL to a disposable PostgreSQL database")

    config = _alembic_config(database_url)
    engine = create_async_engine(database_url)
    seeded_accession = uuid.uuid4().hex[:25]
    seeded = False

    async def count_facts() -> int:
        async with engine.connect() as connection:
            result = await connection.execute(text("SELECT count(*) FROM public.facts"))
            return result.scalar_one()

    try:
        _move_to(config, database_url, PRE_PIPELINE_REVISION)
        _seed_fact(database_url, seeded_accession)
        seeded = True
        baseline_schema = _database_schema(database_url)
        baseline_fact_count = _run_async(count_facts())
        command.upgrade(config, "head")
        upgraded_schema = _database_schema(database_url)
        assert any(row[0] == "pipeline" for row in upgraded_schema)
        assert all(row[0] != "pipeline" for row in baseline_schema)
        assert _run_async(count_facts()) == baseline_fact_count

        command.downgrade(config, PRE_PIPELINE_REVISION)
        assert _database_schema(database_url) == baseline_schema
        assert _run_async(count_facts()) == baseline_fact_count
    finally:
        _run_async(engine.dispose())
        try:
            command.upgrade(config, "head")
        finally:
            if seeded:
                cleanup = create_engine(database_url)
                try:
                    with cleanup.begin() as connection:
                        connection.execute(
                            text("DELETE FROM public.facts WHERE accession = :accession"),
                            {"accession": seeded_accession},
                        )
                finally:
                    cleanup.dispose()


@pytest.mark.integration
def test_reclaims_migration_keeps_existing_jobs_and_round_trips() -> None:
    database_url = _pipeline_test_url()
    if not database_url:
        pytest.skip("set SECRAG_PIPELINE_TEST_DATABASE_URL to a disposable PostgreSQL database")

    config = _alembic_config(database_url)
    before_reclaims = "d4e5f6a1b2c3"
    job_id = uuid.uuid4()
    engine = create_engine(database_url)

    def reclaims_column() -> list[tuple[str, str]]:
        with engine.connect() as connection:
            return [
                tuple(row)
                for row in connection.execute(
                    text(
                        "SELECT column_name, is_nullable FROM information_schema.columns "
                        "WHERE table_schema = 'pipeline' AND table_name = 'jobs' "
                        "AND column_name = 'reclaims'"
                    )
                )
            ]

    try:
        _move_to(config, database_url, before_reclaims)
        assert reclaims_column() == []
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO pipeline.jobs (id, idempotency_key, request, status, created_at) "
                    "VALUES (:id, :key, '{}'::jsonb, 'queued', now())"
                ),
                {"id": job_id, "key": f"migration-{job_id}"},
            )
        command.upgrade(config, "head")
        assert reclaims_column() == [("reclaims", "NO")]
        with engine.connect() as connection:
            count = connection.execute(
                text("SELECT reclaims FROM pipeline.jobs WHERE id = :id"), {"id": job_id}
            ).scalar_one()
        assert count == 0  # a job queued before the migration starts with a fresh budget
        command.downgrade(config, before_reclaims)
        assert reclaims_column() == []
        with engine.connect() as connection:
            assert connection.execute(
                text("SELECT count(*) FROM pipeline.jobs WHERE id = :id"), {"id": job_id}
            ).scalar_one() == 1
    finally:
        try:
            command.upgrade(config, "head")
            with engine.begin() as connection:
                connection.execute(text("DELETE FROM pipeline.jobs WHERE id = :id"), {"id": job_id})
        finally:
            engine.dispose()


@pytest.mark.parametrize("connection_scope", [pipeline_connection, pipeline_transaction])
def test_pipeline_connection_contract(
    pipeline_contract_engine: Any, connection_scope: Any
) -> None:
    """Both backends support the same scoped connection contract."""
    async def exercise() -> int:
        async with connection_scope(pipeline_contract_engine) as connection:
            result = await connection.execute(text("SELECT 1"))
            return result.scalar_one()

    assert _run_async(exercise()) == 1
