"""Async ports and adapters for durable catalog, selection, and operation state."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine


class CatalogStore(Protocol):
    async def replace_company(self, cik: str, name: str, refreshed: float, revision: str,
                              aliases: Sequence[str], filings: Sequence[Mapping[str, Any]]) -> None: ...
    async def company(self, alias: str) -> dict[str, Any] | None: ...
    async def filing(self, accession: str) -> dict[str, Any] | None: ...
    async def filings(self, cik: str) -> list[dict[str, Any]]: ...
    async def set_processing_state(self, accession: str, state: str) -> None: ...


class SelectionStore(Protocol):
    async def save(self, snapshot: Mapping[str, Any]) -> None: ...
    async def get(self, snapshot_id: str) -> dict[str, Any] | None: ...


class OperationStore(Protocol):
    async def create(self, operation: Mapping[str, Any]) -> None: ...
    async def get_operation(self, operation_id: str) -> dict[str, Any] | None: ...
    async def update_operation(self, operation: Mapping[str, Any]) -> None: ...


class MemoryStateStores:
    """In-memory implementation of all three state ports for contract tests."""

    def __init__(self) -> None:
        self.companies: dict[str, dict[str, Any]] = {}
        self.aliases: dict[str, str] = {}
        self.filing_rows: dict[str, dict[str, Any]] = {}
        self.processing: dict[str, str] = {}
        self.selections: dict[str, dict[str, Any]] = {}
        self.operations: dict[str, dict[str, Any]] = {}

    async def replace_company(self, cik: str, name: str, refreshed: float, revision: str,
                              aliases: Sequence[str], filings: Sequence[Mapping[str, Any]]) -> None:
        new_rows = {str(row["accession"]): {"accession": str(row["accession"]), "cik": cik,
                    "metadata": copy.deepcopy(dict(row))} for row in filings}
        old = {key for key, row in self.filing_rows.items() if row["cik"] == cik}
        self.filing_rows = {key: row for key, row in self.filing_rows.items() if key not in old}
        self.filing_rows.update(new_rows)
        for key in old - new_rows.keys():
            self.processing.pop(key, None)
        self.companies[cik] = {"cik": cik, "name": name, "refreshed": refreshed, "revision": revision}
        self.aliases = {key: value for key, value in self.aliases.items() if value != cik}
        self.aliases.update({alias: cik for alias in aliases})
        for accession in new_rows:
            self.processing.setdefault(accession, "discovered")

    async def company(self, alias: str) -> dict[str, Any] | None:
        cik = self.aliases.get(alias)
        return copy.deepcopy(self.companies.get(cik)) if cik else None

    async def filing(self, accession: str) -> dict[str, Any] | None:
        row = self.filing_rows.get(accession)
        if row is None:
            return None
        return {**copy.deepcopy(row["metadata"]), "processing_state": self.processing.get(accession, "discovered")}

    async def filings(self, cik: str) -> list[dict[str, Any]]:
        return [await self.filing(key) for key, row in self.filing_rows.items() if row["cik"] == cik]

    async def set_processing_state(self, accession: str, state: str) -> None:
        if accession not in self.filing_rows:
            raise ValueError("Accession is not in the catalog")
        self.processing[accession] = state

    async def save(self, snapshot: Mapping[str, Any]) -> None:
        self.selections[str(snapshot["id"])] = copy.deepcopy(dict(snapshot))

    async def get(self, snapshot_id: str) -> dict[str, Any] | None:
        value = self.selections.get(snapshot_id)
        return copy.deepcopy(value) if value is not None else None

    async def create(self, operation: Mapping[str, Any]) -> None:
        key = str(operation["operation_id"])
        if key in self.operations:
            raise ValueError("Operation already exists")
        self.operations[key] = copy.deepcopy(dict(operation))

    async def get_operation(self, operation_id: str) -> dict[str, Any] | None:
        value = self.operations.get(operation_id)
        return copy.deepcopy(value) if value is not None else None

    async def update_operation(self, operation: Mapping[str, Any]) -> None:
        key = str(operation["operation_id"])
        if key not in self.operations:
            raise ValueError("Unknown operation")
        self.operations[key] = copy.deepcopy(dict(operation))


class PostgresStateStores:
    """PostgreSQL adapter; each public mutation is one committed transaction."""

    def __init__(self, engine: AsyncEngine) -> None:
        self.engine = engine

    async def replace_company(self, cik: str, name: str, refreshed: float, revision: str,
                              aliases: Sequence[str], filings: Sequence[Mapping[str, Any]]) -> None:
        async with self.engine.begin() as db:
            await db.execute(text("""INSERT INTO pipeline.catalog_companies
                (cik,name,refreshed,revision) VALUES (:cik,:name,:refreshed,:revision)
                ON CONFLICT (cik) DO UPDATE SET name=EXCLUDED.name,
                refreshed=EXCLUDED.refreshed, revision=EXCLUDED.revision"""),
                {"cik": cik, "name": name, "refreshed": refreshed, "revision": revision})
            await db.execute(text("DELETE FROM pipeline.catalog_aliases WHERE cik=:cik"), {"cik": cik})
            await db.execute(text("DELETE FROM pipeline.catalog_filings WHERE cik=:cik"), {"cik": cik})
            for alias in aliases:
                await db.execute(text("""INSERT INTO pipeline.catalog_aliases(alias,cik)
                    VALUES (:alias,:cik) ON CONFLICT(alias) DO UPDATE SET cik=EXCLUDED.cik"""),
                    {"alias": alias, "cik": cik})
            for row in filings:
                accession = str(row["accession"])
                await db.execute(text("""INSERT INTO pipeline.catalog_filings(accession,cik,metadata)
                    VALUES (:accession,:cik,CAST(:metadata AS jsonb))"""),
                    {"accession": accession, "cik": cik, "metadata": json.dumps(dict(row))})
                await db.execute(text("""INSERT INTO pipeline.catalog_processing(accession,state)
                    VALUES (:accession,'discovered') ON CONFLICT(accession) DO NOTHING"""),
                    {"accession": accession})
            await db.execute(text("DELETE FROM pipeline.catalog_processing WHERE accession NOT IN "
                "(SELECT accession FROM pipeline.catalog_filings)"))

    async def company(self, alias: str) -> dict[str, Any] | None:
        async with self.engine.connect() as db:
            row = (await db.execute(text("""SELECT c.cik,c.name,c.refreshed,c.revision
                FROM pipeline.catalog_companies c JOIN pipeline.catalog_aliases a USING(cik)
                WHERE a.alias=:alias"""), {"alias": alias})).mappings().first()
        return dict(row) if row else None

    async def filing(self, accession: str) -> dict[str, Any] | None:
        async with self.engine.connect() as db:
            row = (await db.execute(text("""SELECT f.metadata,p.state FROM pipeline.catalog_filings f
                LEFT JOIN pipeline.catalog_processing p USING(accession) WHERE f.accession=:accession"""),
                {"accession": accession})).mappings().first()
        if row is None:
            return None
        return {**row["metadata"], "processing_state": row["state"] or "discovered"}

    async def filings(self, cik: str) -> list[dict[str, Any]]:
        async with self.engine.connect() as db:
            rows = (await db.execute(text("""SELECT f.metadata,p.state FROM pipeline.catalog_filings f
                LEFT JOIN pipeline.catalog_processing p USING(accession) WHERE f.cik=:cik
                ORDER BY f.accession"""), {"cik": cik})).mappings().all()
        return [{**row["metadata"], "processing_state": row["state"] or "discovered"} for row in rows]

    async def set_processing_state(self, accession: str, state: str) -> None:
        async with self.engine.begin() as db:
            result = await db.execute(text("""UPDATE pipeline.catalog_processing SET state=:state
                WHERE accession=:accession AND EXISTS (SELECT 1 FROM pipeline.catalog_filings
                WHERE accession=:accession)"""), {"accession": accession, "state": state})
            if result.rowcount != 1:
                raise ValueError("Accession is not in the catalog")

    async def save(self, snapshot: Mapping[str, Any]) -> None:
        async with self.engine.begin() as db:
            await db.execute(text("""INSERT INTO pipeline.catalog_selections
                (id,cik,revision,created,recency,selectable,bundles)
                VALUES (:id,:cik,:revision,:created,:recency,:selectable,CAST(:bundles AS jsonb))
                ON CONFLICT (id) DO UPDATE SET cik=EXCLUDED.cik, revision=EXCLUDED.revision,
                created=EXCLUDED.created, recency=EXCLUDED.recency,
                selectable=EXCLUDED.selectable, bundles=EXCLUDED.bundles"""),
                {**dict(snapshot), "bundles": json.dumps(snapshot["bundles"])})

    async def get(self, snapshot_id: str) -> dict[str, Any] | None:
        async with self.engine.connect() as db:
            row = (await db.execute(text("SELECT * FROM pipeline.catalog_selections WHERE id=:id"),
                                    {"id": snapshot_id})).mappings().first()
        return dict(row) if row else None

    async def create(self, operation: Mapping[str, Any]) -> None:
        async with self.engine.begin() as db:
            await db.execute(text("""INSERT INTO pipeline.operations
                (operation_id,created_at,deadline_at,status,paused_at,completed_at)
                VALUES (:operation_id,:created_at,:deadline_at,:status,:paused_at,:completed_at)"""),
                dict(operation))

    async def get_operation(self, operation_id: str) -> dict[str, Any] | None:
        async with self.engine.connect() as db:
            row = (await db.execute(text("SELECT * FROM pipeline.operations WHERE operation_id=:id"),
                                    {"id": operation_id})).mappings().first()
        return dict(row) if row else None

    async def update_operation(self, operation: Mapping[str, Any]) -> None:
        async with self.engine.begin() as db:
            result = await db.execute(text("""UPDATE pipeline.operations SET deadline_at=:deadline_at,
                status=:status,paused_at=:paused_at,completed_at=:completed_at
                WHERE operation_id=:operation_id"""), dict(operation))
            if result.rowcount != 1:
                raise ValueError("Unknown operation")


class PostgresCatalogStore(PostgresStateStores):
    pass


class PostgresSelectionStore(PostgresStateStores):
    pass


class PostgresOperationStore(PostgresStateStores):
    pass


class MemoryCatalogStore(MemoryStateStores):
    pass


class MemorySelectionStore(MemoryStateStores):
    pass


class MemoryOperationStore(MemoryStateStores):
    pass
