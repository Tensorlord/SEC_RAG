"""Commands import and construct only the clients they use."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from sec_rag.pipeline.chunk_index import ChunkFilters, ChunkRecord, InMemoryChunkIndex
from sec_rag.pipeline.deferred_chunk_index import DeferredChunkIndex
from tests.test_pipeline_chunk_index import chunk_index_contract

APP_ROOT = Path(__file__).parents[1]
HEAVY_CLIENTS = ("qdrant_client", "openai")

_REPORT_HEAVY_MODULES = (
    "import json, sys\n"
    "{body}\n"
    f"print(json.dumps([m for m in {HEAVY_CLIENTS + ('sqlalchemy',)!r} if m in sys.modules]))\n"
)


def _run_python(body: str, *, stdin: str = "") -> tuple[subprocess.CompletedProcess, list[str]]:
    environment = {
        **os.environ,
        "PYTHONPATH": str(APP_ROOT),
        "OPENAI_API_KEY": "test-key-never-log",
        "SEC_USER_AGENT": "Test Runner test@example.com",
        "DATABASE_URL": "postgresql+psycopg://user:password@127.0.0.1:1/sec_rag",
        "QDRANT_URL": "http://127.0.0.1:1",
        "VOYAGE_API_KEY": "test-key-never-log",
    }
    environment["SEC_RAG_CONFIG"] = str(APP_ROOT / "config" / "on_demand.v1.json")
    result = subprocess.run(
        [sys.executable, "-c", _REPORT_HEAVY_MODULES.replace("{body}", body)],
        input=stdin, capture_output=True, text=True, env=environment, cwd=APP_ROOT, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return result, json.loads(result.stdout.splitlines()[-1])


def test_cli_entry_point_imports_no_client_libraries():
    _, loaded = _run_python(
        "from sec_rag.pipeline.transports import cli_main\n"
        "import io\n"
        "cli_main(['facts','search','--output','json','--request-json','-'],"
        " stdin=io.StringIO('[]'), stdout=io.StringIO())\n"
    )

    assert loaded == []


_FACTS_COMMAND_SCRIPT = """
import asyncio, os, time
from sec_rag.pipeline.application import RequestContext
from sec_rag.pipeline.runtime import create_application

class Facts:
    def search(self, request, timeout):
        return {"status": "no_match", "facts": []}

application = create_application(os.environ["SEC_RAG_CONFIG"])
application.facts = Facts()
application.facts_loader.holds_facts = lambda cik, **options: True  # no database here

async def run():
    await application.index.initialize(vector_size=application.embedder.dimensions)
    context = RequestContext("test-caller", "cli", time.time() + 30)
    request = {"company": "320193", "period": "FY2024", "concept": "Revenues"}
    print(json.dumps(await application.execute("facts search", request, context)))

asyncio.run(run())
"""


def test_command_without_vector_store_or_embedder_does_not_import_their_clients():
    result, loaded = _run_python(_FACTS_COMMAND_SCRIPT)

    response = json.loads(result.stdout.splitlines()[0])
    assert response["status"] == "no_match"
    assert not set(loaded) & set(HEAVY_CLIENTS)


def _chunk(start: int) -> ChunkRecord:
    text = f"text {start}"
    return ChunkRecord(
        generation="generation-a", accession="0000000001-25-000001", start=start,
        end=start + len(text), label="Item 1", text=text, vector=(1.0, 0.0),
        cik="0000000001", form="10-K", year=2025,
    )


def test_deferred_chunk_index_satisfies_the_chunk_index_contract():
    chunk_index_contract(lambda: DeferredChunkIndex(InMemoryChunkIndex))


async def test_deferred_chunk_index_builds_and_initializes_its_backend_on_first_use():
    built: list[InMemoryChunkIndex] = []

    def factory() -> InMemoryChunkIndex:
        built.append(InMemoryChunkIndex())
        return built[0]

    index = DeferredChunkIndex(factory)
    await index.initialize(vector_size=2)
    await index.close()
    assert built == []

    await index.write([_chunk(0)])

    assert len(built) == 1
    assert await built[0].count("generation-a") == 1
    hits = await index.search((1.0, 0.0), filters=ChunkFilters(), limit=1)
    assert [hit.chunk.start for hit in hits] == [0]


async def test_deferred_chunk_index_asks_what_the_store_holds_without_initializing_it():
    """Initializing creates a missing collection, which a question about lost data must not do."""
    initialized: list[int] = []

    class Backend(InMemoryChunkIndex):
        async def initialize(self, *, vector_size: int) -> None:
            initialized.append(vector_size)
            await super().initialize(vector_size=vector_size)

    index = DeferredChunkIndex(Backend)
    await index.initialize(vector_size=2)

    assert not await index.holds("generation-a", expected_count=1)
    assert initialized == []

    await index.write([_chunk(0)])
    assert initialized == [2]
    assert await index.holds("generation-a", expected_count=1)


async def test_deferred_chunk_index_rejects_a_different_vector_size():
    index = DeferredChunkIndex(InMemoryChunkIndex)
    await index.initialize(vector_size=2)

    with pytest.raises(ValueError):
        await index.initialize(vector_size=3)
