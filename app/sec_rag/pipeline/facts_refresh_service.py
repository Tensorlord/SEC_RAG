"""Entry points that load XBRL facts through the configured pipeline runtime.

``main`` is the entry point of the daily refresh (``sec-rag-facts-refresh``); ``load_companies`` loads the facts
of named companies, which the refresh does not track yet.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import Any


async def run_refresh(http: Any, **kwargs) -> dict[str, int]:
    """Execute one scheduled refresh through the shared SEC HTTP client."""
    from sec_rag.pipeline.facts_refresh import refresh_facts_from_sec

    return await refresh_facts_from_sec(http, **kwargs)


async def run_load(http: Any, ciks: Sequence[str], **kwargs) -> dict[str, int]:
    """Load the facts of the named companies through the shared SEC HTTP client."""
    from sec_rag.pipeline.facts_refresh import load_company_facts_from_sec

    return await load_company_facts_from_sec(http, ciks, **kwargs)


async def _with_runtime(
    operation: Callable[[Any, str], Awaitable[dict[str, int]]],
) -> dict[str, int]:
    """Run ``operation`` with the SEC client and the database URL, then close them.

    Only SEC access is composed: loading facts reads no provider key and no vector store,
    so the refresh starts without them.
    """
    import os

    from sec_rag.pipeline.runtime import create_sec_access
    from sec_rag.pipeline.service_runtime import close_runtime_resources

    access = create_sec_access(os.environ.get("SEC_RAG_CONFIG"))
    try:
        return await operation(access.http, access.database_url)
    finally:
        await close_runtime_resources(access.resources)


async def _run() -> None:
    await _with_runtime(lambda http, url: run_refresh(http, database_url=url))


def main() -> None:
    from sec_rag.pipeline.service_runtime import run_service

    run_service(_run())


def load_companies(ciks: Sequence[str]) -> None:
    """Load the facts of the companies with these CIKs.

    Prints one JSON object: the number of new or changed fact rows by ten-digit CIK.
    """
    import json

    from sec_rag.pipeline.service_runtime import run_service

    loaded = run_service(
        _with_runtime(lambda http, url: run_load(http, ciks, database_url=url))
    )
    print(json.dumps(loaded))
