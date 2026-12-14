"""Load a company's XBRL facts into the facts store when it holds none for the company."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from functools import partial

from sec_rag.facts.query import company_cik

logger = logging.getLogger(__name__)


class MissingFactsLoader:
    """One load per company at a time, shared by every search that waits for it.

    ``database_url()`` names the facts database. ``load(cik, database_url=...)`` is an async
    callable that stores the company's facts. A load belongs to the loader, not to the search
    that started it: a search that is cancelled leaves it running for the next one.
    """

    def __init__(self, *, database_url: Callable[[], str], load: Callable[..., Awaitable[None]],
                 holds_facts: Callable[..., bool] | None = None):
        if holds_facts is None:
            from sec_rag.index.facts_store import holds_facts
        self.database_url, self.load, self.holds_facts = database_url, load, holds_facts
        self._loads: dict[str, asyncio.Task] = {}

    async def load_missing(self, company: str, timeout_seconds: float) -> None:
        """Return once the store holds the facts of ``company`` that can be loaded.

        A company that no CIK is known for loads nothing, as does one the store already
        holds facts of. A failed load raises.
        """
        cik = company_cik(company)
        if cik is None:
            return
        database_url = self.database_url()
        if await asyncio.to_thread(self.holds_facts, cik, database_url=database_url,
                                   operation_timeout_seconds=timeout_seconds):
            return
        task = self._loads.get(cik)
        if task is None:
            task = self._loads[cik] = asyncio.create_task(
                self.load(cik, database_url=database_url))
            task.add_done_callback(partial(self._finished, cik))
        # The shield keeps a cancelled search from cancelling the load the others wait for.
        await asyncio.shield(task)

    def _finished(self, cik: str, task: asyncio.Task) -> None:
        del self._loads[cik]
        # Logged here because every search that waited for the load may have timed out.
        if not task.cancelled() and task.exception() is not None:
            logger.warning("Loading the facts of CIK %s failed", cik, exc_info=task.exception())
