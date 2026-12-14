"""Long-running service loop for the leased pipeline worker."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import uuid

_IDLE_POLL_SECONDS = 1.0
_FAILURE_BACKOFF_INITIAL_SECONDS = 1.0
_FAILURE_BACKOFF_MAX_SECONDS = 60.0
_FAILURE_BACKOFF_FACTOR = 2.0


async def _wait_or_stop(stop: asyncio.Event, seconds: float) -> None:
    """Sleep for the given time, returning early when the stop event is set."""
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(stop.wait(), timeout=seconds)


async def run_worker(pipeline, stop: asyncio.Event, *, worker_id: str | None = None) -> None:
    """Claim and process work until stopped; cancellation releases an active lease."""
    worker_id = worker_id or f"worker:{uuid.uuid4()}"
    backoff = _FAILURE_BACKOFF_INITIAL_SECONDS
    while not stop.is_set():
        operation = asyncio.create_task(pipeline.run_once(worker_id))
        stopping = asyncio.create_task(stop.wait())
        try:
            done, _ = await asyncio.wait(
                (operation, stopping), return_when=asyncio.FIRST_COMPLETED
            )
            if stopping in done:
                operation.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await operation
                return
            stopping.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stopping
            failed = False
            try:
                job = operation.result()
            except asyncio.CancelledError:
                raise
            except Exception:
                # Pipeline.run_once records the failed job. Keep the service available
                # for later jobs, but retain a diagnostic for the operator.
                logging.exception("Pipeline worker failed while processing a job")
                job = True
                failed = True
        finally:
            for task in (operation, stopping):
                if not task.done():
                    task.cancel()
            await asyncio.gather(operation, stopping, return_exceptions=True)
        if failed:
            # A persistent fault (for example a database outage) must not become a
            # busy loop: wait with a growing, bounded delay that shutdown can cut short.
            await _wait_or_stop(stop, backoff)
            backoff = min(backoff * _FAILURE_BACKOFF_FACTOR, _FAILURE_BACKOFF_MAX_SECONDS)
            continue
        backoff = _FAILURE_BACKOFF_INITIAL_SECONDS
        if job is None:
            await _wait_or_stop(stop, _IDLE_POLL_SECONDS)


async def _serve() -> None:
    import os

    from sec_rag.pipeline.runtime import create_application
    from sec_rag.pipeline.service_runtime import close_runtime_resources

    application = create_application(os.environ.get("SEC_RAG_CONFIG"))
    pipeline = application.pipeline
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop.set)
    await run_worker(pipeline, stop)
    await close_runtime_resources(application._runtime_resources)


def main() -> None:
    from sec_rag.pipeline.service_runtime import run_service
    from sec_rag.pipeline.stage_events import configure_stage_event_logging

    configure_stage_event_logging()
    run_service(_serve())
