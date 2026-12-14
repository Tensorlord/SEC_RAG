"""Event-loop selection and resource cleanup shared by the service entry points."""

from __future__ import annotations

import asyncio
import inspect
import logging
import sys
from collections.abc import Awaitable, Callable
from typing import Any

_CLOSE_METHODS = ("aclose", "close", "dispose")


def loop_factory_for(platform: str) -> Callable[[], asyncio.AbstractEventLoop] | None:
    """Return the loop factory a service needs on a platform; None keeps the default.

    The async database and HTTP stack requires the selector loop on Windows, where the
    default loop is the proactor loop.
    """
    if platform == "win32":
        return asyncio.SelectorEventLoop
    return None


def run_service(awaitable: Awaitable[Any]) -> Any:
    """Run a service coroutine to completion on the platform's suitable event loop."""
    with asyncio.Runner(loop_factory=loop_factory_for(sys.platform)) as runner:
        return runner.run(awaitable)


async def close_runtime_resources(resources: tuple[Any, ...]) -> None:
    """Close every resource with its own close method, last created first.

    A failure to close one resource is logged and does not skip the remaining ones.
    """
    for resource in reversed(resources):
        method = next(
            (getattr(resource, name) for name in _CLOSE_METHODS if hasattr(resource, name)), None
        )
        if method is None:
            continue
        try:
            result = method()
            if inspect.isawaitable(result):
                await result
        except Exception:
            logging.exception("Failed to close a runtime resource")
