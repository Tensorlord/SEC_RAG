"""The lock that allows one evaluation run at a time per report root."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sec_rag.bulk.runner import exclusive_writer
from sec_rag.errors import ConfigurationError


class RunLockError(ConfigurationError):
    """The run lock under the report root cannot be taken."""


@contextmanager
def run_lock(report_root: Path) -> Iterator[None]:
    """Hold the lock that allows one evaluation run at a time per report root."""
    held = False
    try:
        with exclusive_writer(report_root):
            held = True
            yield
    except OSError:
        if held:
            raise
        raise RunLockError(
            f"cannot take the run lock under {report_root}: another evaluation run holds it, "
            "or the report root cannot be written"
        ) from None
