"""Config-driven stop points for restart evidence, via the runner's boundary hook.

Inactive unless the CLI is given both ``--fault-profile`` and ``--fault``. A fault
stops the process the n-th time a named boundary fires for one accession:
``exit`` ends it at once with ``os._exit`` (a crash that skips cleanup); ``hold``
publishes its marker and waits to be killed externally (for example
``TerminateProcess``), exiting on its own only after a bounded timeout. Each fault
fires once: its marker file survives the stop, so a later launch passes through.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from sec_rag.bulk.runner import BOUNDARIES, atomic_write

ACTIONS = ("exit", "hold")


def _positive(value, name, *, minimum=1):
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def load_fault_profile(path: str | Path) -> dict:
    profile = json.loads(Path(path).read_text(encoding="utf-8"))
    if profile.get("schema_version") != 1:
        raise ValueError("unsupported fault profile schema")
    directory = profile.get("marker_directory")
    if (not isinstance(directory, str) or not directory
            or Path(directory).name != directory or directory in (".", "..")):
        raise ValueError("marker_directory must be a plain directory name inside the run root")
    for key in ("hold_poll_seconds", "hold_timeout_seconds"):
        if not isinstance(profile.get(key), (int, float)) or isinstance(profile[key], bool) or profile[key] <= 0:
            raise ValueError(f"{key} must be a positive number")
    names = set()
    for fault in profile.get("faults", []):
        if fault["name"] in names:
            raise ValueError(f"duplicate fault name: {fault['name']}")
        names.add(fault["name"])
        if fault["boundary"] not in BOUNDARIES:
            raise ValueError(f"unknown boundary: {fault['boundary']}")
        if fault["action"] not in ACTIONS:
            raise ValueError(f"unknown action: {fault['action']}")
        _positive(fault["occurrence"], "occurrence")
        _positive(fault["accession_ordinal"], "accession_ordinal", minimum=0)
        _positive(fault["exit_code"], "exit_code")
    return profile


def build_fault_boundary(profile, name, accessions, root, *, exit_process=os._exit,
                         sleep=time.sleep, monotonic=time.monotonic, wall=time.time,
                         pid=os.getpid):
    """Return a ``boundary(name, accession)`` hook for ``BulkRunner``.

    ``accessions`` is the sorted manifest accession list that resolves each
    fault's ``accession_ordinal`` (the runner visits accessions in sorted order).
    """
    fault = next((item for item in profile["faults"] if item["name"] == name), None)
    if fault is None:
        raise ValueError(f"unknown fault: {name}")
    if fault["accession_ordinal"] >= len(accessions):
        raise ValueError("accession_ordinal is outside the manifest")
    target = accessions[fault["accession_ordinal"]]
    marker = Path(root) / profile["marker_directory"] / f"{name}.json"
    seen = {"count": 0}

    def hook(boundary, accession):
        if marker.exists() or boundary != fault["boundary"] or accession != target:
            return
        seen["count"] += 1
        if seen["count"] != fault["occurrence"]:
            return
        atomic_write(marker, json.dumps({
            "schema_version": 1, "fault": name, "boundary": boundary, "accession": accession,
            "occurrence": fault["occurrence"], "action": fault["action"], "pid": pid(),
            "wall_time": wall(),
        }, sort_keys=True).encode())
        if fault["action"] == "hold":
            started = monotonic()
            while monotonic() - started < profile["hold_timeout_seconds"]:
                sleep(profile["hold_poll_seconds"])
        exit_process(fault["exit_code"])

    return hook
