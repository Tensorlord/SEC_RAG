"""The hook program of a Codex session, which Codex runs for each of its hook events.

A copy of this file lies in the session's hook directory, next to the policy it applies and the
directory of its records. It uses the standard library only. Codex ignores a hook that fails,
so whoever reads the records must check that none is missing.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path

POLICY_FILE = "policy.json"
RECORDS_DIRECTORY = "records"
BEFORE_TOOL = "PreToolUse"
AFTER_TOOL = "PostToolUse"
_DENIAL = {
    "hookSpecificOutput": {
        "hookEventName": BEFORE_TOOL,
        "permissionDecision": "deny",
        "permissionDecisionReason": "This action is not available in this session.",
    }
}


def handle(directory: Path, event: dict, now: float) -> dict | None:
    """Record one hook event; the answer is a denial for a tool call the policy forbids."""
    before_tool = event.get("hook_event_name") == BEFORE_TOOL
    try:
        denied = before_tool and _denied(directory, event.get("tool_name"))
        _write(directory / RECORDS_DIRECTORY, {**event, "_t": now, "_denied": denied})
    except Exception:
        # A call that cannot be judged or recorded does not run.
        denied = before_tool
    return _DENIAL if denied else None


def read_records(directory: Path, skip: frozenset[str] = frozenset()) -> list[tuple[str, dict]]:
    """The records of the hook directory as (file name, event), without the names in ``skip``."""
    found = []
    for path in sorted((directory / RECORDS_DIRECTORY).glob("*.json")):
        if path.name not in skip:
            found.append((path.name, json.loads(path.read_text(encoding="utf-8"))))
    return found


def _denied(directory: Path, tool: object) -> bool:
    policy = json.loads((directory / POLICY_FILE).read_text(encoding="utf-8"))
    if tool in policy["denied_tools"]:
        return True
    only = policy["until_first_call_ends"]
    if only is None:
        return False
    # Only calls of the tool ``only``, and none after a call has ended or has been denied.
    if tool != only:
        return True
    return any(
        record["_denied"] or record.get("hook_event_name") == AFTER_TOOL
        for _, record in read_records(directory)
    )


def _write(records: Path, record: dict) -> None:
    # One file per event: hooks of parallel calls run at the same time.
    name = f"{time.time_ns():020d}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    part = records / f"{name}.part"
    part.write_text(json.dumps(record), encoding="utf-8")
    os.replace(part, records / f"{name}.json")


def main() -> None:
    event = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    answer = handle(Path(__file__).resolve().parent, event, time.time())
    if answer is not None:
        print(json.dumps(answer))


if __name__ == "__main__":
    main()
