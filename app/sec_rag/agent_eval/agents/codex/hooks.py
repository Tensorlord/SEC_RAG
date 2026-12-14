"""The tool calls of a Codex session, observed and controlled through Codex hooks.

The event stream of ``codex exec`` does not show a denied call and does not show the web tools
as calls; hooks see every tool call with its input, before it runs and after it has run.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sec_rag.agent_eval.agents.codex import hook_script

# In the session's Codex home, so that it is removed with the session. The agent can see the
# path, so the name does not say what the session is for.
HOOKS_DIRECTORY = "tool-hooks"
# The tool names under which Codex reports to hooks.
SHELL_TOOL = "Bash"
PATCH_TOOL = "apply_patch"
WEB_TOOL = "webrun"
SESSION_START = "SessionStart"
_EVENTS = (SESSION_START, hook_script.BEFORE_TOOL, hook_script.AFTER_TOOL)
_SCRIPT_FILE = "hook.py"
_HOOK_TIMEOUT_SECONDS = 30


@dataclass(frozen=True)
class HookRecord:
    event: str
    tool: str | None
    tool_input: Any
    tool_use_id: str | None
    tool_response: Any
    denied: bool
    time: datetime


class HookLog:
    """The hooks of one session: their program, their policy and what they recorded."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._read: set[str] = set()

    @classmethod
    def install(cls, codex_home: Path, *, stop_at_first_action: bool) -> HookLog:
        """Write the hook program and its policy into the session's Codex home.

        With ``stop_at_first_action`` only shell calls run, and only those that start before the
        first of them has ended. Otherwise every call runs except the web tool.
        """
        directory = codex_home / HOOKS_DIRECTORY
        # The default mode: a directory with an access list of its own would be unreadable in
        # Codex's read-only sandbox.
        os.mkdir(directory)
        os.mkdir(directory / hook_script.RECORDS_DIRECTORY)
        shutil.copyfile(hook_script.__file__, directory / _SCRIPT_FILE)
        policy = {
            "denied_tools": [] if stop_at_first_action else [WEB_TOOL],
            "until_first_call_ends": SHELL_TOOL if stop_at_first_action else None,
        }
        (directory / hook_script.POLICY_FILE).write_text(json.dumps(policy), encoding="utf-8")
        return cls(directory)

    def options(self) -> list[str]:
        """The command-line options that make Codex run the hook program."""
        # Codex runs a hook command through PowerShell: the call operator is needed for a
        # quoted path, and a single-quoted string takes the path as it is.
        command = (
            f"& {_powershell_string(Path(sys.executable).as_posix())} -I "
            f"{_powershell_string((self.directory / _SCRIPT_FILE).as_posix())}"
        )
        hook = (
            f'{{type="command", command={json.dumps(command, ensure_ascii=False)}, '
            f"timeout={_HOOK_TIMEOUT_SECONDS}}}"
        )
        options = []
        for event in _EVENTS:
            options += ["-c", f"hooks.{event}=[{{hooks=[{hook}]}}]"]
        return options

    def new_records(self) -> list[HookRecord]:
        """The records written since the previous call, in the order of their times."""
        found = []
        for name, record in hook_script.read_records(self.directory, frozenset(self._read)):
            self._read.add(name)
            found.append(
                HookRecord(
                    event=record["hook_event_name"],
                    tool=record.get("tool_name"),
                    tool_input=record.get("tool_input"),
                    tool_use_id=record.get("tool_use_id"),
                    tool_response=record.get("tool_response"),
                    denied=record["_denied"],
                    time=datetime.fromtimestamp(record["_t"], UTC),
                )
            )
        return sorted(found, key=lambda record: record.time)


def _powershell_string(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"
