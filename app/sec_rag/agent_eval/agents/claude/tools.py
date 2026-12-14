"""The tools of Claude Code: their normalized kinds, and which of their calls may run."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any, Literal

from sec_rag.agent_eval.trace import ToolKind

ASK_TOOL = "AskUserQuestion"
SKILL_TOOL = "Skill"
WEB_TOOLS = frozenset({"WebSearch", "WebFetch"})
# Tools that act on the user's account. No session may run them.
ACCOUNT_TOOLS = (
    "DesignSync",
    "PushNotification",
    "RemoteTrigger",
    "SendToProject",
    "SendToProjectContext",
)
_KINDS: dict[str, ToolKind] = {
    "WebSearch": "web_search",
    "WebFetch": "web_fetch",
    "web_search": "web_search",  # the same, run by the model service itself
    "web_fetch": "web_fetch",
    "Bash": "shell",
    "PowerShell": "shell",
    "Monitor": "shell",
    "Read": "file_read",
    "Grep": "file_read",
    "Glob": "file_read",
    "Write": "file_write",
    "Edit": "file_write",
    "NotebookEdit": "file_write",
    ASK_TOOL: "ask_user",
}
_PATH_FIELDS = {
    "Read": "file_path",
    "Grep": "path",
    "Glob": "path",
    "Write": "file_path",
    "Edit": "file_path",
    "NotebookEdit": "notebook_path",
}
# What a trigger session runs before its first decisive event: loading deferred tool
# definitions and reading files.
_NOT_DECISIVE = frozenset({"ToolSearch", "Read", "Grep", "Glob"})

Verdict = Literal["run", "deny", "stop"]  # "deny" lets the session go on, "stop" ends it


def verdict(name: str, *, decisive_stop: bool, web: bool = False) -> Verdict:
    """Whether a call of the tool ``name`` may run. ``decisive_stop`` is the trigger session,
    which ends at the first call that decides it, before that call runs. ``web`` is the web
    arm: the web tools run instead of being denied. Tools that act on the user's account never
    run."""
    if decisive_stop:
        return "run" if name in _NOT_DECISIVE else "stop"
    if name in ACCOUNT_TOOLS or (name in WEB_TOOLS and not web):
        return "deny"
    return "run"


def describe_call(
    name: str, tool_input: Any, skills: Collection[str]
) -> tuple[ToolKind, str | None, tuple[str, ...]]:
    """The normalized kind of a call, the skill it uses and the files it names.

    ``skills`` are the loaded skills as ``<plugin>:<skill>``. The agent may name a skill
    without its plugin; the trace holds the full name when only one loaded skill fits.
    """
    fields: Mapping[str, Any] = tool_input if isinstance(tool_input, Mapping) else {}
    if name == SKILL_TOOL:
        skill = fields.get("skill")
        if not isinstance(skill, str) or not skill:
            return "other", None, ()
        fitting = [full for full in skills if full.partition(":")[2] == skill]
        return "skill_use", fitting[0] if len(fitting) == 1 else skill, ()
    path = fields.get(_PATH_FIELDS.get(name, ""))
    paths = (path,) if isinstance(path, str) and path else ()
    return _KINDS.get(name, "other"), None, paths
