"""The events of a Codex turn in the normalized trace, from its three sources.

The event stream of ``codex exec --json`` gives the agent's messages and the end of the turn,
the hooks give the tool calls, and the telemetry adds Codex's own observation of a skill use.

Codex has no skill tool: its agent reads a skill with a shell command. A tool call counts as
the use of the skill under test when its output holds a line of the skill's files, compared
exactly, or when Codex reports the invocation of the skill. Neither looks at what a command or
a message says.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from sec_rag.agent_eval.agents.codex import telemetry
from sec_rag.agent_eval.agents.codex.hook_script import AFTER_TOOL, BEFORE_TOOL
from sec_rag.agent_eval.agents.codex.hooks import PATCH_TOOL, SHELL_TOOL, WEB_TOOL, HookRecord
from sec_rag.agent_eval.agents.codex.process import OutputLine
from sec_rag.agent_eval.agents.session_types import HarnessFault
from sec_rag.agent_eval.trace import AssistantMessage, Event, ToolCall, ToolKind

# A shorter line of a skill file could appear in unrelated output.
_SHORTEST_SKILL_LINE = 40
_QUESTION_TOOL = "request_user_input_async"
# The item types of the event stream under which the trace names calls that hooks did not see.
_SEARCH_ITEM = "web_search"
_COMMAND_ITEM = "command_execution"
_PATCH_ITEM = "file_change"
# The lines of Codex's patch format that name the files a patch writes.
_PATCH_PATH_PREFIXES = (
    "*** Add File: ", "*** Update File: ", "*** Delete File: ", "*** Move to: ",
)


def skill_lines(skill_directory: Path, other_directories: Sequence[Path] = ()) -> frozenset[str]:
    """The lines by which an output is recognized as holding text of the skill.

    From every Markdown file of the skill, without the frontmatter (the agent is shown the
    description anyway): stripped lines in ASCII (Windows PowerShell mis-decodes the rest) of
    some length, which no file of the other skills has.
    """
    own = _lines_of(skill_directory)
    for directory in other_directories:
        own -= _lines_of(directory)
    return frozenset(own)


def _lines_of(directory: Path) -> set[str]:
    found: set[str] = set()
    for path in directory.rglob("*.md"):
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        if lines and lines[0] == "---" and "---" in lines[1:]:
            lines = lines[lines.index("---", 1) + 1 :]
        found |= {
            line.strip()
            for line in lines
            if len(line.strip()) >= _SHORTEST_SKILL_LINE and line.strip().isascii()
        }
    return found


@dataclass(frozen=True)
class ObservedSkill:
    name: str  # as Codex lists it
    lines: frozenset[str]

    def appears_in(self, output: Any) -> bool:
        return any(line in text for text in _strings(output) for line in self.lines)


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for entry in value.values():
            yield from _strings(entry)
    elif isinstance(value, list):
        for entry in value:
            yield from _strings(entry)


@dataclass
class TurnStream:
    """The event stream of one ``codex exec`` process, read line by line."""

    thread_id: str | None = None
    completed: bool = False
    failed: bool = False
    # Codex reported an error, such as a lost connection, and nothing has come after it.
    retrying: bool = False
    messages: list[AssistantMessage] = field(default_factory=list)
    # The latest state of each item, and for searches the time at which each first appeared.
    commands: dict[str, dict[str, Any]] = field(default_factory=dict)
    patches: dict[str, dict[str, Any]] = field(default_factory=dict)
    searches: dict[str, tuple[datetime, dict[str, Any]]] = field(default_factory=dict)

    def add(self, line: OutputLine) -> None:
        if not line.text.strip():
            return
        try:
            self._add(json.loads(line.text), line.time)
        except (ValueError, KeyError, TypeError, AttributeError):
            raise HarnessFault("codex exec wrote a line in an unknown form") from None

    def _add(self, event: dict[str, Any], time: datetime) -> None:
        kind = event["type"]
        self.retrying = kind == "error"
        if kind == "thread.started":
            self.thread_id = str(event["thread_id"])
        elif kind == "turn.completed":
            self.completed = True
        elif kind == "turn.failed":
            self.failed = True
        elif kind in ("item.started", "item.updated", "item.completed"):
            item = event["item"]
            # Other item types, among them notices of the type "error", carry no event.
            if item["type"] == "agent_message" and kind == "item.completed":
                self.messages.append(AssistantMessage(text=item["text"], time=time))
            elif item["type"] == _COMMAND_ITEM:
                self.commands[item["id"]] = item
            elif item["type"] == _PATCH_ITEM:
                self.patches[item["id"]] = item
            elif item["type"] == _SEARCH_ITEM:
                first = self.searches.get(item["id"], (time, item))[0]
                self.searches[item["id"]] = (first, item)


def unseen_by_hooks(stream: TurnStream, records: Sequence[HookRecord]) -> str | None:
    """What the stream shows beyond the calls the hooks recorded, or None.

    Codex ignores a failing hook, so such a surplus means the hooks did not run.
    """
    allowed = [r.tool for r in records if r.event == BEFORE_TOOL and not r.denied]
    if len(stream.commands) > allowed.count(SHELL_TOOL):
        return "a shell command ran without a hook record"
    if len(stream.patches) > allowed.count(PATCH_TOOL):
        return "a file change happened without a hook record"
    return None


def hosted_searches(stream: TurnStream, records: Sequence[HookRecord]) -> list[ToolCall]:
    """The web searches of the model service, which no hook sees and nothing can deny."""
    hooked = {record.tool_use_id for record in records}
    calls = []
    for identifier, (time, item) in stream.searches.items():
        if identifier in hooked:
            continue
        action = item.get("action") or {}
        calls.append(
            ToolCall(
                kind="web_fetch" if action.get("type") == "open_page" else "web_search",
                name=_SEARCH_ITEM,
                input={"query": item.get("query"), "action": action},
                allowed=True,
                time=time,
            )
        )
    return calls


def turn_events(
    stream: TurnStream,
    records: Sequence[HookRecord],
    reports: Sequence[Mapping[str, Any]],
    skill: ObservedSkill,
    *,
    use_counts: bool,
) -> tuple[Event, ...]:
    """Messages and tool calls of a turn in the order of their times.

    ``reports`` are the telemetry events of the turn. Without ``use_counts`` no call is marked
    as a use of the skill.
    """
    calls = [record for record in records if record.event == BEFORE_TOOL]
    marked: set[str | None] = set()
    unattributed: list[ToolCall] = []
    if use_counts:
        allowed = {record.tool_use_id for record in calls if not record.denied}
        marked = {
            record.tool_use_id
            for record in records
            if record.event == AFTER_TOOL
            and record.tool_use_id in allowed
            and skill.appears_in(record.tool_response)
        }
        if not marked:
            unattributed = _uses_in_stream(stream, records, skill)
        if not marked and not unattributed:
            marked, unattributed = _reported_uses(reports, calls, skill)
    events: list[Event] = list(stream.messages)
    events += [_tool_call(record, skill.name if record.tool_use_id in marked else None)
               for record in calls]
    events += hosted_searches(stream, records)
    events += unattributed
    return tuple(sorted(events, key=lambda event: event.time))


def _uses_in_stream(
    stream: TurnStream, records: Sequence[HookRecord], skill: ObservedSkill
) -> list[ToolCall]:
    """A use seen only in the output of a stream item, which names no hooked call."""
    ended = max((record.time for record in records), default=None)
    uses = []
    for item in stream.commands.values():
        if ended is not None and skill.appears_in(item.get("aggregated_output")):
            uses.append(
                ToolCall(
                    kind="skill_use", name=_COMMAND_ITEM, skill=skill.name,
                    input={"command": item.get("command")}, allowed=True, time=ended,
                )
            )
    return uses


def read_of_skill_failed(
    stream: TurnStream,
    records: Sequence[HookRecord],
    reports: Sequence[Mapping[str, Any]],
    skill: ObservedSkill,
) -> bool:
    """Whether Codex reports a use of the skill, a command failed and no output shows its text."""
    shown = any(
        skill.appears_in(record.tool_response) for record in records if record.event == AFTER_TOOL
    ) or any(skill.appears_in(item.get("aggregated_output")) for item in stream.commands.values())
    failed = any(item.get("exit_code") not in (None, 0) for item in stream.commands.values())
    return failed and not shown and bool(_invocation_reports(reports, skill.name))


def _invocation_reports(
    reports: Sequence[Mapping[str, Any]], skill_name: str
) -> list[Mapping[str, Any]]:
    return [
        report
        for report in reports
        if report["event.name"] == telemetry.SKILL_INVOCATION
        and report.get("skill.name") == skill_name
    ]


def _reported_uses(
    reports: Sequence[Mapping[str, Any]], calls: Sequence[HookRecord], skill: ObservedSkill
) -> tuple[set[str | None], list[ToolCall]]:
    """The calls that Codex's reports of an invocation belong to.

    A report names no call. Codex sends it before it decides on the call and runs it, so the
    call of the next decision or result is the one. Without such a call the report itself
    becomes the event.
    """
    shell = {record.tool_use_id for record in calls if record.tool == SHELL_TOOL
             and not record.denied}
    following = sorted(
        (_time_of(report), str(report.get("call_id")))
        for report in reports
        if report["event.name"] in (telemetry.TOOL_DECISION, telemetry.TOOL_RESULT)
        and report.get("call_id") in shell
    )
    marked: set[str | None] = set()
    unattributed: list[ToolCall] = []
    for report in _invocation_reports(reports, skill.name):
        at = _time_of(report)
        call = next((identifier for time, identifier in following if time >= at), None)
        if call is not None:
            marked.add(call)
        else:
            unattributed.append(
                ToolCall(
                    kind="skill_use", name=telemetry.SKILL_INVOCATION, skill=skill.name,
                    input={"skill.invocation_type": report.get("skill.invocation_type")},
                    allowed=True, time=at,
                )
            )
    return marked, unattributed


def _time_of(report: Mapping[str, Any]) -> datetime:
    try:
        return datetime.fromisoformat(report["event.timestamp"])
    except (KeyError, TypeError, ValueError):
        raise HarnessFault("a telemetry event of Codex has no usable time") from None


def _tool_call(record: HookRecord, skill: str | None) -> ToolCall:
    tool = record.tool or ""
    tool_input = record.tool_input
    paths: tuple[str, ...] = ()
    kind: ToolKind = "other"
    if skill is not None:
        kind = "skill_use"
    elif tool == SHELL_TOOL:
        kind = "shell"
    elif tool == PATCH_TOOL:
        kind = "file_write"
        paths = _patch_paths(tool_input)
    elif tool == WEB_TOOL:
        opens = isinstance(tool_input, Mapping) and "open" in tool_input
        kind = "web_fetch" if opens else "web_search"
    elif tool == _QUESTION_TOOL:
        kind = "ask_user"
    return ToolCall(
        kind=kind, name=tool, skill=skill, paths=paths, input=tool_input,
        allowed=not record.denied, time=record.time,
    )


def _patch_paths(tool_input: Any) -> tuple[str, ...]:
    patch = tool_input.get("command") if isinstance(tool_input, Mapping) else None
    if not isinstance(patch, str):
        return ()
    return tuple(
        line[len(prefix):]
        for line in patch.splitlines()
        for prefix in _PATCH_PATH_PREFIXES
        if line.startswith(prefix)
    )
