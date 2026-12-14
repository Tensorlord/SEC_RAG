"""The turns of a session, built from what the agent and the user do, as they happen."""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from sec_rag.agent_eval.agents.claude.tools import describe_call
from sec_rag.agent_eval.trace import (
    AssistantMessage,
    TokenUsage,
    ToolCall,
    Turn,
    TurnEndKind,
    UserMessage,
    UserMessageSource,
)


@dataclass
class _Turn:
    user: UserMessage
    events: list[ToolCall | AssistantMessage] = field(default_factory=list)
    end: TurnEndKind | None = None
    usage: TokenUsage | None = None
    cost_estimate_usd: float | None = None


class Transcript:
    """Events go to the latest turn. A tool call is known by the model's id of it, so that
    the same call, seen in a message and again when it asks to run, is recorded once."""

    def __init__(self, skills: Collection[str], clock: Callable[[], datetime]):
        self._skills = skills
        self._clock = clock
        self._turns: list[_Turn] = []
        self._calls: dict[str, tuple[_Turn, int]] = {}

    def start_turn(self, source: UserMessageSource, text: str) -> None:
        self._turns.append(_Turn(UserMessage(source=source, text=text)))

    def add_text(self, text: str) -> None:
        self._turns[-1].events.append(AssistantMessage(text=text, time=self._clock()))

    def add_call(self, call_id: str, name: str, tool_input: Any) -> None:
        if call_id in self._calls:
            return
        kind, skill, paths = describe_call(name, tool_input, self._skills)
        turn = self._turns[-1]
        turn.events.append(
            ToolCall(
                kind=kind,
                name=name,
                skill=skill,
                paths=paths,
                input=tool_input,
                allowed=True,
                time=self._clock(),
            )
        )
        self._calls[call_id] = (turn, len(turn.events) - 1)

    def deny(self, call_id: str) -> None:
        turn, position = self._calls[call_id]
        turn.events[position] = turn.events[position].model_copy(update={"allowed": False})

    def end_turn(self, end: TurnEndKind | None) -> None:
        self._turns[-1].end = end

    def record_usage(self, usage: TokenUsage | None, cost_estimate_usd: float | None) -> None:
        """The usage the agent reports for what it did since the last report. It adds to the
        latest turn, which several reports can cover; a turn that an ``ask_user`` call ended
        before a report has none."""
        turn = self._turns[-1]
        if usage is not None:
            turn.usage = usage if turn.usage is None else _added_usage(turn.usage, usage)
        turn.cost_estimate_usd = _added(turn.cost_estimate_usd, cost_estimate_usd)

    @property
    def turns(self) -> tuple[Turn, ...]:
        return tuple(
            Turn(
                user=turn.user,
                events=tuple(turn.events),
                end=turn.end,
                usage=turn.usage,
                cost_estimate_usd=turn.cost_estimate_usd,
            )
            for turn in self._turns
        )


def _added_usage(first: TokenUsage, second: TokenUsage) -> TokenUsage:
    return TokenUsage(
        **{
            name: _added(getattr(first, name), getattr(second, name))
            for name in TokenUsage.model_fields
        }
    )


def _added(first: float | None, second: float | None) -> float | None:
    """The sum of the numbers that are known, or None when neither is."""
    if first is None or second is None:
        return second if first is None else first
    return first + second
