"""Run one session of Claude Code through the Claude Agent SDK and return its trace.

A trigger session ends at the agent's first decisive tool call, which is denied so that it
does not run, or at its final message. A full session goes on over user turns: after each,
the user side says how the turn ended and what to answer; web tools are denied and the
session goes on, except in the web arm (``agent.web``), where they run and the trace keeps
each call's query or URL. Tools that act on the user's account never run.

A user turn of a full session is over when the agent has ended its turn and no command that
it left running in the background can still reach it: the end of such a command makes the CLI
give the agent a further turn of its own, which belongs to the same user turn. The session's
time limit covers the wait.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from sec_rag.agent_eval.agents.claude.client_options import client_options
from sec_rag.agent_eval.agents.claude.loaded_content import (
    PINNED_SDK_VERSION,
    TOKEN_NAME,
    ExpectedContent,
    check_account,
    check_init,
    init_report,
)
from sec_rag.agent_eval.agents.claude.process import AgentProcessEnded, start_sdk_worker
from sec_rag.agent_eval.agents.claude.rate_limits import RateLimitLog
from sec_rag.agent_eval.agents.claude.tools import ASK_TOOL, WEB_TOOLS, Verdict, verdict
from sec_rag.agent_eval.agents.claude.transcript import Transcript
from sec_rag.agent_eval.agents.session_types import (
    HarnessFault,
    SessionOutcome,
    SessionRequest,
    UsageLimitReached,
    UserSide,
)
from sec_rag.agent_eval.command_recorder import read_command_records, recorded_calls
from sec_rag.agent_eval.session_environment import SessionEnvironment
from sec_rag.agent_eval.trace import ModelUsage, SessionInfo, TokenUsage, Trace, redact

# One repeat after a failure of the model service; a second failure is a fault.
_ATTEMPTS = 2
# How long the CLI may take to begin the further turn that follows the end of a background
# command, once no command runs any more.
_FURTHER_TURN_SECONDS = 10.0
# Errors of the model service's answer that a repeat cannot mend: the credential, the
# account or the request itself.
_REFUSALS = frozenset({"authentication_failed", "billing_error", "invalid_request"})
# What the agent reads when a call of a full session is denied.
_WEB_DENIED = "Web access is not available in this session."
_TOOL_DENIED = "This tool is not available in this session."
_ENDED = "The session ends here."


class AgentProcess(Protocol):
    """The running agent; see :class:`~.process.WorkerProcess`."""

    def send(self, message: Mapping[str, Any]) -> None: ...

    def receive(self, timeout_seconds: float) -> Mapping[str, Any]: ...

    def close(self, *, finished: bool) -> None: ...


# Starts the agent with an environment, a working directory and the SDK client's options.
StartAgent = Callable[[Mapping[str, str], Path, Mapping[str, Any]], AgentProcess]


class _ModelServiceFailure(Exception):
    pass


def run_session(
    request: SessionRequest,
    *,
    prepare: Callable[[], AbstractContextManager[SessionEnvironment]],
    user: UserSide | None = None,
    start_agent: StartAgent = start_sdk_worker,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> SessionOutcome:
    """Run the session ``request`` on the subscription whose token its environment holds.

    ``prepare`` yields the environment of one attempt, made for Claude by
    :func:`~sec_rag.agent_eval.session_environment.session_environment`, and removes it with
    the session's configuration directory when the attempt ends. A session that fails because
    of the model service is repeated once in a new environment. ``user`` is required for a
    full session.

    Raises :class:`UsageLimitReached` at the subscription's usage limit, and
    :class:`HarnessFault` when the session cannot be run: a wrong credential, anything
    loaded besides what the environment gives, a second model-service failure, a broken
    agent process. Other configuration errors, of the environment and of the command records,
    pass through. An agent that runs out of turns or time is no fault: the last turn of the
    trace ends as ``timeout``.
    """
    trigger = request.layer == "trigger"
    if not trigger and user is None:
        raise ValueError("a full session needs a user side")
    for attempt in range(1, _ATTEMPTS + 1):
        with prepare() as environment:
            try:
                trace = _Session(request, environment, user, clock).run(start_agent)
            except _ModelServiceFailure as failure:
                reason = str(failure)
                continue
            return SessionOutcome(
                trace, environment.config_paths, environment.working_directory, attempt
            )
    raise HarnessFault(f"the model service failed {_ATTEMPTS} times: {reason}")


class _Session:
    def __init__(
        self,
        request: SessionRequest,
        environment: SessionEnvironment,
        user: UserSide | None,
        clock: Callable[[], datetime],
    ):
        if environment.adapter != "claude":
            raise HarnessFault("a Claude session needs an environment made for Claude")
        self.token = environment.variables.get(TOKEN_NAME, "")
        if not self.token.strip():
            raise HarnessFault(f"the secret {TOKEN_NAME} is empty")
        self.request = request
        self.environment = environment
        self.user = user
        self.clock = clock
        self.trigger = request.layer == "trigger"
        self.content = ExpectedContent(
            plugins=frozenset(plugin.name for plugin in environment.plugins),
            skills=frozenset(skill.name for skill in environment.skills),
        )
        self.transcript = Transcript(self.content.skills, clock)
        self.turn_starts: list[frozenset[str]] = []  # the calls recorded as each turn began
        self.auth_source = ""
        self.init = None
        self.answers: dict[str, dict[str, str]] = {}  # of ask_user calls, by call id
        self.stopped = False  # the harness ended the session at a tool call
        self.over = False
        self.background: frozenset[str] = frozenset()  # the background commands that run
        self.ended_unheard = False  # one has ended since the CLI last began a turn
        self.waiting = False  # the CLI ended a turn and may begin a further one
        self.further_turn_deadline = 0.0
        self.retrying = False  # the CLI is repeating a request to the model service
        self.model_error: str | None = None
        self.responses: set[str] = set()  # of the model to the agent: its turns
        self.out_of_turns = False
        self.rate_limits = RateLimitLog()
        self.cost_so_far = 0.0
        # The usage per model of the session so far, from the latest result that reported it.
        self.model_usage: tuple[ModelUsage, ...] | None = None
        self.deadline = 0.0

    def run(self, start_agent: StartAgent) -> Trace:
        limits = self.request.limits
        started_at = self.clock()
        self.deadline = time.monotonic() + limits.timeout_seconds
        options = client_options(self.environment, self.request.agent.model, limits.max_turns)
        agent = start_agent(
            self.environment.variables, self.environment.working_directory, options
        )
        finished = False
        try:
            while not self.over:
                idle = self.waiting and not self.background
                until = self.deadline
                if idle:
                    until = min(until, self.further_turn_deadline)
                try:
                    event = agent.receive(max(until - time.monotonic(), 0.0))
                except TimeoutError:
                    if idle:  # no further turn came: the agent has ended its turn
                        self._turn_over(agent)
                        continue
                    self._out_of_time()
                    break
                self._handle(agent, event)
            else:
                finished = True
        except AgentProcessEnded as failure:
            raise HarnessFault(self._without_token(str(failure))) from None
        except HarnessFault as failure:
            raise type(failure)(self._without_token(str(failure))) from None
        finally:
            agent.close(finished=finished)
        request = self.request
        return Trace(
            session=SessionInfo(
                run_id=request.run_id,
                case_id=request.case_id,
                layer=request.layer,
                agent=request.agent.name,
                adapter="claude",
                model=request.agent.model,
                run_index=request.run_index,
                started_at=started_at,
                ended_at=self.clock(),
            ),
            init=self.init,
            turns=self.transcript.turns,
            # Read once the agent has ended, so that no call of it is still being made.
            commands=read_command_records(
                self.environment.records_directory, self.turn_starts
            ),
            rate_limits=self.rate_limits.windows(),
            model_usage=self.model_usage,
        )

    def _without_token(self, text: str) -> str:
        return redact(text, {TOKEN_NAME: self.token})

    def _handle(self, agent: AgentProcess, event: Mapping[str, Any]) -> None:
        kind = event.get("type")
        if kind == "ready":
            self._ready(agent, event)
        elif kind == "message":
            self._message(agent, event["message"])
        elif kind == "hook":
            self._before_call(agent, event)
        elif kind == "permission_request":
            self._permission(agent, event)
        elif kind == "error":
            raise HarnessFault(
                f"the agent failed: {event.get('error_type')}: {event.get('message')}"
            )
        else:
            raise HarnessFault("the agent process sent a message of an unknown type")

    def _ready(self, agent: AgentProcess, event: Mapping[str, Any]) -> None:
        # Both checks come before the first prompt, so before any request to the model.
        if event.get("sdk_version") != PINNED_SDK_VERSION:
            raise HarnessFault(
                f"claude-agent-sdk {PINNED_SDK_VERSION} is required, "
                f"found {event.get('sdk_version')}"
            )
        self.auth_source = check_account(event.get("account"))
        self._say(agent, "prompt", self.request.prompt)

    def _say(self, agent: AgentProcess, source, text: str) -> None:
        self._start_turn(source, text)
        agent.send({"type": "query", "text": text})

    def _start_turn(self, source, text: str) -> None:
        """Begin a turn; the agent must not have got ``text`` yet."""
        self.turn_starts.append(recorded_calls(self.environment.records_directory))
        self.transcript.start_turn(source, text)

    # ----------------------------------------------------------------------- messages

    def _message(self, agent: AgentProcess, message: Mapping[str, Any]) -> None:
        kind = message.get("type")
        if kind == "system" and message.get("subtype") == "init":
            check_init(message, self.content)  # one arrives for every user turn
            if self.init is None:
                self.init = init_report(message, self.auth_source)
            # It begins every turn of the CLI, which takes in what has ended by then.
            self.waiting = self.ended_unheard = False
        elif kind == "system" and message.get("subtype") == "background_tasks_changed":
            self._background_changed(message)
        elif kind == "system" and message.get("subtype") == "api_retry":
            self.retrying = True
        elif kind == "rate_limit_event":
            info = message.get("rate_limit_info") or {}
            self.rate_limits.add(info)
            if info.get("status") == "rejected":
                raise UsageLimitReached(
                    "the subscription's usage limit is reached "
                    f"(limit {info.get('rateLimitType')}, reset at {info.get('resetsAt')})"
                )
        elif kind == "assistant":
            self._assistant(message)
        elif kind == "result":
            self._result(agent, message)

    def _assistant(self, message: Mapping[str, Any]) -> None:
        self.retrying = False
        if message.get("error"):  # the CLI's own text about a failed request, not the agent's
            self.model_error = message["error"]
            return
        # What a subagent writes goes to the agent, not to the user; its calls count.
        to_user = message.get("parent_tool_use_id") is None
        if to_user:
            self.responses.add(message["message"]["id"])
        for block in message["message"]["content"]:
            if block["type"] == "text" and to_user and block["text"].strip():
                self.transcript.add_text(block["text"])
            elif block["type"] in ("tool_use", "server_tool_use"):
                self.transcript.add_call(block["id"], block["name"], block["input"])

    def _background_changed(self, message: Mapping[str, Any]) -> None:
        """The CLI lists the background commands that run, each time that set changes."""
        running = frozenset(task["task_id"] for task in message["tasks"])
        if self.background - running:
            self.ended_unheard = True
        self.background = running
        if self.waiting and not running:
            self.further_turn_deadline = time.monotonic() + _FURTHER_TURN_SECONDS

    def _result(self, agent: AgentProcess, result: Mapping[str, Any]) -> None:
        """The end of a turn of the CLI: of what the agent does for one query, or of the
        further turn that the end of a background command began."""
        self.transcript.record_usage(_usage(result.get("usage")), self._cost(result))
        # A running total of the session, like the cost: the latest result holds all of it.
        self.model_usage = _model_usage(result.get("model_usage")) or self.model_usage
        if (
            self.out_of_turns
            or len(self.responses) > self.request.limits.max_turns
            or result.get("subtype") == "error_max_turns"
            or result.get("terminal_reason") == "max_turns"
        ):
            self._end("timeout")
        elif self.stopped:
            self.over = True
        elif result.get("is_error"):
            self._failed(result)
        elif self.trigger:
            self.over = True  # a final message: nothing is judged, so the turn has no end
        elif self.background or self.ended_unheard:
            self.waiting = True
            self.further_turn_deadline = time.monotonic() + _FURTHER_TURN_SECONDS
        else:
            self._turn_over(agent)

    def _turn_over(self, agent: AgentProcess) -> None:
        """The agent has ended its turn of a full session: ask the user side what follows."""
        self.waiting = self.ended_unheard = False
        follow_up = self._asking_user(self.user.follow_up, self.transcript.turns)
        self.transcript.end_turn(follow_up.end)
        if follow_up.reply is None:
            self.over = True
        elif len(self.responses) >= self.request.limits.max_turns:
            self._end("timeout")
        else:
            self.model_error = None
            self._say(agent, "reply", follow_up.reply)

    def _failed(self, result: Mapping[str, Any]) -> None:
        status = result.get("api_error_status")
        error = self.model_error
        reason = f"error {error}, HTTP status {status}"
        if error == "rate_limit" or status == 429:
            raise UsageLimitReached(f"the subscription's usage limit is reached ({reason})")
        if error in _REFUSALS or (isinstance(status, int) and 400 <= status < 500 and status != 408):
            raise HarnessFault(f"the model service refused the session ({reason})")
        if error is not None or result.get("terminal_reason") == "api_error":
            raise _ModelServiceFailure(reason)
        self._end("error")

    def _cost(self, result: Mapping[str, Any]) -> float | None:
        total = result.get("total_cost_usd")  # of the whole session so far
        if not isinstance(total, int | float):
            return None
        cost, self.cost_so_far = max(total - self.cost_so_far, 0.0), float(total)
        return cost

    def _end(self, end) -> None:
        self.transcript.end_turn(end)
        self.over = True

    def _out_of_time(self) -> None:
        if self.init is None:
            raise HarnessFault(
                "the agent did not start the session within "
                f"{self.request.limits.timeout_seconds} seconds"
            )
        if self.retrying:
            raise _ModelServiceFailure("no answer within the session's time")
        if not self.stopped:
            self.transcript.end_turn("timeout")

    def _asking_user(self, call, *arguments):
        """Call the user side; its time is not the agent's."""
        started = time.monotonic()
        try:
            return call(*arguments)
        finally:
            self.deadline += time.monotonic() - started

    # --------------------------------------------------------------------- tool calls

    def _verdict(self, name: str) -> Verdict:
        if self.stopped:
            return "stop"
        return verdict(name, decisive_stop=self.trigger, web=self.request.agent.web)

    def _before_call(self, agent: AgentProcess, event: Mapping[str, Any]) -> None:
        call_id, name, tool_input = event["tool_use_id"], event["tool_name"], event["tool_input"]
        self.transcript.add_call(call_id, name, tool_input)
        decided = self._verdict(name)
        # The CLI applies the limit to each query by itself, so the harness applies it to
        # the session.
        if decided == "run" and len(self.responses) > self.request.limits.max_turns:
            decided, self.out_of_turns = "stop", True
        if decided == "run" and name == ASK_TOOL:
            decided = self._answer(call_id, tool_input)
        output: dict[str, Any] = {}  # no decision: the CLI goes on to ask for permission
        if decided != "run":
            self.transcript.deny(call_id)
            if decided == "stop":
                reason = _ENDED
                self.stopped = True
            else:
                reason = _denial(name)
            output["hookSpecificOutput"] = {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            }
            if decided == "stop":
                output |= {"continue_": False, "stopReason": reason}
        agent.send({"type": "hook_decision", "id": event["id"], "output": output})

    def _answer(self, call_id: str, tool_input: Any) -> Verdict:
        """Put the questions of an ``ask_user`` call to the user side. An answer ends the
        turn and begins the next one; without an answer the session ends."""
        questions = _questions(tool_input)
        if not questions:
            return "run"  # not a question: the tool itself refuses it
        self.transcript.end_turn("question")
        answer = self._asking_user(
            self.user.answer_questions, self.transcript.turns, questions
        )
        if answer is None:
            return "stop"
        self.answers[call_id] = dict.fromkeys(questions, answer)
        self._start_turn("ask_answer", answer)
        return "run"

    def _permission(self, agent: AgentProcess, event: Mapping[str, Any]) -> None:
        call_id, name, tool_input = event["tool_use_id"], event["tool_name"], event["tool_input"]
        decision: dict[str, Any] = {"type": "permission_decision", "id": event["id"]}
        allowed = self._verdict(name) == "run"
        if allowed and name == ASK_TOOL:
            allowed = call_id in self.answers
            if allowed:
                decision["updated_input"] = {**tool_input, "answers": self.answers[call_id]}
        if not allowed:
            self.transcript.add_call(call_id, name, tool_input)
            self.transcript.deny(call_id)
            decision["message"] = _denial(name)
            decision["interrupt"] = self.trigger or self.stopped
        agent.send(decision | {"allow": allowed})


def _denial(name: str) -> str:
    return _WEB_DENIED if name in WEB_TOOLS else _TOOL_DENIED


def _questions(tool_input: Any) -> tuple[str, ...]:
    entries = tool_input.get("questions") if isinstance(tool_input, Mapping) else None
    if not isinstance(entries, list):
        return ()
    return tuple(
        entry["question"]
        for entry in entries
        if isinstance(entry, Mapping) and isinstance(entry.get("question"), str)
    )


def _usage(raw: Any) -> TokenUsage | None:
    """The API's counts in the meaning of the trace: its ``input_tokens`` are only those
    neither read from the cache nor written to it, so the input is the sum of the three."""
    if not isinstance(raw, Mapping):
        return None
    uncached = raw.get("input_tokens")
    read = raw.get("cache_read_input_tokens")
    written = raw.get("cache_creation_input_tokens")
    return TokenUsage(
        input_tokens=None if uncached is None else uncached + (read or 0) + (written or 0),
        output_tokens=raw.get("output_tokens"),
        cache_read_tokens=read,
        cache_write_tokens=written,
    )


# The CLI's fields of one model's usage (``modelUsage``), by the field of the trace.
_MODEL_USAGE_FIELDS = {
    "uncached_input_tokens": "inputTokens",
    "output_tokens": "outputTokens",
    "cache_read_tokens": "cacheReadInputTokens",
    "cache_write_tokens": "cacheCreationInputTokens",
    "web_search_requests": "webSearchRequests",
}
_MODEL_USAGE_SPLIT = {
    "cache_write_5m_tokens": "cacheCreationEphemeral5mInputTokens",
    "cache_write_1h_tokens": "cacheCreationEphemeral1hInputTokens",
}


def _model_usage(raw: Any) -> tuple[ModelUsage, ...] | None:
    """The usage per model that a result reports, or None when it reports none or one that
    cannot be read: a model is named by its canonical name where the CLI gives one."""
    if not isinstance(raw, Mapping) or not raw:
        return None
    entries = []
    for name, usage in raw.items():
        if not isinstance(usage, Mapping):
            return None
        counts = {field: _count(usage.get(key)) for field, key in _MODEL_USAGE_FIELDS.items()}
        if None in counts.values():
            return None
        canonical = usage.get("canonicalModel")
        entries.append(
            ModelUsage(
                model=canonical if isinstance(canonical, str) and canonical else name,
                **counts,
                **{field: _count(usage.get(key)) for field, key in _MODEL_USAGE_SPLIT.items()},
            )
        )
    return tuple(entries)


def _count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None
