"""Run one session of Codex through ``codex exec --json`` and return its trace.

A session runs in a session environment made with the evaluation login: new directories outside
every repository, the skills of the session in its Codex home and the exact variables of the
agent. Before the first model call the harness checks that Codex would load these skills and no
other, and no MCP server. Each user message is one ``codex exec`` process; later ones resume the
thread.

A trigger session ends at the agent's first decisive action, or at its final message. Every tool
but the shell is denied before it runs. The first shell command runs, in the read-only sandbox,
because Codex reads a skill with one; the session ends when it has finished. A full session goes
on over user turns: after each, the user side says how the turn ended and what to answer. A
question of the agent ends its turn like any other message, so the answer is a reply.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from sec_rag.agent_eval.agents.codex import telemetry
from sec_rag.agent_eval.agents.codex.command_line import (
    APPROVAL_POLICY,
    disabled_skills_options,
    exec_arguments,
    sandbox_mode,
    session_options,
)
from sec_rag.agent_eval.agents.codex.events import (
    ObservedSkill,
    TurnStream,
    hosted_searches,
    read_of_skill_failed,
    skill_lines,
    turn_events,
    unseen_by_hooks,
)
from sec_rag.agent_eval.agents.codex.hook_script import AFTER_TOOL, BEFORE_TOOL
from sec_rag.agent_eval.agents.codex.hooks import SESSION_START, SHELL_TOOL, HookLog, HookRecord
from sec_rag.agent_eval.agents.codex.login import CodexLogin
from sec_rag.agent_eval.agents.codex.process import CodexCli, InstalledCodex
from sec_rag.agent_eval.agents.codex.rollout import Rollout, read_rollout, usage_between
from sec_rag.agent_eval.agents.codex.telemetry import TelemetryCollector
from sec_rag.agent_eval.agents.session_types import (
    HarnessFault,
    SessionOutcome,
    SessionRequest,
    UsageLimitReached,
    UserSide,
)
from sec_rag.agent_eval.command_recorder import read_command_records, recorded_calls
from sec_rag.agent_eval.session_environment import SKILL_NAME, SessionEnvironment
from sec_rag.agent_eval.trace import (
    InitReport,
    SessionInfo,
    ToolCall,
    Trace,
    Turn,
    TurnEndKind,
    UserMessage,
    redact,
)

# One repeat after a failure of the model service; a second failure is a fault.
_ATTEMPTS = 2
_SKILL_FILE = "SKILL.md"
_INSTRUCTIONS_FILE = "AGENTS.md"
_ERROR_LOG = "codex-stderr.log"
_POLL_SECONDS = 0.2
# How long telemetry may take to arrive after what it reports.
_TELEMETRY_GRACE_SECONDS = 3.0
# Error classes of a failed turn, as Codex writes them into the rollout.
_USAGE_LIMIT = "usage_limit_exceeded"
_SERVICE_ERRORS = frozenset({
    "server_overloaded", "internal_server_error", "rate_limit_exceeded", "other",
    "http_connection_failed", "response_stream_connection_failed",
    "response_stream_disconnected", "response_too_many_failed_attempts",
})
# Failures that the session itself brought about: the turn ends with an error.
_SESSION_ERRORS = frozenset({"context_window_exceeded"})
_LOGIN_STATUS_CODES = frozenset({401, 403})


@dataclass(frozen=True)
class Clock:
    now: Callable[[], datetime] = lambda: datetime.now(UTC)
    monotonic: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep


class _ModelServiceFailure(Exception):
    pass


def run_session(
    request: SessionRequest,
    *,
    prepare: Callable[[], AbstractContextManager[SessionEnvironment]],
    login: CodexLogin,
    user: UserSide | None = None,
    codex: CodexCli | None = None,
    clock: Clock | None = None,
) -> SessionOutcome:
    """Run the session ``request`` signed in with the evaluation login ``login``.

    ``prepare`` yields the environment of one attempt, made for Codex with that login by
    :func:`~sec_rag.agent_eval.session_environment.session_environment`, and removes it with
    the link to the login when the attempt ends. A session that fails because of the model
    service is repeated once in a new environment. ``user`` is required for a full session; only
    its ``follow_up`` is called. ``codex`` is the installed program when None.

    The values of the login's credentials are replaced by their names in the trace and in every
    turn that ``user`` is given.

    Raises :class:`UsageLimitReached` at the usage limit of the login, and :class:`HarnessFault`
    when the session cannot be run: a login that does not work, anything loaded besides what the
    environment gives, hooks that do not work, a second model-service failure, a broken Codex
    process. Other configuration errors, of the environment and of the command records, pass
    through. An agent that runs out of turns or time is no fault: the last turn of the trace
    ends as ``timeout``.
    """
    if request.agent.adapter != "codex":
        raise ValueError("the agent of the request is not one of Codex")
    if request.layer != "trigger" and user is None:
        raise ValueError("a full session needs a user side")
    program = codex or InstalledCodex()
    for attempt in range(1, _ATTEMPTS + 1):
        with prepare() as environment:
            session = _Session(request, environment, login, user, program, clock or Clock())
            try:
                trace = session.run()
            except _ModelServiceFailure as failure:
                reason = str(failure)
                continue
            return SessionOutcome(
                trace, environment.config_paths, environment.working_directory, attempt
            )
    raise HarnessFault(f"the model service failed {_ATTEMPTS} times: {reason}")


class _Session:
    """One attempt of a session in its environment."""

    def __init__(
        self,
        request: SessionRequest,
        environment: SessionEnvironment,
        login: CodexLogin,
        user: UserSide | None,
        codex: CodexCli,
        clock: Clock,
    ) -> None:
        self.request = request
        self.environment = environment
        self.login = login
        self.user = user
        self.codex = codex
        self.clock = clock
        self.trigger = request.layer == "trigger"
        self.thread_id: str | None = None
        self.rollout = Rollout()
        self.seconds_used = 0.0  # in turns; the time between them is the harness's
        self.auth_mode: str | None = None

    def run(self) -> Trace:
        self._check_environment()
        # Read before the session, which may renew the tokens and so replace these values.
        self.login.secrets()
        started_at = self.clock.now()
        with TelemetryCollector() as collector:
            self.collector = collector
            options = self._isolate(
                session_options(
                    reasoning_effort=self.request.agent.reasoning_effort, read_only=self.trigger
                )
            )
            self.hooks = HookLog.install(
                self.environment.agent_home, stop_at_first_action=self.trigger
            )
            self.options = [*options, *collector.options(), *self.hooks.options()]
            self.skill = _observed_skill(self.environment)
            turns: list[Turn] = []
            turn_starts: list[frozenset[str]] = []  # the calls recorded as each turn began
            message: UserMessage | None = UserMessage(source="prompt", text=self.request.prompt)
            while message is not None:
                turn_starts.append(recorded_calls(self.environment.records_directory))
                turn = self._redacted(self._turn(message))
                message = None
                if not self.trigger and turn.end is None:
                    turn, message = self._follow_up(tuple(turns), turn)
                turns.append(turn)
        request = self.request
        trace = Trace(
            session=SessionInfo(
                run_id=request.run_id,
                case_id=request.case_id,
                layer=request.layer,
                agent=request.agent.name,
                adapter="codex",
                model=request.agent.model,
                run_index=request.run_index,
                started_at=started_at,
                ended_at=self.clock.now(),
            ),
            init=InitReport(
                plugins=(),
                skills=tuple(sorted(skill.name for skill in self.environment.skills)),
                mcp_servers=(),
                tools=(),  # Codex reports no list of its tools
                auth_source=self.auth_mode,
            ),
            turns=tuple(turns),
            # Read once every Codex process has ended, so that no call is still being made.
            commands=read_command_records(self.environment.records_directory, turn_starts),
        )
        return self._redacted(trace)

    def _follow_up(
        self, earlier: tuple[Turn, ...], turn: Turn
    ) -> tuple[Turn, UserMessage | None]:
        """The turn with the end the user side gives it, and the next message if one follows."""
        follow_up = self.user.follow_up((*earlier, turn))
        message = None
        end: TurnEndKind | None = follow_up.end
        if follow_up.reply is not None:
            if len(self.rollout.totals) >= self.request.limits.max_turns:
                end = "timeout"  # no request of the model is left for an answer
            else:
                message = UserMessage(source="reply", text=follow_up.reply)
        return turn.model_copy(update={"end": end}), message

    def _redacted(self, record):
        """A turn or trace with the login's credential values replaced by their names."""
        data = redact(record.model_dump(mode="python"), self.login.secrets())
        return type(record).model_validate(data)

    # ----------------------------------------------------------------- isolation

    def _check_environment(self) -> None:
        environment = self.environment
        home = environment.agent_home
        # Without its own CODEX_HOME, Codex would use the user's.
        if environment.adapter != "codex" or environment.variables.get("CODEX_HOME") != str(home):
            raise HarnessFault("a Codex session needs an environment made for Codex")
        if _normalized(home) == _normalized(self.login.directory):
            raise HarnessFault(
                "the session's Codex home is the directory of the evaluation login itself"
            )
        if not self.login.is_linked_at(home):
            raise HarnessFault(
                "the auth.json of the session's Codex home is not a link to the evaluation login"
            )
        for directory in (home, environment.working_directory):
            if (directory / _INSTRUCTIONS_FILE).exists():
                raise HarnessFault(f"an {_INSTRUCTIONS_FILE} lies in {directory}")
        if not environment.skills or environment.skills[0].name != SKILL_NAME:
            raise HarnessFault(f"the first skill of the session is not {SKILL_NAME}")

    def _isolate(self, options: list[str]) -> list[str]:
        """The options with every skill from outside the session's Codex home switched off.

        Windows finds the user's skill directory whatever the environment says, so those skills
        are taken from Codex's own list and disabled by path. What Codex then lists must be the
        session's skills under the names the trace uses for them.
        """
        environment = self.environment
        expected = {
            (_normalized(skill.directory / _SKILL_FILE), skill.name)
            for skill in environment.skills
        }
        home = _normalized(environment.agent_home) + os.sep

        def load(chosen: list[str]):
            return self.codex.loadout(
                chosen, environment.working_directory, environment.variables
            )

        outside = sorted(
            Path(skill.path).as_posix()
            for skill in load(options).skills
            if skill.enabled and not _normalized(skill.path).startswith(home)
        )
        options = [*options, *disabled_skills_options(outside)]
        loadout = load(options)
        enabled = {
            (_normalized(skill.path), skill.name) for skill in loadout.skills if skill.enabled
        }
        if enabled != expected:
            unexpected = sorted(name for _, name in enabled - expected)
            missing = sorted(name for _, name in expected - enabled)
            raise HarnessFault(
                "Codex would not load exactly the session's skills; "
                f"unexpected: {', '.join(unexpected) or 'none'}; "
                f"missing: {', '.join(missing) or 'none'}"
            )
        if loadout.mcp_servers:
            raise HarnessFault(
                f"Codex would load MCP servers: {', '.join(sorted(loadout.mcp_servers))}"
            )
        return options

    # ----------------------------------------------------------------- one turn

    def _turn(self, message: UserMessage) -> Turn:
        """Run one ``codex exec`` process; the end of a turn that ended normally is None."""
        clock = self.clock
        before = self.rollout
        reports_before = len(self.collector.events())
        stream = TurnStream()
        records: list[HookRecord] = []
        began = clock.monotonic()
        remaining = self.request.limits.timeout_seconds - self.seconds_used
        stop: str | None = None
        decided_since: float | None = None
        silent_since: float | None = None
        process = self.codex.start(
            exec_arguments(self.options, model=self.request.agent.model, thread_id=self.thread_id),
            self.environment.working_directory,
            self.environment.variables,
            message.text,
            self.hooks.directory / _ERROR_LOG,
        )
        try:
            while not process.output_ended:
                line = process.read_line(_POLL_SECONDS)
                records += self.hooks.new_records()
                if line is not None:
                    stream.add(line)
                    silent_since = None
                elif process.exit_code() is not None:
                    # A process it left behind may hold the output open.
                    silent_since = silent_since or clock.monotonic()
                    if clock.monotonic() - silent_since >= _TELEMETRY_GRACE_SECONDS:
                        break
                self._read_rollout(stream)
                if (
                    clock.monotonic() - began >= remaining
                    or len(self.rollout.totals) > self.request.limits.max_turns
                ):
                    stop = "limit"
                    break
                if self.trigger and _first_action_ended(stream, records):
                    # Wait a little for the telemetry about it.
                    decided_since = decided_since or clock.monotonic()
                    if clock.monotonic() - decided_since >= _TELEMETRY_GRACE_SECONDS:
                        stop = "decided"
                        break
                else:
                    decided_since = None
        finally:
            process.close()
        while (line := process.read_line(0)) is not None:
            stream.add(line)
        records = sorted(records + self.hooks.new_records(), key=lambda record: record.time)
        self._read_rollout(stream)
        self.seconds_used += clock.monotonic() - began

        surplus = unseen_by_hooks(stream, records)
        if surplus:
            raise HarnessFault(f"the Codex hooks did not work: {surplus}")
        if self.thread_id is not None and stream.thread_id not in (None, self.thread_id):
            raise HarnessFault("codex exec resume continued another thread")
        self.thread_id = stream.thread_id or self.thread_id
        end = self._end_of_turn(before, stream, stop, process.exit_code())
        if end is None:
            self._check_start(records, reports_before)
        reports = [
            report
            for report in self.collector.events()[reports_before:]
            if report.get("conversation.id") == self.thread_id
        ]
        first = _first_action(stream, records)
        events = turn_events(
            stream,
            records,
            reports,
            self.skill,
            # A trigger session whose first action is not a shell command has ended unused.
            use_counts=not self.trigger or _is_shell_call(first),
        )
        if self.trigger and end is None and read_of_skill_failed(
            stream, records, reports, self.skill
        ):
            raise HarnessFault(
                "the skill under test could not be read in the read-only sandbox, so its use "
                "cannot be observed: check the access list of the session directory"
            )
        return Turn(
            user=message,
            events=events,
            end=end,
            usage=usage_between(before, self.rollout),
            cost_estimate_usd=None,  # Codex reports none
        )

    def _read_rollout(self, stream: TurnStream) -> None:
        thread = stream.thread_id or self.thread_id
        if thread is not None:
            self.rollout = read_rollout(self.environment.agent_home, thread)

    def _end_of_turn(
        self, before: Rollout, stream: TurnStream, stop: str | None, exit_code: int | None
    ) -> TurnEndKind | None:
        if stream.failed:
            _raise_failure(self.rollout.errors[len(before.errors) :])
            return "error"
        if len(self.rollout.totals) > self.request.limits.max_turns:
            return "timeout"
        if stream.completed or stop == "decided":
            if self.thread_id is None:
                raise HarnessFault("codex exec named no thread")
            return None
        if stop == "limit":
            if self.thread_id is None:
                raise HarnessFault(
                    "Codex did not start the session within "
                    f"{self.request.limits.timeout_seconds} seconds"
                )
            if stream.retrying:
                raise _ModelServiceFailure("no answer within the session's time")
            return "timeout"
        raise HarnessFault(f"codex exec ended without ending the turn (exit code {exit_code})")

    def _check_start(self, records: list[HookRecord], reports_before: int) -> None:
        """What Codex reported when it started the turn's process must match what was asked."""
        if not any(record.event == SESSION_START for record in records):
            raise HarnessFault("the Codex hooks did not work: no record of the session's start")
        deadline = self.clock.monotonic() + _TELEMETRY_GRACE_SECONDS
        while True:
            report = next(
                (
                    report
                    for report in self.collector.events()[reports_before:]
                    if report["event.name"] == telemetry.CONVERSATION_STARTS
                    and report.get("conversation.id") == self.thread_id
                ),
                None,
            )
            if report is not None:
                break
            if self.clock.monotonic() >= deadline:
                raise HarnessFault("Codex sent no telemetry about the start of the session")
            self.clock.sleep(_POLL_SECONDS)
        expected = {
            "model": self.request.agent.model,
            "approval_policy": APPROVAL_POLICY,
            "sandbox_policy": sandbox_mode(read_only=self.trigger),
            "mcp_servers": "",
        }
        wrong = [name for name, value in expected.items() if report.get(name) != value]
        if wrong:
            raise HarnessFault(f"the Codex session started with another {', '.join(wrong)}")
        self.auth_mode = report.get("auth_mode")


def _observed_skill(environment: SessionEnvironment) -> ObservedSkill:
    # Taken before the session, which can change the files.
    under_test, *others = environment.skills
    lines = skill_lines(under_test.directory, [other.directory for other in others])
    if not lines:
        raise HarnessFault("the skill under test has no line by which its use could be seen")
    return ObservedSkill(under_test.name, lines)


def _first_action(stream: TurnStream, records: list[HookRecord]) -> HookRecord | ToolCall | None:
    actions: list[HookRecord | ToolCall] = [r for r in records if r.event == BEFORE_TOOL]
    actions += hosted_searches(stream, records)
    return min(actions, key=lambda action: action.time, default=None)


def _is_shell_call(action: HookRecord | ToolCall | None) -> bool:
    return isinstance(action, HookRecord) and action.tool == SHELL_TOOL and not action.denied


def _first_action_ended(stream: TurnStream, records: list[HookRecord]) -> bool:
    """Whether the decisive action is over: denied, unstoppable, or a shell command that ran.

    The shell calls that started before the first one ended may run beside it; all of them
    have to end.
    """
    first = _first_action(stream, records)
    if first is None:
        return False
    if not _is_shell_call(first):
        return True
    ended = {record.tool_use_id for record in records if record.event == AFTER_TOOL}
    return all(
        record.tool_use_id in ended
        for record in records
        if record.event == BEFORE_TOOL and not record.denied
    )


def _raise_failure(errors: tuple) -> None:
    """Raise for a failed turn unless the session itself brought the failure about."""
    if not errors:
        raise HarnessFault("a Codex turn failed and its rollout names no error class")
    error, status = errors[-1], None
    if isinstance(error, dict) and len(error) == 1:
        ((error, detail),) = error.items()
        if isinstance(detail, dict):
            status = detail.get("http_status_code")
    if error == _USAGE_LIMIT:
        raise UsageLimitReached("the usage limit of the Codex evaluation login is reached")
    if status in _LOGIN_STATUS_CODES:
        raise HarnessFault(
            f"the model service refused the Codex evaluation login (HTTP {status})"
        )
    if error in _SESSION_ERRORS:
        return
    if isinstance(error, str) and error in _SERVICE_ERRORS:
        raise _ModelServiceFailure(f"a Codex turn failed with {error}")
    # An error class is a short protocol token; anything else is not repeated.
    name = error if isinstance(error, str) and error.replace("_", "").isalnum() else "unknown"
    raise HarnessFault(f"a Codex turn failed with the error class {name}")


def _normalized(path: Path | str) -> str:
    return os.path.normcase(os.path.realpath(path))
