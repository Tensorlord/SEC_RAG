"""Replay of recorded ``codex exec`` sessions, with the Codex process replaced by a fake.

The recordings in ``fixtures/agent_eval/codex_streams`` were captured from real Codex runs and
sanitized: the event stream of each turn, the hook records, the allow-listed telemetry and an
excerpt of the session file. The fake process emits them as Codex does: it runs the hook
program for each hook event, posts the telemetry to the collector and writes the session file.
"""

from __future__ import annotations

import json
import urllib.request
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sec_rag.agent_eval.agents.codex import Clock, CodexLogin, hook_script, run_session
from sec_rag.agent_eval.agents.codex.hooks import HOOKS_DIRECTORY
from sec_rag.agent_eval.agents.codex.process import ListedSkill, Loadout, OutputLine
from sec_rag.agent_eval.agents.session_types import FollowUp, SessionRequest
from sec_rag.agent_eval.session_environment import (
    CodexCredential,
    InstalledClient,
    session_environment,
)
from sec_rag.agent_eval.settings import AgentConfiguration, SessionLimits

STREAMS = Path(__file__).parent / "fixtures" / "agent_eval" / "codex_streams"
HOST_SKILL = "C:/Users/somebody/.agents/skills/notes/SKILL.md"
ACCESS_TOKEN = "made-up-access-token-0123456789"
REFRESH_TOKEN = "made-up-refresh-token-9876543210"
AGENT = AgentConfiguration(
    name="codex",
    adapter="codex",
    model="gpt-6-luna",
    reasoning_effort="medium",
    gating=False,
    skill=True,
    web=False,
)
LIMITS = SessionLimits(max_turns=40, max_replies=2, timeout_seconds=600)
_LINE_SECONDS = 0.1
# The hook events the adapter registers; the recordings hold others too.
_REGISTERED_HOOKS = ("SessionStart", "PreToolUse", "PostToolUse")


class Recording:
    """One recorded session, split into its turns; a test changes it before the replay."""

    def __init__(self, name: str) -> None:
        directory = STREAMS / name
        self.events = [
            _rows(path) for path in sorted(directory.glob("turn*.events.jsonl"))
        ]
        turns = len(self.events)
        hooks = [
            row for row in _rows(directory / "hooks.jsonl")
            if row["hook_event_name"] in _REGISTERED_HOOKS
        ]
        self.hooks = _split(hooks, turns, lambda row: row["hook_event_name"] == "SessionStart")
        self.telemetry = _split(_rows(directory / "telemetry.jsonl"), turns,
                                lambda row: row["event.name"] == "codex.conversation_starts")
        self.rollout = _split(_rows(directory / "rollout.jsonl"), turns,
                              lambda row: row["type"] == "turn_context")
        # Set to make a process end with this exit code although its turn has not ended.
        self.exits_without_end: int | None = None
        self.thread_id: str = self.events[0][0]["thread_id"]

    def configured_for(self, layer: str) -> Recording:
        """Make the recorded start reports those of a session the adapter runs in ``layer``.

        The recordings were made with other sandbox settings, and the scripted ones without
        telemetry.
        """
        sandbox = "read-only" if layer == "trigger" else "danger-full-access"
        for reports in self.telemetry:
            if not any(r["event.name"] == "codex.conversation_starts" for r in reports):
                reports.insert(0, {
                    "event.name": "codex.conversation_starts",
                    "event.timestamp": "2026-11-26T14:00:00.000Z",
                    "conversation.id": self.thread_id, "model": AGENT.model,
                    "auth_mode": "Chatgpt", "approval_policy": "never", "mcp_servers": "",
                })
            for report in reports:
                if report["event.name"] == "codex.conversation_starts":
                    report["sandbox_policy"] = sandbox
        return self

    def skill_text(self) -> str:
        """The skill file as the recorded agent read it; a stand-in where nothing was read."""
        for turn in self.hooks:
            for row in turn:
                response = row.get("tool_response")
                if isinstance(response, str) and response.startswith("---"):
                    return response
        return (
            "---\nname: sec-rag\ndescription: stand-in\n---\n\n"
            "A line of the stand-in skill that no recorded output holds.\n"
        )

    def command_items(self, turn: int = 0) -> list[dict]:
        return [
            event["item"] for event in self.events[turn]
            if event.get("item", {}).get("type") == "command_execution"
        ]


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def _split(rows: list[dict], turns: int, starts_turn) -> list[list[dict]]:
    parts: list[list[dict]] = [[] for _ in range(turns)]
    turn = -1
    for row in rows:
        if starts_turn(row):
            turn += 1
        parts[max(turn, 0)].append(row)
    return parts


class FakeClock:
    def __init__(self) -> None:
        self.seconds = 0.0

    def clock(self) -> Clock:
        start = datetime(2026, 11, 26, 14, 0, tzinfo=UTC)
        return Clock(
            now=lambda: start + timedelta(seconds=self.seconds),
            monotonic=lambda: self.seconds,
            sleep=self.advance,
        )

    def advance(self, seconds: float) -> None:
        self.seconds += seconds


class FakeProcess:
    """Emits one turn of a recording: each read performs what Codex did before that line."""

    def __init__(self, recording: Recording, turn: int, codex_home: Path, arguments, clock) -> None:
        self._steps = _steps(recording, turn)
        self._codex_home = codex_home
        self._thread_id = recording.thread_id
        self._endpoint = next(
            a.split('endpoint="')[1].split('"')[0] for a in arguments
            if a.startswith("otel.exporter=")
        )
        self._clock = clock
        kinds = [event.get("type") for event in recording.events[turn]]
        # A recording without an end of the turn was made of a process that was still running.
        ended = "turn.completed" in kinds or "turn.failed" in kinds
        self._ends = ended or recording.exits_without_end is not None
        self._code = recording.exits_without_end
        if ended:
            self._code = 1 if "turn.failed" in kinds else 0
        self.output_ended = False
        self.closed = False
        self.denials: list[str] = []

    def exit_code(self) -> int | None:
        return self._code if self.output_ended else None

    def close(self) -> None:
        self.closed = True

    def read_line(self, wait_seconds: float) -> OutputLine | None:
        if self.closed:
            return None
        while self._steps:
            kind, value = self._steps.pop(0)
            self._clock.seconds += _LINE_SECONDS / 10
            if kind == "stream":
                self._clock.seconds += _LINE_SECONDS
                return OutputLine(json.dumps(value), self._clock.clock().now())
            self._perform(kind, value)
        if self._ends:
            self.output_ended = True
        else:
            self._clock.advance(wait_seconds)
        return None

    def _perform(self, kind: str, row: dict) -> None:
        if kind == "hook":
            event = {k: v for k, v in row.items() if k not in ("_t", "_denied")}
            answer = hook_script.handle(
                self._codex_home / HOOKS_DIRECTORY, event, self._clock.clock().now().timestamp()
            )
            if answer is not None:
                self.denials.append(row["tool_name"])
        elif kind == "telemetry":
            _post(self._endpoint, row)
        else:
            directory = self._codex_home / "sessions" / "2026" / "11" / "26"
            directory.mkdir(parents=True, exist_ok=True)
            with open(directory / f"rollout-x-{self._thread_id}.jsonl", "ab") as file:
                file.write((json.dumps(row) + "\n").encode("utf-8"))


def _steps(recording: Recording, turn: int) -> list[tuple[str, dict]]:
    """The lines of the stream with the hook events, telemetry and session records between them."""
    hooks = list(recording.hooks[turn])
    reports = list(recording.telemetry[turn])
    events = recording.events[turn]
    steps: list[tuple[str, dict]] = []

    def hooks_until(name: str) -> None:
        while hooks:
            row = hooks.pop(0)
            steps.append(("hook", row))
            if row["hook_event_name"] == name:
                break

    def all_reports() -> None:
        steps.extend(("telemetry", report) for report in reports)
        reports.clear()

    if hooks and hooks[0]["hook_event_name"] == "SessionStart":
        hooks_until("SessionStart")
    if reports and reports[0]["event.name"] == "codex.conversation_starts":
        steps.append(("telemetry", reports.pop(0)))
    for position, event in enumerate(events):
        item = event.get("item", {})
        kind = event.get("type", "")
        following = events[position + 1].get("type", "") if position + 1 < len(events) else ""
        if item.get("type") == "command_execution":
            if kind == "item.started":
                hooks_until("PreToolUse")
                all_reports()
            else:
                hooks_until("PostToolUse")
        if kind.startswith("turn.") and kind != "turn.started" or (
            item.get("type") == "agent_message" and following == "turn.completed"
        ):
            hooks_until("(all)")
            all_reports()
            steps.extend(("rollout", row) for row in recording.rollout[turn])
            recording_rows = len(recording.rollout[turn])
            if recording_rows:
                steps.append(("rolled", {}))
        steps.append(("stream", event))
    hooks_until("(all)")
    all_reports()
    # The session file is written once, whichever point reached it first.
    if not any(kind == "rolled" for kind, _ in steps):
        steps.extend(("rollout", row) for row in recording.rollout[turn])
    return _once(steps)


def _once(steps: list[tuple[str, dict]]) -> list[tuple[str, dict]]:
    seen: set[int] = set()
    result = []
    for kind, value in steps:
        if kind == "rolled":
            continue
        if kind == "rollout":
            if id(value) in seen:
                continue
            seen.add(id(value))
        result.append((kind, value))
    return result


def _post(endpoint: str, report: dict) -> None:
    attributes = [{"key": k, "value": {"stringValue": v}} for k, v in report.items()]
    attributes.append({"key": "user.email", "value": {"stringValue": "somebody@example.test"}})
    body = {"resourceLogs": [{"scopeLogs": [{"logRecords": [{"attributes": attributes}]}]}]}
    request = urllib.request.Request(
        endpoint, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    opener.open(request, timeout=10).read()


class FakeCodex:
    def __init__(self, recording: Recording, clock: FakeClock) -> None:
        # One recording per attempt of the session; the last one serves any further attempt.
        self.recordings = [recording]
        self.clock = clock
        self.homes: list[str] = []
        self.starts: list[dict] = []
        self.processes: list[FakeProcess] = []
        self.loadout_calls: list[list[str]] = []
        self.mcp_servers: tuple[str, ...] = ()
        # Names under which skills are listed instead of their directory names.
        self.listed_names: dict[str, str] = {}
        self.ignores_disabling = False
        self.during_turn = None  # called with the turn's number and environment variables

    def loadout(self, options, working_directory, environment) -> Loadout:
        self.loadout_calls.append(list(options))
        home = Path(environment["CODEX_HOME"])
        disabled = any(
            option.startswith("skills.config=") and HOST_SKILL in option for option in options
        )
        skills = [
            ListedSkill(
                self.listed_names.get(path.parent.name, path.parent.name), str(path), True
            )
            for path in sorted((home / "skills").glob("*/SKILL.md"))
        ]
        skills.append(ListedSkill("notes", HOST_SKILL, self.ignores_disabling or not disabled))
        return Loadout(tuple(skills), self.mcp_servers)

    def start(self, arguments, working_directory, environment, user_message, error_log):
        home = environment["CODEX_HOME"]
        if home not in self.homes:
            self.homes.append(home)
        turn = sum(start["environment"]["CODEX_HOME"] == home for start in self.starts)
        self.starts.append({
            "arguments": list(arguments), "working_directory": working_directory,
            "environment": dict(environment), "message": user_message,
        })
        if self.during_turn:
            self.during_turn(turn, environment)
        recording = self.recordings[min(self.homes.index(home), len(self.recordings) - 1)]
        process = FakeProcess(recording, turn, Path(home), arguments, self.clock)
        self.processes.append(process)
        return process


class ScriptedUser:
    """Sends the replies one after another; the number sent is taken from the turns."""

    def __init__(self, *replies: str) -> None:
        self.replies = replies
        self.seen: list[tuple] = []  # the turns of each call
        self.before_answer = lambda turns: None

    def follow_up(self, turns):
        self.seen.append(turns)
        self.before_answer(turns)
        sent = len(turns) - 1
        if sent < len(self.replies):
            return FollowUp("question", self.replies[sent])
        return FollowUp("answer", None)

    def answer_questions(self, turns, questions):
        raise AssertionError("a question of Codex ends its turn")


def make_login(directory: Path, access: str = ACCESS_TOKEN) -> CodexLogin:
    directory.mkdir(exist_ok=True)
    (directory / "auth.json").write_text(
        json.dumps({
            "auth_mode": "chatgpt", "OPENAI_API_KEY": None,
            "tokens": {"access_token": access, "refresh_token": REFRESH_TOKEN},
            "last_refresh": "2026-11-26T00:00:00Z",
        }),
        encoding="utf-8",
    )
    return CodexLogin(directory)


def _skill(directory: Path, text: str) -> Path:
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(text, encoding="utf-8")
    return directory


class Replay:
    """A recording, the fake that replays it and a session run against the fake."""

    def __init__(self, tmp_path: Path, name: str, layer: str, limits: SessionLimits = LIMITS):
        self.layer = layer
        self.recording = Recording(name).configured_for(layer)
        self.clock = FakeClock()
        self.codex = FakeCodex(self.recording, self.clock)
        self.login = make_login(tmp_path / "login")
        self.user: ScriptedUser | None = ScriptedUser()
        self.tmp_path = tmp_path
        self.limits = limits
        self.skill_text = self.recording.skill_text()
        # Skills beside the one under test, as {directory name: text of its SKILL.md}.
        self.distractors: dict[str, str] = {}
        self.environments: list = []
        # Changes each prepared environment before the session runs in it.
        self.change = lambda environment: environment
        # Called with each environment of a session that succeeded, before it is removed.
        self.inspect = lambda environment: None

    @contextmanager
    def prepare(self):
        """A new session environment, as the runner gives one to each attempt."""
        plugin = self.tmp_path / "plugin"
        if not plugin.exists():
            _skill(plugin / "skills" / "sec-rag", self.skill_text)
            for name, text in self.distractors.items():
                _skill(self.tmp_path / "distractors" / name, text)
        with session_environment(
            CodexCredential(self.login.directory),
            client=InstalledClient(self.tmp_path / "launcher", "0.0.0"),
            plugin_directory=plugin,
            service=None,
            distractor_skills=[self.tmp_path / "distractors" / n for n in self.distractors],
            parent_directory=self.tmp_path / "sessions",
            parent_environment={
                "SystemRoot": "C:\\Windows",
                "PATHEXT": ".EXE",
                "ProgramFiles": "C:\\Program Files",
                "OPENAI_API_KEY": "a-key-of-the-user",
            },
        ) as environment:
            environment = self.change(environment)
            self.environments.append(environment)
            yield environment
            self.inspect(environment)

    def run(self):
        request = SessionRequest(
            run_id="run-1", case_id="B1", layer=self.layer, agent=AGENT, run_index=1,
            prompt="What does Harbor Shipping report?", limits=self.limits,
        )
        return run_session(
            request, prepare=self.prepare, login=self.login, user=self.user,
            codex=self.codex, clock=self.clock.clock(),
        )
