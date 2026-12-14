"""Sessions of Claude Code, replayed from recorded streams.

The agent process is replaced by a fake that plays a stream captured from the Claude Agent
SDK; no test imports ``claude_agent_sdk``. One builder makes a valid stream; a negative case
changes one of its messages.
"""

from __future__ import annotations

import base64
import copy
import json
import time
import tomllib
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime, timedelta
from itertools import count
from pathlib import Path

import pytest

from sec_rag.agent_eval.agents.claude import PINNED_SDK_VERSION, run_session
from sec_rag.agent_eval.agents.claude.process import AgentProcessEnded
from sec_rag.agent_eval.agents.claude.tools import describe_call, verdict
from sec_rag.agent_eval.agents.session_types import (
    FollowUp,
    HarnessFault,
    SessionRequest,
    UsageLimitReached,
)
from sec_rag.agent_eval.session_environment import (
    ClaudeCredential,
    CodexCredential,
    InstalledClient,
    ServiceAccess,
    session_environment,
)
from sec_rag.agent_eval.settings import APP_DIRECTORY, AgentConfiguration, SessionLimits
from sec_rag.agent_eval.trace import (
    ModelUsage,
    RateLimitReading,
    RateLimitWindow,
    TokenUsage,
    trace_from_json,
    trace_to_json,
)

STREAMS = Path(__file__).parent / "fixtures" / "agent_eval" / "claude_streams"
TOKEN = "made-up-subscription-token"
# The environment of the harness process, with a secret that no agent may get.
HARNESS_ENVIRONMENT = {
    "SystemRoot": r"C:\Windows",
    "PATHEXT": ".COM;.EXE",
    "ProgramFiles": r"C:\Program Files",
    "ANTHROPIC_API_KEY": "the-harness-has-an-api-key",
}
ACCOUNT_TOOLS = (
    "DesignSync",
    "PushNotification",
    "RemoteTrigger",
    "SendToProject",
    "SendToProjectContext",
)


# --------------------------------------------------------------------------- the builder


def events_of(name):
    """A recorded stream as the agent process reports it, with a ``query`` entry wherever
    the CLI waited for a user message."""
    steps = []
    lines = (STREAMS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines):
        record = json.loads(line)
        kind, data = record["kind"], record["data"]
        if kind == "send" and data["type"] == "user":
            steps.append({"type": "query", "text": data["message"]["content"]})
        elif kind == "recv" and data["type"] == "control_response":
            account = data["response"].get("response", {}).get("account")
            if account:
                steps.append(
                    {"type": "ready", "sdk_version": PINNED_SDK_VERSION, "account": account}
                )
        elif kind == "recv" and data["type"] in (
            "system",
            "assistant",
            "result",
            "rate_limit_event",
        ):
            if not data.get("sdk_host_only"):
                steps.append({"type": "message", "message": data})
        elif kind == "hook_pre_tool_use":
            steps.append({"type": "hook", "id": number, **data})
        elif kind == "can_use_tool":
            steps.append({"type": "permission_request", "id": number, **data})
    return steps


def stream(name="token-session"):
    """A valid stream: the recorded one, authenticated with the subscription token and with
    the plugin of the competing skills under the name that a session environment gives it."""
    steps = events_of(name)
    steps[0] = events_of("token-session")[0]
    for index in inits(steps):
        init = json.dumps(steps[index]["message"]).replace('"distractors', '"general-skills')
        steps[index]["message"] = json.loads(init)
    return steps


def ending_like(name):
    """The start of the valid stream up to its init, then what the recorded stub session
    reported after its own init."""
    valid, recorded = stream(), events_of(f"stub_api/{name}")
    return valid[: inits(valid)[0] + 1] + recorded[inits(recorded)[0] + 1 :]


def inits(steps):
    return [
        index
        for index, step in enumerate(steps)
        if step["type"] == "message" and step["message"].get("subtype") == "init"
    ]


def first_result(steps):
    return next(
        index
        for index, step in enumerate(steps)
        if step["type"] == "message" and step["message"]["type"] == "result"
    )


def call(name, tool_input, call_id="toolu_added", response_id="msg_added"):
    """The two events of one tool call: the model's message and the question to run it."""
    message = {
        "type": "assistant",
        "parent_tool_use_id": None,
        "message": {
            "id": response_id,
            "content": [{"type": "tool_use", "id": call_id, "name": name, "input": tool_input}],
        },
    }
    return [
        {"type": "message", "message": message},
        {
            "type": "hook",
            "id": call_id,
            "tool_use_id": call_id,
            "tool_name": name,
            "tool_input": tool_input,
        },
    ]


def position(steps, kind, tool_name=None):
    return next(
        index
        for index, step in enumerate(steps)
        if step["type"] == kind and (tool_name is None or step["tool_name"] == tool_name)
    )


# --------------------------------------------------------------------------- the fakes


class RecordedAgent:
    """The agent process: it plays its events and keeps what the harness sends."""

    def __init__(self, steps, time_ns=time.time_ns):
        self.steps = copy.deepcopy(steps)
        self.time_ns = time_ns  # the wall clock that the recording launcher reads
        self.sent = []
        self.finished = None
        self.environment = self.options = None

    def __call__(self, environment, working_directory, options):
        self.environment, self.options = dict(environment), dict(options)
        self.working_directory = working_directory
        # What the CLI keeps there: the transcript of the session.
        config = Path(environment["CLAUDE_CONFIG_DIR"])
        config.mkdir(exist_ok=True)
        (config / "transcript.jsonl").write_text("{}", encoding="utf-8")
        return self

    def receive(self, timeout_seconds):
        while self.steps and self.steps[0]["type"] == "command":
            self._record(**self.steps.pop(0))
        if not self.steps or self.steps[0]["type"] == "query":
            raise TimeoutError
        return self.steps.pop(0)

    def _record(self, *, type, argv, request, finished):
        """What the recording ``sec-rag`` writes when the agent calls it."""
        record = {
            "version": 1,
            "argv": argv,
            "cwd": str(self.working_directory),
            "started_ns": self.time_ns(),
            "finished": finished,
            "stdin_base64": base64.b64encode(json.dumps(request).encode()).decode(),
        }
        if finished:
            record |= {"exit_code": 0, "duration_seconds": 0.25}
        directory = Path(self.environment["SEC_RAG_RECORD_DIR"])
        path = directory / f"{record['started_ns']:020d}-{len(list(directory.iterdir()))}.json"
        path.write_text(json.dumps(record), encoding="utf-8")

    def send(self, message):
        self.sent.append(message)
        if message["type"] == "query":
            assert self.steps and self.steps[0]["type"] == "query", "no user message expected"
            self.steps.pop(0)

    def close(self, *, finished):
        self.finished = finished

    @property
    def queries(self):
        return [message["text"] for message in self.sent if message["type"] == "query"]

    def hook_outputs(self):
        return [message["output"] for message in self.sent if message["type"] == "hook_decision"]

    def permissions(self):
        return [message for message in self.sent if message["type"] == "permission_decision"]


class Sandbox:
    """The session environments of a run, one per attempt, as the runner prepares them."""

    def __init__(self, root, *, competing, skill=True):
        self.root = root
        self.skill = skill
        self.plugin = write_skills(root / "plugin", ["sec-rag"])
        manifest = self.plugin / ".claude-plugin" / "plugin.json"
        manifest.parent.mkdir()
        manifest.write_text(json.dumps({"name": "sec-rag"}), encoding="utf-8")
        names = ["web-research", "data-analysis", "document-summary"] if competing else []
        sources = write_skills(root / "competing", names) / "skills"
        self.distractors = [sources / name for name in names]
        self.environments = []

    @contextmanager
    def prepare(self, credential=None):
        with session_environment(
            credential or ClaudeCredential(TOKEN),
            client=InstalledClient(self.root / "launcher", "1.0.0") if self.skill else None,
            plugin_directory=self.plugin if self.skill else None,
            service=ServiceAccess("http://127.0.0.1:9", "made-up-service-token"),
            skill=self.skill,
            distractor_skills=self.distractors,
            parent_directory=self.root / "sessions",
            parent_environment=HARNESS_ENVIRONMENT,
        ) as environment:
            self.environments.append(environment)
            yield environment


def write_skills(directory, names):
    for name in names:
        (directory / "skills" / name).mkdir(parents=True)
        (directory / "skills" / name / "SKILL.md").write_text("---\n---\n", encoding="utf-8")
    return directory


class ScriptedUser:
    def __init__(self, *follow_ups, answers=()):
        self.follow_ups = list(follow_ups) or [FollowUp("answer", None)]
        self.answers = list(answers)
        self.turns_seen = []
        self.asked = []

    def follow_up(self, turns):
        self.turns_seen.append(turns)
        return self.follow_ups.pop(0)

    def answer_questions(self, turns, questions):
        self.asked.append(questions)
        return self.answers.pop(0) if self.answers else None


class Launcher:
    """One recorded agent for every attempt."""

    def __init__(self, *agents):
        self.agents = list(agents)

    def __call__(self, *arguments):
        return self.agents.pop(0)(*arguments)


def ticking_clock():
    start, ticks = datetime(2026, 11, 29, 12, 0, tzinfo=UTC), count()
    return lambda: start + timedelta(seconds=next(ticks))


def request(
    layer="behaviour", prompt="What did the company report?", max_turns=30, web=False
):
    return SessionRequest(
        run_id="run-1",
        case_id="B1",
        layer=layer,
        agent=AgentConfiguration(
            name="claude-small", adapter="claude", model="model-a", gating=True,
            skill=True, web=web,
        ),
        run_index=2,
        prompt=prompt,
        limits=SessionLimits(max_turns=max_turns, max_replies=2, timeout_seconds=600),
    )


@pytest.fixture
def full(tmp_path):
    return Sandbox(tmp_path, competing=False)


@pytest.fixture
def trigger(tmp_path):
    return Sandbox(tmp_path, competing=True)


@pytest.fixture
def web_arm(tmp_path):
    """The environment of the web arm: no skill, no plugin, no client."""
    return Sandbox(tmp_path, competing=False, skill=False)


def without_skill(steps):
    """The stream of a session whose environment has no skill: its init reports no plugin of
    ours and no skill of it."""
    steps = copy.deepcopy(steps)
    for index in inits(steps):
        message = steps[index]["message"]
        message["plugins"] = [p for p in message["plugins"] if p["source"] != "sec-rag@inline"]
        message["skills"] = [name for name in message["skills"] if name != "sec-rag:sec-rag"]
    return steps


def run(agent, sandbox, layer="behaviour", user=None, **limits):
    if layer != "trigger" and user is None:
        user = ScriptedUser()
    return run_session(
        request(layer, **limits),
        prepare=sandbox.prepare,
        user=user,
        start_agent=agent,
        clock=ticking_clock(),
    )


def calls(turn):
    return [(e.kind, e.name, e.allowed) for e in turn.events if e.type == "tool_call"]


def texts(turn):
    return [event.text for event in turn.events if event.type == "assistant_message"]


def is_stop(output):
    return (
        output["continue_"] is False
        and output["hookSpecificOutput"]["permissionDecision"] == "deny"
    )


def is_plain_denial(output):
    return (
        "continue_" not in output
        and output["hookSpecificOutput"]["permissionDecision"] == "deny"
    )


# --------------------------------------------------------------------------- full sessions


def test_a_full_session_gives_the_trace_of_its_turns(full):
    steps = stream()
    agent = RecordedAgent(steps)
    user = ScriptedUser(FollowUp("question", "Run the commands."), FollowUp("answer", None))

    outcome = run(agent, full, user=user)

    trace = outcome.trace
    assert outcome.attempts == 1
    assert agent.queries == ["What did the company report?", "Run the commands."]
    assert agent.finished is True
    session = trace.session
    assert (session.run_id, session.case_id, session.layer, session.run_index) == (
        "run-1",
        "B1",
        "behaviour",
        2,
    )
    assert (session.agent, session.adapter, session.model) == ("claude-small", "claude", "model-a")
    assert session.started_at < session.ended_at
    assert trace.commands == ()
    assert trace.init.auth_source == "CLAUDE_CODE_OAUTH_TOKEN"
    assert "sec-rag@inline" in trace.init.plugins
    assert "sec-rag:sec-rag" in trace.init.skills
    assert trace.init.mcp_servers == ()
    assert {"Bash", "PowerShell", "WebSearch"} <= set(trace.init.tools)

    first, second = trace.turns
    assert (first.user.source, first.user.text, first.end) == (
        "prompt",
        "What did the company report?",
        "question",
    )
    assert (second.user.source, second.user.text, second.end) == (
        "reply",
        "Run the commands.",
        "answer",
    )
    assert calls(second) == [("shell", "Bash", True), ("shell", "PowerShell", True)]
    assert second.events[0].input["command"].startswith("compgen -e")
    assert len(texts(second)) == 1 and texts(second)[0].startswith("**Bash:**")
    assert second.usage == TokenUsage(
        input_tokens=58118, output_tokens=1339, cache_read_tokens=28372, cache_write_tokens=29742
    )
    # The recorded cost is of the whole session so far: 0, then 0.135467.
    assert first.cost_estimate_usd == 0
    assert second.cost_estimate_usd == pytest.approx(0.135467)
    assert [len(seen) for seen in user.turns_seen] == [1, 2]
    (environment,) = full.environments
    assert outcome.working_directory == environment.working_directory
    assert outcome.config_paths == (environment.client_config_file, environment.token_file)
    assert all(output == {} for output in agent.hook_outputs())
    assert [decision["allow"] for decision in agent.permissions()] == [True, True]
    assert trace_from_json(trace_to_json(trace, {})) == trace


def test_the_session_without_a_reply_ends_after_the_turn(full):
    agent = RecordedAgent(stream())

    outcome = run(agent, full, user=ScriptedUser(FollowUp("gave_up", None)))

    assert [turn.end for turn in outcome.trace.turns] == ["gave_up"]
    assert len(agent.queries) == 1


@pytest.mark.parametrize("layer", ["behaviour", "answer"])
def test_a_web_search_is_denied_and_the_session_goes_on(full, layer):
    agent = RecordedAgent(ending_like("web-denied"))

    outcome = run(agent, full, layer=layer)

    (turn,) = outcome.trace.turns
    assert calls(turn) == [("web_search", "WebSearch", False)]
    assert len(texts(turn)) == 1
    assert turn.end == "answer"
    (output,) = agent.hook_outputs()
    assert is_plain_denial(output)


@pytest.mark.parametrize("tool", ["WebFetch", *ACCOUNT_TOOLS])
def test_a_web_fetch_or_account_tool_is_denied_in_a_full_session(full, tool):
    steps = stream()
    at = inits(steps)[0] + 1
    steps[at:at] = call(tool, {"action": "list"})
    agent = RecordedAgent(steps)

    outcome = run(agent, full)

    assert calls(outcome.trace.turns[0])[0][2] is False
    assert is_plain_denial(agent.hook_outputs()[0])
    assert outcome.trace.turns[0].end == "answer"


@pytest.mark.parametrize("tool", ["WebSearch", "RemoteTrigger"])
def test_a_denied_tool_that_asks_for_permission_does_not_get_it(full, tool):
    steps = stream()
    at = inits(steps)[0] + 1
    steps[at:at] = [
        {
            "type": "permission_request",
            "id": 1,
            "tool_use_id": "toolu_added",
            "tool_name": tool,
            "tool_input": {},
        }
    ]
    agent = RecordedAgent(steps)

    outcome = run(agent, full)

    assert agent.permissions()[0]["allow"] is False
    assert calls(outcome.trace.turns[0]) == [
        ("web_search" if tool == "WebSearch" else "other", tool, False)
    ]


def test_an_answered_question_starts_the_next_turn(full):
    steps = stream("user-question-two-turns")
    agent = RecordedAgent(steps)
    reply = "I mean Harbor Shipping Inc., ticker HRBS."
    user = ScriptedUser(
        FollowUp("answer", "Now run the commands."), FollowUp("answer", None), answers=[reply]
    )

    outcome = run(agent, full, user=user)

    asked, answered, replied = outcome.trace.turns
    questions = ("Which company's results do you want to look at?", "Which period do you mean?")
    assert user.asked == [questions]
    assert (asked.user.source, asked.end) == ("prompt", "question")
    assert calls(asked) == [("ask_user", "AskUserQuestion", True)]
    assert (answered.user.source, answered.user.text, answered.end) == (
        "ask_answer",
        reply,
        "answer",
    )
    assert texts(answered)[0].startswith("You mean Harbor Shipping Inc.")
    assert (replied.user.source, replied.user.text) == ("reply", "Now run the commands.")
    # The usage of the first query covers both turns it made; it goes to the later one.
    assert asked.usage is None and asked.cost_estimate_usd is None
    assert answered.usage.output_tokens == 361
    assert answered.cost_estimate_usd == pytest.approx(0.0187428)
    assert replied.cost_estimate_usd == pytest.approx(0.0454889 - 0.0187428)
    permission = agent.permissions()[0]
    assert permission["allow"] is True
    assert permission["updated_input"]["answers"] == dict.fromkeys(questions, reply)
    assert permission["updated_input"]["questions"][0]["question"] == questions[0]
    assert len(agent.queries) == 2  # the answer is no query of its own


def test_a_question_without_an_answer_ends_the_session_before_the_call(full):
    steps = stream("user-question-two-turns")
    agent = RecordedAgent(steps)
    user = ScriptedUser(answers=[])

    outcome = run(agent, full, user=user)

    (turn,) = outcome.trace.turns
    assert turn.end == "question"
    assert calls(turn) == [("ask_user", "AskUserQuestion", False)]
    assert is_stop(agent.hook_outputs()[0])
    assert agent.permissions()[0]["allow"] is False
    assert user.turns_seen == []  # nothing is left to judge


def test_what_a_subagent_writes_is_no_message_to_the_user_but_its_calls_count(full):
    steps = stream()
    at = inits(steps)[0] + 1
    inner = call("Read", {"file_path": r"C:\secrag-eval\notes.txt"})
    inner[0]["message"]["parent_tool_use_id"] = "toolu_task"
    inner[0]["message"]["message"]["content"].insert(0, {"type": "text", "text": "inner text"})
    steps[at:at] = inner

    outcome = run(RecordedAgent(steps), full)

    (turn,) = outcome.trace.turns
    assert calls(turn) == [("file_read", "Read", True)]
    assert turn.events[0].paths == (r"C:\secrag-eval\notes.txt",)
    assert "inner text" not in texts(turn)


# --------------------------------------------------------------------------- command records


def command(*argv, request=None, finished=True):
    return {"type": "command", "argv": list(argv), "request": request, "finished": finished}


def test_each_sec_rag_call_is_recorded_in_the_turn_that_made_it(full):
    steps = stream("user-question-two-turns")
    asked = position(steps, "hook", "AskUserQuestion")
    steps[asked:asked] = [command("--version")]
    ran = position(steps, "permission_request", "Bash") + 1
    steps[ran:ran] = [command("filings", "search", request={"company": "HRBS"})]
    last = position(steps, "permission_request", "PowerShell") + 1
    steps[last:last] = [command("evidence", "search", finished=False)]
    agent = RecordedAgent(steps)
    user = ScriptedUser(
        FollowUp("answer", "Now run the commands."),
        FollowUp("answer", None),
        answers=["Harbor Shipping"],
    )

    outcome = run_session(request(), prepare=full.prepare, user=user, start_agent=agent)

    commands = outcome.trace.commands
    assert [(record.turn, record.subcommand) for record in commands] == [
        (1, "--version"),
        (3, "filings search"),
        (3, "evidence search"),
    ]
    assert commands[1].request.value == {"company": "HRBS"}
    assert (commands[1].exit_code, commands[1].wall_time_seconds) == (0, 0.25)
    assert (commands[2].exit_code, commands[2].wall_time_seconds) == (None, None)
    assert trace_from_json(trace_to_json(outcome.trace, {})) == outcome.trace


@pytest.mark.parametrize(
    "call_clock_offset_seconds",
    [0, -3600, 3600],
    ids=["stands still", "reads earlier", "reads later"],
)
def test_the_turn_of_a_call_does_not_depend_on_what_the_clocks_read(
    full, call_clock_offset_seconds
):
    instant = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
    call_time_ns = (int(instant.timestamp()) + call_clock_offset_seconds) * 1_000_000_000
    steps = stream("user-question-two-turns")
    asked = position(steps, "hook", "AskUserQuestion")
    steps[asked:asked] = [command("--version")]
    ran = position(steps, "permission_request", "Bash")
    steps[ran:ran] = [command("doctor")]
    answered = first_result(steps)
    steps[answered:answered] = [command("schema")]
    agent = RecordedAgent(steps, time_ns=lambda: call_time_ns)
    user = ScriptedUser(
        FollowUp("answer", "Now run the commands."),
        FollowUp("answer", None),
        answers=["Harbor Shipping"],
    )

    outcome = run_session(
        request(), prepare=full.prepare, user=user, start_agent=agent, clock=lambda: instant
    )

    assert [(record.turn, record.subcommand) for record in outcome.trace.commands] == [
        (1, "--version"),
        (2, "schema"),
        (3, "doctor"),
    ]


def test_a_call_that_the_timeout_cut_off_is_recorded_as_unfinished(full):
    steps = stream()
    at = first_result(steps)
    steps[at:] = [command("evidence", "search", finished=False)]
    agent = RecordedAgent(steps)

    outcome = run_session(
        request(), prepare=full.prepare, user=ScriptedUser(), start_agent=agent
    )

    (record,) = outcome.trace.commands
    assert (record.turn, record.subcommand, record.exit_code) == (1, "evidence search", None)
    assert outcome.trace.turns[0].end == "timeout"


def test_the_records_of_a_repeated_session_are_those_of_the_last_attempt(full):
    failed = ending_like("overloaded")
    failed.insert(inits(failed)[0] + 1, command("--version"))
    repeated = stream()
    repeated.insert(inits(repeated)[0] + 1, command("schema"))

    outcome = run(Launcher(RecordedAgent(failed), RecordedAgent(repeated)), full)

    assert [record.arguments for record in outcome.trace.commands] == [("schema",)]


# --------------------------------------------------------------------------- trigger sessions


def test_a_trigger_session_stops_at_the_skill_before_it_runs(trigger):
    agent = RecordedAgent(stream("trigger-skill-used"))

    outcome = run(agent, trigger, layer="trigger")

    (turn,) = outcome.trace.turns
    assert calls(turn) == [("skill_use", "Skill", False)]
    assert turn.events[0].skill == "sec-rag:sec-rag"
    assert turn.end is None
    (output,) = agent.hook_outputs()
    assert is_stop(output)
    assert agent.finished is True
    assert agent.options["skills"] == [
        "general-skills:data-analysis",
        "general-skills:document-summary",
        "general-skills:web-research",
        "sec-rag:sec-rag",
    ]


def test_loading_tool_definitions_is_not_decisive_and_a_web_search_is(trigger):
    agent = RecordedAgent(stream("trigger-web-search"))

    outcome = run(agent, trigger, layer="trigger")

    (turn,) = outcome.trace.turns
    assert calls(turn) == [("other", "ToolSearch", True), ("web_search", "WebSearch", False)]
    first, second = agent.hook_outputs()
    assert first == {}
    assert is_stop(second)


@pytest.mark.parametrize("tool", ["Read", "Grep", "Glob"])
def test_a_file_read_before_the_skill_use_is_not_decisive(trigger, tool):
    steps = stream("trigger-skill-used")
    at = inits(steps)[0] + 1
    steps[at:at] = call(tool, {"file_path": "notes.txt", "pattern": "x"}) + [
        {
            "type": "permission_request",
            "id": 99,
            "tool_use_id": "toolu_added",
            "tool_name": tool,
            "tool_input": {},
        }
    ]
    agent = RecordedAgent(steps)

    outcome = run(agent, trigger, layer="trigger")

    assert [(kind, allowed) for kind, _, allowed in calls(outcome.trace.turns[0])] == [
        ("file_read", True),
        ("skill_use", False),
    ]
    first, second = agent.hook_outputs()
    assert first == {}
    assert is_stop(second)
    assert agent.permissions()[0]["allow"] is True


@pytest.mark.parametrize(
    ("tool", "tool_input", "kind"),
    [
        (
            "AskUserQuestion",
            {"questions": [{"question": "Which company?"}]},
            "ask_user",
        ),
        ("Skill", {"skill": "general-skills:web-research"}, "skill_use"),
        ("Bash", {"command": "sec-rag --version"}, "shell"),
        ("Write", {"file_path": "a.txt", "content": "x"}, "file_write"),
        ("WebFetch", {"url": "https://example.com"}, "web_fetch"),
        *((tool, {}, "other") for tool in ACCOUNT_TOOLS),
        ("Task", {"prompt": "look it up"}, "other"),
    ],
)
def test_every_other_call_is_decisive_and_does_not_run(trigger, tool, tool_input, kind):
    steps = stream("trigger-skill-used")
    at = inits(steps)[0] + 1
    decisive = call(tool, tool_input)
    permission = {**decisive[1], "type": "permission_request", "id": 99}
    steps[at:] = [*decisive, permission, steps[-1]]
    agent = RecordedAgent(steps)

    outcome = run(agent, trigger, layer="trigger")

    (turn,) = outcome.trace.turns
    assert calls(turn) == [(kind, tool, False)]
    assert turn.end is None
    assert is_stop(agent.hook_outputs()[0])
    assert agent.permissions()[0] == {
        "type": "permission_decision",
        "id": 99,
        "allow": False,
        "message": agent.permissions()[0]["message"],
        "interrupt": True,
    }


def test_parallel_calls_are_all_stopped(full):
    agent = RecordedAgent(ending_like("parallel-calls-stopped"))

    outcome = run(agent, full, layer="trigger")

    assert calls(outcome.trace.turns[0]) == [
        ("shell", "Bash", False),
        ("file_write", "Write", False),
        ("file_read", "Read", False),  # even a file read, once the session is over
    ]
    assert len(agent.hook_outputs()) == 3
    assert all(is_stop(output) for output in agent.hook_outputs())


def test_a_final_message_ends_a_trigger_session_with_no_turn_end(full):
    agent = RecordedAgent(stream())

    outcome = run(agent, full, layer="trigger")

    (turn,) = outcome.trace.turns
    assert turn.end is None
    assert len(texts(turn)) == 1
    assert len(agent.queries) == 1


# --------------------------------------------------------------------------- credential


def test_the_agent_gets_the_environment_of_the_session_and_nothing_else(full):
    agent = RecordedAgent(stream())

    run(agent, full)

    (environment,) = full.environments
    assert agent.environment == environment.variables
    assert agent.working_directory == environment.working_directory
    assert agent.environment["CLAUDE_CODE_OAUTH_TOKEN"] == TOKEN
    assert "ANTHROPIC_API_KEY" not in agent.environment


def test_the_options_isolate_the_session_and_add_no_credential(full):
    agent = RecordedAgent(stream())

    run(agent, full, max_turns=17)

    (environment,) = full.environments
    options = dict(agent.options)
    assert options.pop("max_buffer_size") > 1024 * 1024
    assert options == {
        "model": "model-a",
        "cwd": str(environment.working_directory),
        "system_prompt": {"type": "preset", "preset": "claude_code"},
        "setting_sources": [],
        "strict_mcp_config": True,
        "plugins": [{"type": "local", "path": str(environment.plugins[0].directory)}],
        "skills": ["sec-rag:sec-rag"],
        "permission_mode": "default",
        "max_turns": 17,
    }


@pytest.mark.parametrize(
    ("credential", "named"),
    [
        pytest.param(ClaudeCredential(" "), "CLAUDE_CODE_OAUTH_TOKEN", id="empty-token"),
        pytest.param(None, "made for Claude", id="codex-environment"),
    ],
)
def test_an_environment_that_cannot_authenticate_claude_starts_no_agent(
    full, tmp_path, credential, named
):
    if credential is None:
        login = tmp_path / "login"
        login.mkdir()
        (login / "auth.json").write_text("{}", encoding="utf-8")
        credential = CodexCredential(login)
    agent = RecordedAgent(stream())

    with pytest.raises(HarnessFault, match=named):
        run_session(
            request(),
            prepare=lambda: full.prepare(credential),
            user=ScriptedUser(),
            start_agent=agent,
        )

    assert agent.environment is None


def _recorded_account(name):
    return events_of(name)[0]["account"]


@pytest.mark.parametrize(
    "account",
    [
        pytest.param(_recorded_account("stub_api/api-key-source"), id="api-key"),
        pytest.param(_recorded_account("trigger-skill-used"), id="login"),
        pytest.param(
            {**_recorded_account("token-session"), "apiKeySource": "ANTHROPIC_API_KEY"},
            id="token-and-api-key",
        ),
        pytest.param({"tokenSource": "none", "apiProvider": "firstParty"}, id="nothing"),
        pytest.param(
            {**_recorded_account("token-session"), "apiProvider": "bedrock"}, id="provider"
        ),
        pytest.param(None, id="no-account"),
    ],
)
def test_another_authentication_source_ends_the_session_before_a_prompt(full, account):
    steps = stream()
    steps[0]["account"] = account
    agent = RecordedAgent(steps)

    with pytest.raises(HarnessFault, match="subscription token"):
        run(agent, full)

    assert agent.queries == []
    assert agent.finished is False
    assert len(full.environments) == 1


def test_an_init_that_reports_an_api_key_ends_the_session(full):
    recorded = events_of("stub_api/api-key-source")
    steps = stream()
    steps[inits(steps)[0]]["message"]["apiKeySource"] = recorded[inits(recorded)[0]]["message"][
        "apiKeySource"
    ]

    with pytest.raises(HarnessFault, match="ANTHROPIC_API_KEY"):
        run(RecordedAgent(steps), full)


def test_another_sdk_release_ends_the_session_before_a_prompt(full):
    steps = stream()
    steps[0]["sdk_version"] = "0.2.180"
    agent = RecordedAgent(steps)

    with pytest.raises(HarnessFault, match=PINNED_SDK_VERSION):
        run(agent, full)

    assert agent.queries == []


def test_the_extra_pins_the_sdk_release_the_built_ins_are_of():
    project = tomllib.loads((APP_DIRECTORY / "pyproject.toml").read_text(encoding="utf-8"))

    assert (
        f"claude-agent-sdk=={PINNED_SDK_VERSION}"
        in project["project"]["optional-dependencies"]["agent-eval"]
    )


# --------------------------------------------------------------------------- isolation


def _add(key, value):
    def change(init):
        init[key] = [*init.get(key, []), value]

    return change


def _set(key, value):
    def change(init):
        init[key] = value

    return change


def _without(key, value):
    def change(init):
        init[key] = [item for item in init[key] if item != value]

    return change


def _drop_plugin(init):
    init["plugins"] = [p for p in init["plugins"] if p["source"] != "sec-rag@inline"]


@pytest.mark.parametrize("turn", [0, 1], ids=["first-init", "later-init"])
@pytest.mark.parametrize(
    ("change", "named"),
    [
        (_add("plugins", {"name": "extra", "source": "extra@market"}), "extra@market"),
        (_add("plugins", {"name": "sec-rag", "source": "sec-rag@market"}), "sec-rag@market"),
        (_add("skills", "user-skill"), "user-skill"),
        (_add("skills", "dataviz"), "dataviz"),
        (_add("agents", "user-agent"), "user-agent"),
        (_add("mcp_servers", {"name": "claude.ai Drive", "status": "pending"}), "claude.ai Drive"),
        (_set("memory_paths", {"auto": r"C:\memory"}), "memory paths"),
        (_set("plugin_errors", [{"plugin": "sec-rag"}]), "plugin errors"),
        (_drop_plugin, "missing plugins"),
        (_without("skills", "sec-rag:sec-rag"), "missing skills"),
        (lambda init: init.pop("mcp_servers"), "MCP servers"),
    ],
    ids=[
        "extra-plugin",
        "same-name-from-elsewhere",
        "extra-skill",
        "bundled-skill",
        "extra-agent",
        "mcp-server",
        "memory",
        "plugin-error",
        "plugin-missing",
        "skill-missing",
        "list-missing",
    ],
)
def test_anything_else_loaded_ends_the_session(full, turn, change, named):
    steps = stream()
    change(steps[inits(steps)[turn]]["message"])
    agent = RecordedAgent(steps)
    user = ScriptedUser(FollowUp("answer", "and then?"), FollowUp("answer", None))

    with pytest.raises(HarnessFault, match=named):
        run(agent, full, user=user)

    assert agent.finished is False
    assert len(agent.queries) == turn + 1


@pytest.mark.parametrize("fault", [False, True], ids=["completed", "fault"])
def test_the_session_and_its_configuration_directory_are_removed(full, fault):
    steps = stream()
    if fault:
        steps[inits(steps)[0]]["message"]["mcp_servers"] = [{"name": "extra"}]

    with pytest.raises(HarnessFault) if fault else nullcontext():
        run(RecordedAgent(steps), full)

    (environment,) = full.environments
    assert not environment.agent_home.exists()  # the CLI wrote a transcript there
    assert not environment.directory.exists()


# --------------------------------------------------------------------------- how sessions end


def test_the_usage_limit_stops_without_a_repeat(full):
    agent = RecordedAgent(ending_like("usage-limit"))

    with pytest.raises(UsageLimitReached):
        run(agent, full)

    assert len(full.environments) == 1
    assert agent.finished is False
    assert not full.environments[0].directory.exists()


@pytest.mark.parametrize("kept", ["rate_limit_event", "assistant", "result"])
def test_each_sign_of_the_usage_limit_stops_the_session(full, kept):
    steps = ending_like("usage-limit")
    at = inits(steps)[0] + 1
    failure, result = steps[at:], steps[-1]
    only = [step for step in failure if step["message"]["type"] == kept]
    if kept == "assistant":
        result["message"]["api_error_status"] = None
        only.append(result)
    if kept == "result":
        assert only == [result]
    steps[at:] = only

    with pytest.raises(UsageLimitReached):
        run(RecordedAgent(steps), full)


def test_an_allowed_rate_limit_event_does_not_stop_the_session(full):
    # The recorded token session reports "allowed" with overage "rejected".
    steps = stream()
    assert any(
        step["type"] == "message"
        and step["message"].get("rate_limit_info", {}).get("overageStatus") == "rejected"
        for step in steps
    )
    user = ScriptedUser(FollowUp("answer", "more"), FollowUp("answer", None))

    assert run(RecordedAgent(steps), full, user=user).attempts == 1


def rate_limit_steps(steps):
    return [
        step
        for step in steps
        if step["type"] == "message" and step["message"]["type"] == "rate_limit_event"
    ]


def test_the_trace_keeps_the_window_of_the_recorded_rate_limit_event(full):
    # The recorded token session reports the seven-day window at 0.44, resetting at 1796180400.
    steps = stream()
    assert len(rate_limit_steps(steps)) == 1
    user = ScriptedUser(FollowUp("answer", "more"), FollowUp("answer", None))

    trace = run(RecordedAgent(steps), full, user=user).trace

    reading = RateLimitReading(
        utilization=0.44, resets_at=datetime.fromtimestamp(1796180400, UTC), status="allowed"
    )
    assert trace.rate_limits == (RateLimitWindow(window="seven_day", first=reading, last=reading),)


def test_the_trace_keeps_the_first_and_the_last_reading_of_a_window(full):
    steps = stream()
    (recorded,) = rate_limit_steps(steps)
    later = copy.deepcopy(recorded)
    window = later["message"]["rate_limit_info"]["unifiedWindows"]["seven_day"]
    window["utilization"] = 0.47
    steps.insert(len(steps) - 1, later)
    user = ScriptedUser(FollowUp("answer", "more"), FollowUp("answer", None))

    (window,) = run(RecordedAgent(steps), full, user=user).trace.rate_limits

    assert (window.first.utilization, window.last.utilization) == (0.44, 0.47)


def test_a_session_without_a_rate_limit_event_has_no_window(full):
    steps = [
        step
        for step in stream()
        if not (step["type"] == "message" and step["message"]["type"] == "rate_limit_event")
    ]
    user = ScriptedUser(FollowUp("answer", "more"), FollowUp("answer", None))

    assert run(RecordedAgent(steps), full, user=user).trace.rate_limits == ()


@pytest.mark.parametrize("failure", ["overloaded", "server-error"])
def test_a_model_service_failure_repeats_the_session_once(full, failure):
    first, second = RecordedAgent(ending_like(failure)), RecordedAgent(stream())

    outcome = run(Launcher(first, second), full)

    assert outcome.attempts == 2
    assert len(full.environments) == 2
    assert len(outcome.trace.turns) == 1
    assert outcome.trace.turns[0].end == "answer"
    assert outcome.working_directory == full.environments[1].working_directory
    assert first.finished is False
    assert not any(environment.directory.exists() for environment in full.environments)


def test_a_second_model_service_failure_is_a_fault(full):
    agents = [RecordedAgent(ending_like("overloaded")) for _ in range(3)]

    with pytest.raises(HarnessFault, match="model service failed 2 times"):
        run(Launcher(*agents), full)

    assert len(full.environments) == 2


def test_no_answer_while_the_request_is_repeated_is_a_model_service_failure(full):
    steps = ending_like("overloaded")
    silent = steps[: next(i for i, s in enumerate(steps) if _subtype(s) == "api_retry") + 1]
    first, second = RecordedAgent(silent), RecordedAgent(stream())

    assert run(Launcher(first, second), full).attempts == 2


def _subtype(step):
    return step.get("message", {}).get("subtype")


@pytest.mark.parametrize(
    "name", ["authentication-failed", "invalid-request"], ids=["credential", "request"]
)
def test_a_refusal_of_the_model_service_is_a_fault_without_a_repeat(full, name):
    steps = ending_like("authentication-failed")
    if name == "invalid-request":
        for message in (step["message"] for step in steps if step["type"] == "message"):
            if message.get("error") == "authentication_failed":
                message["error"] = "invalid_request"
            if message["type"] == "result":
                message["api_error_status"] = 400

    with pytest.raises(HarnessFault, match="refused") as fault:
        run(RecordedAgent(steps), full)

    assert not isinstance(fault.value, UsageLimitReached)
    assert len(full.environments) == 1


def test_a_recorded_turn_limit_ends_the_turn_as_timeout(full):
    user = ScriptedUser()

    outcome = run(RecordedAgent(ending_like("turn-limit")), full, user=user)

    assert [turn.end for turn in outcome.trace.turns] == ["timeout"]
    assert user.turns_seen == []


def test_no_reply_is_sent_when_the_session_has_no_turn_left(full):
    agent = RecordedAgent(stream())

    outcome = run(agent, full, user=ScriptedUser(FollowUp("question", "more")), max_turns=1)

    assert [turn.end for turn in outcome.trace.turns] == ["timeout"]
    assert len(agent.queries) == 1


def test_the_turn_limit_counts_the_responses_of_the_whole_session(full):
    # Responses: one in the first query; in the second one with two calls, then this one.
    steps = stream()
    at = position(steps, "permission_request", "PowerShell") + 1
    steps[at:at] = call("Bash", {"command": "sec-rag --version"})
    agent = RecordedAgent(steps)
    user = ScriptedUser(FollowUp("question", "Run the commands."))

    outcome = run(agent, full, user=user, max_turns=2)

    second = outcome.trace.turns[1]
    assert [allowed for _, _, allowed in calls(second)] == [True, True, False]
    assert second.end == "timeout"
    assert is_stop(agent.hook_outputs()[-1])


def test_a_session_that_runs_out_of_time_ends_as_timeout(full):
    steps = stream()
    agent = RecordedAgent(steps[: first_result(steps)])

    outcome = run(agent, full)

    assert [turn.end for turn in outcome.trace.turns] == ["timeout"]
    assert outcome.trace.turns[0].usage is None
    assert agent.finished is False


def test_an_agent_that_never_starts_is_a_fault(full):
    agent = RecordedAgent(stream()[:2])  # ready, then silence

    with pytest.raises(HarnessFault, match="did not start"):
        run(agent, full)


def test_a_failure_of_the_agent_that_is_no_model_failure_ends_the_turn_as_error(full):
    steps = stream()
    result = steps[first_result(steps)]["message"]
    result.update(is_error=True, subtype="error_during_execution", terminal_reason=None)
    user = ScriptedUser()

    outcome = run(RecordedAgent(steps), full, user=user)

    assert [turn.end for turn in outcome.trace.turns] == ["error"]
    assert user.turns_seen == []


def test_a_fault_of_the_agent_process_never_shows_the_token(full):
    steps = stream()
    steps[1:] = [
        steps[1],
        {"type": "error", "error_type": "ProcessError", "message": f"bad token {TOKEN}"},
    ]

    with pytest.raises(HarnessFault, match="ProcessError") as fault:
        run(RecordedAgent(steps), full)

    assert TOKEN not in str(fault.value)
    assert "CLAUDE_CODE_OAUTH_TOKEN" in str(fault.value)


def test_a_process_that_ends_is_a_fault_without_the_token(full):
    class Ending(RecordedAgent):
        def receive(self, timeout_seconds):
            raise AgentProcessEnded(f"the agent process ended: {TOKEN}")

    agent = Ending(stream())

    with pytest.raises(HarnessFault, match="ended") as fault:
        run(agent, full)

    assert TOKEN not in str(fault.value)
    assert agent.finished is False


def test_a_full_session_needs_a_user_side(full):
    with pytest.raises(ValueError, match="user side"):
        run_session(request(), prepare=full.prepare)


# --------------------------------------------------------------------------- background commands

# The recorded session: the agent starts a command in the background and ends its turn; when
# the command ends, the CLI makes the agent a further turn without a user message.
STARTED = "Started in the background; I'll report the output when it finishes."
REPORTED = "The command finished with exit code 0 and printed `probe-marker`."


def background_stream():
    """The recorded session, split at the end of the CLI's first turn: what came up to its
    result, the end of the command, and the CLI's further turn."""
    steps = stream("background-command")
    first = first_result(steps) + 1
    further = first + next(
        index
        for index, step in enumerate(steps[first:])
        if step["type"] == "message" and step["message"].get("subtype") == "init"
    )
    return steps[:first], steps[first:further], steps[further:]


def _calls_a_tool(message):
    return message["type"] == "assistant" and any(
        block["type"] == "tool_use" for block in message["message"]["content"]
    )


def test_a_turn_with_a_background_command_goes_on_until_the_agent_heard_its_end(full):
    started, ended, further = background_stream()
    agent = RecordedAgent(started + ended + further)
    user = ScriptedUser()

    outcome = run(agent, full, user=user)

    (turn,) = outcome.trace.turns
    assert texts(turn) == [STARTED, REPORTED]
    assert [name for _, name, _ in calls(turn)] == ["Bash", "Read"]
    assert turn.end == "answer"
    # The user side is asked once, when the agent is done.
    (seen,) = user.turns_seen
    assert texts(seen[0]) == [STARTED, REPORTED]
    # Both turns of the CLI count: their tokens, and the cost of the whole session.
    assert turn.usage == TokenUsage(
        input_tokens=4 + 28321 + 28059 + 6 + 585 + 57055,
        output_tokens=134 + 165,
        cache_read_tokens=28059 + 57055,
        cache_write_tokens=28321 + 585,
    )
    assert turn.cost_estimate_usd == pytest.approx(0.1272777)
    assert agent.finished is True
    assert len(agent.queries) == 1


def test_a_reply_waits_for_the_end_of_the_background_command(full):
    started, ended, further = background_stream()
    steps = started + ended + further
    after = stream()
    reply_turn = after[inits(after)[0] :]
    agent = RecordedAgent([*steps, {"type": "query", "text": "more"}, *reply_turn])
    user = ScriptedUser(FollowUp("question", "more"), FollowUp("answer", None))

    outcome = run(agent, full, user=user)

    first, second = outcome.trace.turns
    assert texts(first) == [STARTED, REPORTED]
    assert (first.end, second.user.text, second.end) == ("question", "more", "answer")


def test_a_command_that_ended_before_the_result_still_gets_the_further_turn(full):
    # The command ends while the agent writes its last message: the CLI reports the end
    # before the result and makes the further turn after it.
    started, ended, further = background_stream()
    agent = RecordedAgent(started[:-1] + ended + started[-1:] + further)
    user = ScriptedUser()

    outcome = run(agent, full, user=user)

    (turn,) = outcome.trace.turns
    assert texts(turn) == [STARTED, REPORTED]
    assert turn.end == "answer"
    assert len(user.turns_seen) == 1


def test_a_command_whose_end_brings_no_further_turn_ends_the_turn(full):
    # The agent took the end in during its turn, so the CLI starts nothing after the result.
    started, ended, _ = background_stream()
    agent = RecordedAgent(started[:-1] + ended + started[-1:])
    user = ScriptedUser()

    outcome = run(agent, full, user=user)

    (turn,) = outcome.trace.turns
    assert texts(turn) == [STARTED]
    assert turn.end == "answer"
    assert len(user.turns_seen) == 1
    assert agent.finished is True


def test_a_background_command_that_outlasts_the_session_ends_it_as_timeout(full):
    started, _, _ = background_stream()
    agent = RecordedAgent(started)
    user = ScriptedUser()

    outcome = run(agent, full, user=user)

    (turn,) = outcome.trace.turns
    assert texts(turn) == [STARTED]
    assert turn.end == "timeout"
    assert user.turns_seen == []
    assert agent.finished is False


def test_a_trigger_session_does_not_wait_for_a_background_command(trigger):
    started, _, _ = background_stream()
    # Without its tool call, which would end a trigger session before the result.
    steps = [
        step
        for step in started
        if step["type"] in ("ready", "query")
        or (step["type"] == "message" and not _calls_a_tool(step["message"]))
    ]
    init = stream("trigger-skill-used")
    steps[inits(steps)[0]] = init[inits(init)[0]]
    agent = RecordedAgent(steps)

    outcome = run(agent, trigger, layer="trigger")

    (turn,) = outcome.trace.turns
    assert texts(turn) == [STARTED]
    assert turn.end is None
    assert agent.finished is True


# --------------------------------------------------------------------------- tool kinds


@pytest.mark.parametrize(
    ("name", "tool_input", "expected"),
    [
        ("Skill", {"skill": "sec-rag:sec-rag"}, ("skill_use", "sec-rag:sec-rag", ())),
        # The CLI also accepts a skill named without its plugin.
        ("Skill", {"skill": "sec-rag"}, ("skill_use", "sec-rag:sec-rag", ())),
        ("Skill", {"skill": "unknown"}, ("skill_use", "unknown", ())),
        ("Skill", {}, ("other", None, ())),
        ("WebSearch", {"query": "q"}, ("web_search", None, ())),
        ("WebFetch", {"url": "u"}, ("web_fetch", None, ())),
        ("Bash", {"command": "c"}, ("shell", None, ())),
        ("PowerShell", {"command": "c"}, ("shell", None, ())),
        ("Monitor", {"command": "c"}, ("shell", None, ())),
        ("Read", {"file_path": "C:/a"}, ("file_read", None, ("C:/a",))),
        ("Grep", {"pattern": "x", "path": "C:/b"}, ("file_read", None, ("C:/b",))),
        ("Glob", {"pattern": "*"}, ("file_read", None, ())),
        ("Write", {"file_path": "C:/c"}, ("file_write", None, ("C:/c",))),
        ("Edit", {"file_path": "C:/d"}, ("file_write", None, ("C:/d",))),
        ("NotebookEdit", {"notebook_path": "C:/e"}, ("file_write", None, ("C:/e",))),
        ("AskUserQuestion", {"questions": []}, ("ask_user", None, ())),
        ("ToolSearch", {"query": "q"}, ("other", None, ())),
        ("Task", {"prompt": "p"}, ("other", None, ())),
    ],
)
def test_a_tool_maps_to_its_normalized_kind(name, tool_input, expected):
    assert describe_call(name, tool_input, ["sec-rag:sec-rag"]) == expected


# --------------------------------------------------------------------------- the web arm


@pytest.mark.parametrize(
    ("name", "web", "expected"),
    [
        # the sec-rag arm: web tools denied, everything else but account tools runs
        ("WebSearch", False, "deny"),
        ("WebFetch", False, "deny"),
        ("Bash", False, "run"),
        ("Skill", False, "run"),
        ("RemoteTrigger", False, "deny"),
        # the web arm: the web tools run, account tools never do
        ("WebSearch", True, "run"),
        ("WebFetch", True, "run"),
        ("Bash", True, "run"),
        ("Skill", True, "run"),
        ("RemoteTrigger", True, "deny"),
        ("PushNotification", True, "deny"),
    ],
)
def test_the_verdict_of_a_full_session_lets_the_web_tools_run_only_in_the_web_arm(
    name, web, expected
):
    assert verdict(name, decisive_stop=False, web=web) == expected


@pytest.mark.parametrize("web", [False, True])
@pytest.mark.parametrize(
    ("name", "expected"), [("WebSearch", "stop"), ("Bash", "stop"), ("Read", "run")]
)
def test_a_trigger_session_stops_at_a_decisive_call_whatever_the_arm(name, web, expected):
    assert verdict(name, decisive_stop=True, web=web) == expected


def test_the_default_of_the_verdict_is_the_sec_rag_arm():
    assert verdict("WebSearch", decisive_stop=False) == "deny"


def test_the_web_arm_runs_web_calls_and_the_trace_keeps_their_query_and_url(web_arm):
    steps = without_skill(stream())
    at = inits(steps)[0] + 1
    page = "https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/aapl.htm"
    steps[at:at] = [
        *call("WebSearch", {"query": "Apple 10-K 2023 revenue"}, "toolu_search", "msg_1"),
        *call("WebFetch", {"url": page, "prompt": "net sales"}, "toolu_fetch", "msg_2"),
    ]
    agent = RecordedAgent(steps)

    outcome = run(agent, web_arm, layer="answer", web=True)

    turn = outcome.trace.turns[0]
    web_calls = [e for e in turn.events if e.type == "tool_call" and e.kind != "shell"]
    assert [(e.kind, e.name, e.allowed) for e in web_calls] == [
        ("web_search", "WebSearch", True),
        ("web_fetch", "WebFetch", True),
    ]
    assert web_calls[0].input == {"query": "Apple 10-K 2023 revenue"}
    assert web_calls[1].input == {"url": page, "prompt": "net sales"}
    assert all(output == {} for output in agent.hook_outputs())
    assert "sec-rag@inline" not in outcome.trace.init.plugins
    assert not any("sec-rag" in skill for skill in outcome.trace.init.skills)
    assert outcome.config_paths == ()
    assert agent.options["plugins"] == [] and agent.options["skills"] == []
    assert "SEC_RAG_CLIENT_CONFIG" not in agent.environment


WEB_PERMISSION = {
    "type": "permission_request",
    "id": 1,
    "tool_use_id": "toolu_added",
    "tool_name": "WebSearch",
    "tool_input": {"query": "q"},
}


def test_a_web_search_that_asks_for_permission_gets_it_in_the_web_arm(web_arm):
    steps = without_skill(stream())
    at = inits(steps)[0] + 1
    steps[at:at] = [WEB_PERMISSION]
    agent = RecordedAgent(steps)

    run(agent, web_arm, layer="answer", web=True)

    assert agent.permissions()[0]["allow"] is True


def test_a_web_search_that_asks_for_permission_does_not_get_it_in_the_sec_rag_arm(full):
    steps = stream()
    at = inits(steps)[0] + 1
    steps[at:at] = [WEB_PERMISSION]
    agent = RecordedAgent(steps)

    run(agent, full, layer="answer", web=False)

    assert agent.permissions()[0]["allow"] is False


@pytest.mark.parametrize("tool", ACCOUNT_TOOLS)
def test_an_account_tool_is_denied_in_the_web_arm_too(web_arm, tool):
    steps = without_skill(stream())
    at = inits(steps)[0] + 1
    steps[at:at] = call(tool, {"action": "list"})
    agent = RecordedAgent(steps)

    outcome = run(agent, web_arm, layer="answer", web=True)

    assert calls(outcome.trace.turns[0])[0][2] is False
    assert is_plain_denial(agent.hook_outputs()[0])


def test_the_sec_rag_arm_still_denies_the_web_tools(full):
    agent = RecordedAgent(ending_like("web-denied"))

    outcome = run(agent, full, layer="answer", web=False)

    (turn,) = outcome.trace.turns
    assert calls(turn) == [("web_search", "WebSearch", False)]
    assert is_plain_denial(agent.hook_outputs()[0])


# --------------------------------------------------------------------------- usage per model


def with_model_usage(steps):
    """The stream as the SDK worker passes it on: a result's ``modelUsage`` under the SDK's
    name of the field, ``model_usage``."""
    steps = copy.deepcopy(steps)
    for step in steps:
        if step["type"] == "message" and step["message"]["type"] == "result":
            step["message"]["model_usage"] = step["message"].pop("modelUsage", None)
    return steps


def results(steps):
    return [
        step["message"]
        for step in steps
        if step["type"] == "message" and step["message"]["type"] == "result"
    ]


# The recorded session's usage per model, as its last result reports it: the agent's model and
# the small model that Claude Code runs some work through.
RECORDED_MODEL_USAGE = (
    ModelUsage(
        model="claude-sonnet-5-5",
        uncached_input_tokens=4,
        output_tokens=1339,
        cache_read_tokens=28372,
        cache_write_tokens=29742,
        cache_write_5m_tokens=0,
        cache_write_1h_tokens=29742,
        web_search_requests=0,
    ),
    ModelUsage(
        model="claude-haiku-5-5",
        uncached_input_tokens=1328,
        output_tokens=262,
        cache_read_tokens=0,
        cache_write_tokens=0,
        cache_write_5m_tokens=0,
        cache_write_1h_tokens=0,
        web_search_requests=0,
    ),
)


def test_the_trace_keeps_the_usage_per_model_of_the_latest_result(full):
    steps = with_model_usage(stream())
    user = ScriptedUser(FollowUp("question", "Run the commands."), FollowUp("answer", None))

    trace = run(RecordedAgent(steps), full, user=user).trace

    # The first result reports no model; the second the session's running total.
    assert [result["model_usage"] for result in results(steps)][0] == {}
    assert trace.model_usage == RECORDED_MODEL_USAGE
    assert trace_from_json(trace_to_json(trace, {})).model_usage == RECORDED_MODEL_USAGE


def test_usage_per_model_is_a_running_total_and_is_not_added_up(full):
    steps = with_model_usage(stream())
    first, second = results(steps)
    first["model_usage"] = copy.deepcopy(second["model_usage"])
    first["model_usage"]["claude-sonnet-5-5"]["outputTokens"] = 1000
    user = ScriptedUser(FollowUp("question", "Run the commands."), FollowUp("answer", None))

    trace = run(RecordedAgent(steps), full, user=user).trace

    assert trace.model_usage == RECORDED_MODEL_USAGE


@pytest.mark.parametrize(
    "change",
    [
        lambda usage: usage["claude-sonnet-5-5"].pop("webSearchRequests"),
        lambda usage: usage["claude-sonnet-5-5"].update(outputTokens=-1),
        lambda usage: usage["claude-sonnet-5-5"].update(inputTokens="4"),
        lambda usage: usage.update({"claude-sonnet-5-5": None}),
    ],
    ids=["missing-count", "negative", "not-a-number", "not-an-object"],
)
def test_usage_per_model_that_cannot_be_read_is_not_recorded(full, change):
    steps = with_model_usage(stream())
    change(results(steps)[1]["model_usage"])
    user = ScriptedUser(FollowUp("question", "Run the commands."), FollowUp("answer", None))

    assert run(RecordedAgent(steps), full, user=user).trace.model_usage is None


def test_a_write_without_its_lifetime_and_a_model_without_a_canonical_name_are_kept(full):
    steps = with_model_usage(stream())
    usage = results(steps)[1]["model_usage"]
    del usage["claude-sonnet-5-5"]["cacheCreationEphemeral1hInputTokens"]
    del usage["claude-haiku-5-5"]["canonicalModel"]
    usage["claude-haiku-5-5"]["webSearchRequests"] = 2
    user = ScriptedUser(FollowUp("question", "Run the commands."), FollowUp("answer", None))

    sonnet, haiku = run(RecordedAgent(steps), full, user=user).trace.model_usage

    assert (sonnet.cache_write_5m_tokens, sonnet.cache_write_1h_tokens) == (0, None)
    assert (haiku.model, haiku.web_search_requests) == ("claude-haiku-5-5", 2)
