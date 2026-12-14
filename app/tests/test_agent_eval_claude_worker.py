"""The process that runs the Claude Agent SDK, and the SDK client in it.

The process side runs against a small stand-in program. The client side runs against a fake
SDK module; no test imports ``claude_agent_sdk``.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, field
from types import ModuleType

import pytest

from sec_rag.agent_eval.agents.claude import sdk_worker
from sec_rag.agent_eval.agents.claude.process import AgentProcessEnded, WorkerProcess

# --------------------------------------------------------------------------- the process

STAND_IN = """
import json, os, subprocess, sys, time

def send(message):
    sys.stdout.write(json.dumps(message) + "\\n")
    sys.stdout.flush()

mode = sys.argv[1]
if mode == "environment":
    send({"environment": dict(os.environ), "cwd": os.getcwd()})
if mode == "unreadable":
    print("not a message", flush=True)
if mode == "dies":
    print("the reason it died", file=sys.stderr, flush=True)
    sys.exit(3)
if mode in ("starts-another", "leaves-another"):
    later = "import time, pathlib; time.sleep(3); pathlib.Path('late-marker').touch()"
    subprocess.Popen([sys.executable, "-c", later])
    send({"started": True})
if mode == "starts-another":
    time.sleep(60)
for line in sys.stdin:
    message = json.loads(line)
    if message["type"] == "close":
        open("closed-marker", "w").close()
        break
    send({"echo": message})
"""
# What an interpreter needs to start, on either system.
BASE_ENVIRONMENT = {
    name: os.environ[name] for name in ("SystemRoot", "LD_LIBRARY_PATH") if name in os.environ
}


@pytest.fixture
def start(tmp_path):
    script = tmp_path / "stand_in.py"
    script.write_text(STAND_IN, encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    started = []

    def run(mode, environment=None):
        if sys.platform != "win32":
            pytest.skip("the process runs in a Windows job object")
        process = WorkerProcess(
            [sys.executable, "-I", str(script), mode],
            environment={**BASE_ENVIRONMENT, **(environment or {})},
            working_directory=work,
        )
        process.work = work
        started.append(process)
        return process

    yield run
    for process in started:
        process.close(finished=False)


def test_the_process_gets_exactly_the_given_environment(start, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "the-harness-has-this")

    process = start("environment", {"AGENT_SETTING": "value"})
    reported = process.receive(20)

    # The system and the interpreter may add names of their own, none of the harness's.
    assert "ANTHROPIC_API_KEY" not in reported["environment"]
    assert "PATH" not in reported["environment"]
    assert reported["environment"]["AGENT_SETTING"] == "value"
    assert os.path.samefile(reported["cwd"], process.work)


def test_messages_go_both_ways_as_lines(start):
    process = start("echo")

    process.send({"type": "query", "text": "two\nlines and a non-ASCII letter: ż"})

    assert process.receive(20) == {
        "echo": {"type": "query", "text": "two\nlines and a non-ASCII letter: ż"}
    }


def test_no_message_in_time_is_a_timeout(start):
    with pytest.raises(TimeoutError):
        start("echo").receive(0.1)


def test_a_process_that_ends_is_reported_with_its_error_output(start):
    process = start("dies")

    with pytest.raises(AgentProcessEnded, match="the reason it died"):
        process.receive(20)
    with pytest.raises(AgentProcessEnded):  # and stays ended
        process.receive(20)


def test_a_line_that_is_no_message_is_refused(start):
    with pytest.raises(AgentProcessEnded, match="not a message"):
        start("unreadable").receive(20)


def test_a_finished_session_lets_the_process_close(start):
    process = start("echo")
    process.send({"type": "query", "text": "x"})
    process.receive(20)

    process.close(finished=True)

    assert (process.work / "closed-marker").exists()


def test_an_unfinished_session_ends_everything_the_process_started(start):
    process = start("starts-another")
    process.receive(20)

    process.close(finished=False)
    time.sleep(4)

    assert not (process.work / "late-marker").exists()
    assert not (process.work / "closed-marker").exists()


def test_what_a_finished_process_leaves_behind_is_ended_too(start):
    process = start("leaves-another")
    process.receive(20)

    process.close(finished=True)
    time.sleep(4)

    assert (process.work / "closed-marker").exists()
    assert not (process.work / "late-marker").exists()


# --------------------------------------------------------------------------- SDK messages


@dataclass
class TextBlock:
    text: str


@dataclass
class ThinkingBlock:
    thinking: str


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict


@dataclass
class ServerToolUseBlock(ToolUseBlock):
    pass


@dataclass
class AssistantMessage:
    content: list
    message_id: str = "msg_1"
    parent_tool_use_id: str | None = None
    error: str | None = None


@dataclass
class ResultMessage:
    subtype: str = "success"
    is_error: bool = False
    num_turns: int = 2
    total_cost_usd: float = 0.5
    usage: dict = field(default_factory=lambda: {"input_tokens": 3})
    model_usage: dict = field(default_factory=lambda: {"model-a": {"inputTokens": 3}})
    stop_reason: str | None = "end_turn"
    terminal_reason: str | None = "completed"
    api_error_status: int | None = None
    errors: list | None = None
    result: str = "text that is not passed on"


@dataclass
class SystemMessage:
    subtype: str
    data: dict


@dataclass
class UserMessage:
    content: str


@dataclass
class RateLimitInfo:
    raw: dict


@dataclass
class RateLimitEvent:
    rate_limit_info: RateLimitInfo


def test_an_assistant_message_keeps_its_response_text_and_calls():
    message = AssistantMessage(
        content=[
            ThinkingBlock("hidden"),
            TextBlock("said"),
            ToolUseBlock("t1", "Bash", {"command": "c"}),
            ServerToolUseBlock("t2", "web_search", {"query": "q"}),
        ],
        error="server_error",
        parent_tool_use_id="parent",
    )

    assert sdk_worker.message_record(message) == {
        "type": "assistant",
        "error": "server_error",
        "parent_tool_use_id": "parent",
        "message": {
            "id": "msg_1",
            "content": [
                {"type": "other"},
                {"type": "text", "text": "said"},
                {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "c"}},
                {
                    "type": "server_tool_use",
                    "id": "t2",
                    "name": "web_search",
                    "input": {"query": "q"},
                },
            ],
        },
    }


def test_a_result_keeps_what_ends_and_costs_a_query():
    assert sdk_worker.message_record(ResultMessage()) == {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "num_turns": 2,
        "total_cost_usd": 0.5,
        "usage": {"input_tokens": 3},
        "model_usage": {"model-a": {"inputTokens": 3}},
        "stop_reason": "end_turn",
        "terminal_reason": "completed",
        "api_error_status": None,
        "errors": None,
    }


def test_a_system_message_and_a_rate_limit_keep_the_cli_line():
    init = {"type": "system", "subtype": "init", "skills": ["a"]}
    limit = RateLimitEvent(RateLimitInfo({"status": "rejected"}))

    assert sdk_worker.message_record(SystemMessage("init", init)) == init
    assert sdk_worker.message_record(limit) == {
        "type": "rate_limit_event",
        "rate_limit_info": {"status": "rejected"},
    }
    assert sdk_worker.message_record(UserMessage("a tool result")) is None


def test_only_the_authentication_fields_of_the_account_leave_the_process():
    account = {
        "email": "person@example.com",
        "organization": "an organization",
        "tokenSource": "CLAUDE_CODE_OAUTH_TOKEN",
        "apiKeySource": "ANTHROPIC_API_KEY",
        "apiProvider": "firstParty",
    }

    assert sdk_worker.kept_account(account) == {
        "tokenSource": "CLAUDE_CODE_OAUTH_TOKEN",
        "apiKeySource": "ANTHROPIC_API_KEY",
        "apiProvider": "firstParty",
    }
    assert sdk_worker.kept_account(None) == {}


# --------------------------------------------------------------------------- the client


class Wire:
    """What the worker writes, with the harness's answers fed back."""

    def __init__(self):
        self.sent = []
        self.harness = sdk_worker.Harness(self._write)
        self.arrived = None

    def _write(self, line):
        self.sent.append(json.loads(line))

    async def message_of(self, kind):
        for _ in range(500):
            for message in self.sent:
                if message["type"] == kind:
                    return message
            await asyncio.sleep(0.01)
        raise AssertionError(f"no {kind} message in {self.sent}")


HOOK_INPUT = {"tool_use_id": "t1", "tool_name": "Bash", "tool_input": {"command": "c"}}


def assistant_record(call_id):
    return {
        "type": "assistant",
        "message": {"id": "m", "content": [{"type": "tool_use", "id": call_id}]},
    }


def test_a_tool_call_is_put_to_the_harness_after_its_message():
    async def scenario():
        wire = Wire()
        hook = asyncio.create_task(wire.harness.pre_tool_use(HOOK_INPUT, "t1", None))
        await asyncio.sleep(0.05)
        assert wire.sent == []  # it waits for the message that holds the call
        wire.harness.pass_on(assistant_record("t1"))
        question = await wire.message_of("hook")
        wire.harness.answer({"type": "hook_decision", "id": question["id"], "output": {}})
        return wire.sent, await hook

    sent, output = asyncio.run(scenario())

    assert [message["type"] for message in sent] == ["message", "hook"]
    assert sent[1]["tool_name"] == "Bash" and sent[1]["tool_input"] == {"command": "c"}
    assert output == {}


def test_a_tool_call_does_not_run_when_the_harness_is_gone():
    async def scenario():
        wire = Wire()
        wire.harness.pass_on(assistant_record("t1"))
        hook = asyncio.create_task(wire.harness.pre_tool_use(HOOK_INPUT, "t1", None))
        permission = asyncio.create_task(wire.harness.permission("Bash", {}, "t1"))
        await wire.message_of("hook")
        await wire.message_of("permission_request")
        wire.harness.abandon()
        return await hook, await permission

    hook, permission = asyncio.run(scenario())

    assert hook["continue_"] is False
    assert hook["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert permission["allow"] is False and permission["interrupt"] is True


def test_a_tool_call_does_not_run_when_it_cannot_be_described():
    output = asyncio.run(sdk_worker.Harness(lambda line: None).pre_tool_use({}, None, None))

    assert output["hookSpecificOutput"]["permissionDecision"] == "deny"


@dataclass
class Allow:
    updated_input: dict | None = None


@dataclass
class Deny:
    message: str = ""
    interrupt: bool = False


def fake_sdk(record):
    """The parts of the SDK the worker uses: one query is answered by one message each."""

    class Client:
        def __init__(self, options):
            record["options"] = options
            self.queries = asyncio.Queue()

        async def connect(self):
            record["connected"] = True

        async def get_server_info(self):
            return {"account": {"email": "person@example.com", "tokenSource": "a-source"}}

        async def query(self, text):
            can_use_tool = record["options"]["can_use_tool"]
            context = type("Context", (), {"tool_use_id": "t1"})()
            record["decisions"] = [
                await can_use_tool("Bash", {"command": "c"}, context),
                await can_use_tool("Bash", {"command": "d"}, context),
            ]
            self.queries.put_nowait(AssistantMessage([TextBlock(f"to {text}")]))

        async def receive_messages(self):
            while True:
                yield await self.queries.get()

        async def disconnect(self):
            record["disconnected"] = True

    module = ModuleType("claude_agent_sdk")
    module.__version__ = "9.9.9"
    module.ClaudeSDKClient = Client
    module.ClaudeAgentOptions = dict
    module.HookMatcher = dict
    module.PermissionResultAllow = Allow
    module.PermissionResultDeny = Deny
    return module


def test_the_client_runs_with_the_options_a_blocking_hook_and_the_permission_callback(
    monkeypatch,
):
    record = {}
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", fake_sdk(record))

    async def scenario():
        wire = Wire()
        lines = asyncio.Queue()
        serving = asyncio.create_task(
            sdk_worker._serve({"model": "a-model"}, wire.harness, lines)
        )
        ready = await wire.message_of("ready")
        lines.put_nowait({"type": "query", "text": "hello"})
        # The harness answers while the query waits for it.
        answers = [
            {"allow": True, "updated_input": {"command": "changed"}},
            {"allow": False, "message": "no", "interrupt": False},
        ]
        for number, answer in enumerate(answers, 1):
            for _ in range(500):
                if any(message.get("id") == number for message in wire.sent):
                    break
                await asyncio.sleep(0.01)
            wire.harness.answer({"id": number, **answer})
        said = await wire.message_of("message")
        lines.put_nowait({"type": "close"})
        await asyncio.wait_for(serving, 10)
        return ready, said

    ready, said = asyncio.run(scenario())

    options = record["options"]
    assert options["model"] == "a-model"
    (matcher,) = options["hooks"]["PreToolUse"]
    assert matcher["matcher"] is None and matcher["on_failure"] == "block"
    assert matcher["timeout"] > 0 and len(matcher["hooks"]) == 1
    assert ready == {
        "type": "ready",
        "sdk_version": "9.9.9",
        "account": {"tokenSource": "a-source"},
    }
    assert said["message"]["message"]["content"] == [{"type": "text", "text": "to hello"}]
    assert record["decisions"] == [Allow({"command": "changed"}), Deny("no", False)]
    assert record["disconnected"] is True
