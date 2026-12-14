"""Run one Claude Agent SDK client for the harness, in a process of its own.

Started by :mod:`sec_rag.agent_eval.agents.claude.process` with the agent's environment. The
script imports only the standard library and, when it runs, the SDK. It decides nothing:
every tool call is put to the harness, and one that cannot be put to it does not run.

Lines on stdin: ``start`` (the client options), ``query`` (a user message),
``hook_decision`` and ``permission_decision`` (answers, by ``id``), ``close``.
Lines on stdout: ``ready`` (SDK version, account), ``message`` (what the CLI reported),
``hook`` and ``permission_request`` (questions, with an ``id``), ``error``.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import os
import sys
import threading

# The account fields that say how the session authenticates; the others name the user.
_ACCOUNT_FIELDS = ("tokenSource", "apiKeySource", "apiProvider", "subscriptionType")
_RESULT_FIELDS = (
    "subtype",
    "is_error",
    "num_turns",
    "total_cost_usd",
    "usage",
    "model_usage",
    "stop_reason",
    "terminal_reason",
    "api_error_status",
    "errors",
)
_STOP_REASON = "The session ends here."
# The answer of the tool hook when the harness cannot be asked: the call does not run and
# the session ends.
_REFUSED = {
    "continue_": False,
    "stopReason": _STOP_REASON,
    "hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": _STOP_REASON,
    },
}
# How long a tool hook waits for the message that holds its call to be passed on, so that
# the harness sees the agent's messages and calls in their order.
_ORDER_SECONDS = 2.0
_HOOK_SECONDS = 120.0
_CLOSE_SECONDS = 10.0


def kept_account(account: object) -> dict:
    fields = account if isinstance(account, dict) else {}
    return {name: fields[name] for name in _ACCOUNT_FIELDS if name in fields}


def message_record(message: object) -> dict | None:
    """An SDK message in the shape of the CLI's own line, or None for one the harness does
    not read. The SDK's classes are told apart by name, so that nothing imports them here."""
    kind = type(message).__name__
    if kind == "AssistantMessage":
        return {
            "type": "assistant",
            "error": message.error,
            "parent_tool_use_id": message.parent_tool_use_id,
            "message": {
                "id": message.message_id,
                "content": [_block(block) for block in message.content],
            },
        }
    if kind == "ResultMessage":
        return {"type": "result"} | {name: getattr(message, name) for name in _RESULT_FIELDS}
    if kind == "RateLimitEvent":
        return {"type": "rate_limit_event", "rate_limit_info": message.rate_limit_info.raw}
    data = getattr(message, "data", None)  # a system message, which keeps the CLI's line
    if getattr(message, "subtype", None) and isinstance(data, dict):
        return data if data.get("type") == "system" else None
    return None


def _block(block: object) -> dict:
    kind = type(block).__name__
    if kind == "TextBlock":
        return {"type": "text", "text": block.text}
    if kind in ("ToolUseBlock", "ServerToolUseBlock"):
        name = "tool_use" if kind == "ToolUseBlock" else "server_tool_use"
        return {"type": name, "id": block.id, "name": block.name, "input": block.input}
    return {"type": "other"}


class Harness:
    """The harness at the other end of the pipe."""

    def __init__(self, write):
        self._write = write
        self._numbers = itertools.count(1)
        self._answers: dict[int, asyncio.Future] = {}
        self._passed_on: dict[str, asyncio.Event] = {}

    def send(self, message: dict) -> None:
        self._write(json.dumps(message, default=str).encode("ascii") + b"\n")

    def pass_on(self, record: dict) -> None:
        self.send({"type": "message", "message": record})
        if record.get("type") == "assistant":
            for block in record["message"]["content"]:
                if "id" in block:
                    self._event(block["id"]).set()

    def answer(self, message: dict) -> None:
        future = self._answers.pop(message.get("id"), None)
        if future is not None and not future.done():
            future.set_result(message)

    def abandon(self) -> None:
        """The harness is gone: no waiting question gets an answer."""
        for future in self._answers.values():
            if not future.done():
                future.set_exception(ConnectionError("the harness closed the session"))
        self._answers.clear()

    async def ask(self, question: dict) -> dict:
        number = next(self._numbers)
        future = self._answers[number] = asyncio.get_running_loop().create_future()
        self.send(question | {"id": number})
        return await future

    async def pre_tool_use(self, data: dict, tool_use_id: str | None, context: object) -> dict:
        try:
            call_id = data.get("tool_use_id") or tool_use_id
            if not data.get("agent_id"):  # a subagent's message may never be passed on
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._event(call_id).wait(), _ORDER_SECONDS)
            reply = await self.ask(
                {
                    "type": "hook",
                    "tool_use_id": call_id,
                    "tool_name": data["tool_name"],
                    "tool_input": data["tool_input"],
                }
            )
            return reply["output"]
        except Exception:
            return _REFUSED

    async def permission(self, name: str, tool_input: dict, call_id: str) -> dict:
        try:
            return await self.ask(
                {
                    "type": "permission_request",
                    "tool_use_id": call_id,
                    "tool_name": name,
                    "tool_input": tool_input,
                }
            )
        except Exception:
            return {"allow": False, "message": _STOP_REASON, "interrupt": True}

    def _event(self, call_id: str) -> asyncio.Event:
        return self._passed_on.setdefault(call_id, asyncio.Event())


async def _serve(options: dict, harness: Harness, lines: asyncio.Queue) -> None:
    from claude_agent_sdk import (
        ClaudeAgentOptions,
        ClaudeSDKClient,
        HookMatcher,
        PermissionResultAllow,
        PermissionResultDeny,
        __version__,
    )

    async def can_use_tool(name, tool_input, context):
        reply = await harness.permission(name, tool_input, context.tool_use_id)
        if reply.get("allow") is True:
            return PermissionResultAllow(updated_input=reply.get("updated_input"))
        return PermissionResultDeny(
            message=reply.get("message") or _STOP_REASON,
            interrupt=bool(reply.get("interrupt")),
        )

    matcher = HookMatcher(
        matcher=None,
        hooks=[harness.pre_tool_use],
        timeout=_HOOK_SECONDS,
        on_failure="block",  # a hook that fails or times out blocks the call
    )
    client = ClaudeSDKClient(
        options=ClaudeAgentOptions(
            **options, hooks={"PreToolUse": [matcher]}, can_use_tool=can_use_tool
        )
    )

    async def pass_messages():
        try:
            async for message in client.receive_messages():
                record = message_record(message)
                if record is not None:
                    harness.pass_on(record)
            failure = ("CLIConnectionError", "the CLI ended its message stream")
        except Exception as error:
            failure = (type(error).__name__, str(error))
        harness.send({"type": "error", "error_type": failure[0], "message": failure[1]})

    await client.connect()
    messages = None
    try:
        account = (await client.get_server_info() or {}).get("account")
        harness.send(
            {"type": "ready", "sdk_version": __version__, "account": kept_account(account)}
        )
        messages = asyncio.create_task(pass_messages())
        while (command := await lines.get()) is not None and command["type"] != "close":
            if command["type"] == "query":
                await client.query(command["text"])
            else:
                harness.answer(command)
    finally:
        if messages is not None:
            messages.cancel()
        harness.abandon()
        await asyncio.wait_for(client.disconnect(), _CLOSE_SECONDS)


def _read_lines(loop: asyncio.AbstractEventLoop, lines: asyncio.Queue) -> None:
    """Put every line of stdin into ``lines`` and None at its end. It reads the descriptor
    itself, so that a waiting read holds no lock when the process ends."""
    buffer = b""
    try:
        while chunk := os.read(0, 65536):
            buffer += chunk
            *complete, buffer = buffer.split(b"\n")
            for line in complete:
                loop.call_soon_threadsafe(lines.put_nowait, json.loads(line))
    finally:
        loop.call_soon_threadsafe(lines.put_nowait, None)


async def _run(harness: Harness) -> None:
    lines: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    threading.Thread(target=_read_lines, args=(loop, lines), daemon=True).start()
    start = await lines.get()
    if start is None or start.get("type") != "start":
        raise RuntimeError("expected the start message")
    sys.path.extend(path for path in start["sys_path"] if path not in sys.path)
    await _serve(start["options"], harness, lines)


def main() -> None:
    # The protocol keeps the real stdout to itself; anything printed goes to stderr.
    protocol = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)

    def write(line: bytes) -> None:
        protocol.write(line)
        protocol.flush()

    harness = Harness(write)
    status = 0
    try:
        asyncio.run(_run(harness))
    except Exception as error:
        status = 1
        with contextlib.suppress(OSError):
            harness.send(
                {"type": "error", "error_type": type(error).__name__, "message": str(error)}
            )
    # The reading thread may still wait for a line; do not wait for it.
    sys.stderr.flush()
    os._exit(status)


if __name__ == "__main__":
    main()
