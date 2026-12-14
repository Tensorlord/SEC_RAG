"""What Codex writes into the session file (rollout) of a thread: usage and error class.

The event stream carries the usage only for a turn that completed and an error only as a text;
the rollout has the token counts after every model request and a machine-readable error class.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sec_rag.agent_eval.agents.session_types import HarnessFault
from sec_rag.agent_eval.trace import TokenUsage

# The names of the rollout's token counts, by the field of the trace each one fills.
_USAGE_FIELDS = {
    "input_tokens": "input_tokens",
    "output_tokens": "output_tokens",
    "cache_read_tokens": "cached_input_tokens",
    "cache_write_tokens": "cache_write_input_tokens",
}


@dataclass(frozen=True)
class Rollout:
    # The thread's cumulative token counts, one entry per model request, in order.
    totals: tuple[dict[str, Any], ...] = ()
    # The error class of each turn that failed, in order, as Codex writes it.
    errors: tuple[Any, ...] = ()


def read_rollout(codex_home: Path, thread_id: str) -> Rollout:
    """The rollout of a thread; empty while Codex has not written it."""
    try:
        return _read(codex_home / "sessions", thread_id)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise HarnessFault("the session file of Codex cannot be read in its known form") from None


def _read(sessions: Path, thread_id: str) -> Rollout:
    totals: list[dict[str, Any]] = []
    errors: list[Any] = []
    for path in sorted(sessions.rglob(f"rollout-*{thread_id}.jsonl")):
        # The text after the last newline may be a line that Codex is still writing.
        for line in path.read_bytes().split(b"\n")[:-1]:
            record = json.loads(line)
            if record.get("type") != "event_msg":
                continue
            payload = record["payload"]
            if payload.get("type") == "token_count" and payload.get("info"):
                total = payload["info"]["total_token_usage"]
                # The count is also repeated without a new request.
                if not totals or total != totals[-1]:
                    totals.append(total)
            elif payload.get("type") == "task_complete" and payload.get("error"):
                errors.append(payload["error"].get("codex_error_info"))
    return Rollout(tuple(totals), tuple(errors))


def usage_between(earlier: Rollout, later: Rollout) -> TokenUsage | None:
    """The tokens of the requests that ``later`` has beyond ``earlier``; None without one.

    The numbers are Codex's own, which already have the meaning of the trace: its input
    tokens include those read from the prompt cache and those written to it.
    """
    if len(later.totals) <= len(earlier.totals):
        return None
    before = earlier.totals[-1] if earlier.totals else {}
    after = later.totals[-1]
    return TokenUsage(
        **{
            field: None if name not in after else max(after[name] - before.get(name, 0), 0)
            for field, name in _USAGE_FIELDS.items()
        }
    )
