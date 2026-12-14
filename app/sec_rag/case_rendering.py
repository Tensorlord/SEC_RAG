"""Markdown pieces of a case review, shared by the evaluations: a field, a fenced block and the
approval lines of a case."""

from __future__ import annotations

import json
import re
from typing import Any

from sec_rag.case_approval import Approval, ApprovalState


def approval_lines(
    approval: Approval | None, state: ApprovalState, *, gates: bool, content_sha256: str
) -> str:
    """The approval state of a case, whether it gates now, and the hash its approval covers."""
    date = None if approval is None else approval.date.isoformat()
    description = {
        "approved": f"approved on {date}",
        "changed": f"changed after the approval of {date}",
        "unapproved": "never approved",
    }[state]
    return (
        f"- Approval: {description}\n"
        f"- Gates now: {'yes' if gates else 'no'}\n"
        f"- Content hash: {content_sha256}"
    )


def render_field(name: str, value: Any) -> str:
    """One field of a case: text as text, a list of texts numbered, anything else as JSON."""
    title = f"**{name}**"
    if isinstance(value, str):
        return f"{title}\n\n{fenced_block(value, 'text')}"
    if isinstance(value, list) and value and all(isinstance(entry, str) for entry in value):
        entries = [
            f"{number}.\n\n{fenced_block(entry, 'text')}" for number, entry in enumerate(value, 1)
        ]
        return "\n\n".join([title, *entries])
    return f"{title}\n\n{fenced_block(json.dumps(value, ensure_ascii=False, indent=2), 'json')}"


def fenced_block(text: str, language: str) -> str:
    """A fenced block that no backtick run inside ``text`` can close."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{language}\n{text}\n{fence}"
