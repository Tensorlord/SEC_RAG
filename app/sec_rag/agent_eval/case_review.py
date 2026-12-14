"""The user's review of the cases: one readable document, and the record of an approval.

An approval is recorded only after the user approved those cases in the session; the record
itself is written by :mod:`sec_rag.case_approval`.
"""

from __future__ import annotations

import datetime
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from sec_rag.agent_eval.cases import CaseError, CaseSet, LoadedCase
from sec_rag.agent_eval.settings import LAYERS
from sec_rag.case_approval import record_approvals as record_case_approvals
from sec_rag.case_rendering import approval_lines, render_field

# The fields shown first; every other field of a case follows in the order of its file.
_LEADING_FIELDS = (
    "prompt",
    "question",
    "replies",
    "expected_trigger",
    "assertions",
    "facts",
    "key_points",
    "abstention",
    "service",
)


def render_review(cases: Sequence[LoadedCase]) -> str:
    """A Markdown document with every field of each case and its approval state.

    It shows the whole content that an approval covers.
    """
    waiting = [item.id for item in cases if item.approval_state != "approved"]
    parts = [
        "# Case review",
        f"Cases: {len(cases)}. Without an approval of their current content: {len(waiting)}"
        + (f" ({', '.join(waiting)})." if waiting else "."),
    ]
    for layer in LAYERS:
        in_layer = [item for item in cases if item.layer == layer]
        if in_layer:
            parts.append(f"## Layer: {layer}")
            parts += [_render_case(item) for item in in_layer]
    return "\n\n".join(parts) + "\n"


def write_review(cases: Sequence[LoadedCase], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_review(cases), encoding="utf-8", newline="\n")


def record_approvals(
    directory: Path, case_set: CaseSet, identifiers: Sequence[str], on: datetime.date
) -> None:
    """Record the user's approval of the current content of exactly the named cases.

    Nothing is written when an identifier names no case.
    """
    hashes = {item.id: item.content_sha256 for item in case_set.cases}
    record_case_approvals(directory, hashes, identifiers, on, error=CaseError)


def _render_case(item: LoadedCase) -> str:
    parts = [
        f"### {item.id}",
        approval_lines(
            item.approval,
            item.approval_state,
            gates=item.gates,
            content_sha256=item.content_sha256,
        ),
    ]
    content: Mapping[str, Any] = item.content
    leading = [name for name in _LEADING_FIELDS if name in content]
    others = [name for name in content if name not in leading and name != "id"]
    parts += [render_field(name, content[name]) for name in (*leading, *others)]
    return "\n\n".join(parts)
