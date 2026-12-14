"""The user's review of the cases: one readable document, and the record of an approval.

The review shows every field of each case. For each span of a retrieval case it shows the text
read from the frozen corpus at the span's offsets, not the quote the case holds, so that what the
user approves is what the corpus says. An approval is recorded only after the user approved those
cases in the session; the record itself is written by :mod:`sec_rag.case_approval`.
"""

from __future__ import annotations

import datetime
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from sec_rag.case_approval import record_approvals as record_case_approvals
from sec_rag.case_rendering import approval_lines, fenced_block, render_field
from sec_rag.pipeline_eval.cases import (
    KINDS,
    CaseCorpus,
    CaseError,
    CaseSet,
    LoadedCase,
)

# The fields shown first; every other field follows in the order of the case's file.
_LEADING_FIELDS = (
    "question",
    "language",
    "split",
    "filings",
    "evidence",
    "request",
    "query",
    "expected_fact",
    "expected_status",
    "expected_reason",
    "expected_bundles",
    "expected_cik",
)


def render_review(cases: Sequence[LoadedCase], corpus: CaseCorpus) -> str:
    """A Markdown document with every field of each case and its approval state."""
    waiting = [item.id for item in cases if not item.approved]
    parts = [
        "# Case review",
        f"Cases: {len(cases)}. Without an approval of their current content: {len(waiting)}"
        + (f" ({', '.join(waiting)})." if waiting else "."),
    ]
    for kind in KINDS:
        of_kind = [item for item in cases if item.kind == kind]
        if of_kind:
            parts.append(f"## Kind: {kind}")
            parts += [_render_case(item, corpus) for item in of_kind]
    return "\n\n".join(parts) + "\n"


def write_review(cases: Sequence[LoadedCase], corpus: CaseCorpus, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_review(cases, corpus), encoding="utf-8", newline="\n")


def record_approvals(
    directory: Path, case_set: CaseSet, identifiers: Sequence[str], on: datetime.date
) -> None:
    """Record the user's approval of the current content of exactly the named cases.

    Nothing is written when an identifier names no case.
    """
    hashes = {item.id: item.content_sha256 for item in case_set.cases}
    record_case_approvals(directory, hashes, identifiers, on, error=CaseError)


def _render_case(item: LoadedCase, corpus: CaseCorpus) -> str:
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
    for name in (*leading, *others):
        if name == "evidence" and item.kind == "retrieval":
            parts.append(_render_evidence(content[name], corpus))
        else:
            parts.append(render_field(name, content[name]))
    return "\n\n".join(parts)


def _render_evidence(evidence: Sequence[Mapping[str, Any]], corpus: CaseCorpus) -> str:
    parts = ["**evidence**"]
    for item_number, item in enumerate(evidence, start=1):
        for number, alternative in enumerate(item["alternatives"], start=1):
            accession, start, end = alternative["accession"], alternative["start"], alternative["end"]
            read = corpus.parsed_text(accession)[start:end]
            parts.append(
                f"Item {item_number}, alternative {number}: {accession}, "
                f"characters {start} to {end}, read from the frozen corpus:\n\n"
                f"{fenced_block(read, 'text')}"
            )
    return "\n\n".join(parts)
