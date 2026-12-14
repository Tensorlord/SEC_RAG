"""The user's verdict on an answer that states a value from another source.

On a case whose expected outcome is an abstention, an answer that states a value and names its
source is ``needs_review``: it passes only when the user verified the value. A run's report
lists those sessions; :func:`review_document` writes what the user needs to judge each of them
and :func:`record_outcome_reviews` records the verdict, after the user gave it in the session.

The verdicts lie in the directory of the run (:data:`REVIEWS_FILE`), keyed by
:func:`session_key`. Grading takes one verdict per session (``assess_session``,
``apply_outcome_review``); nothing in the run's own report changes when a verdict is recorded.
"""

from __future__ import annotations

import datetime
import json
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints

from sec_rag.agent_eval.settings import NAME_PATTERN
from sec_rag.agent_eval.trace import AssistantMessage, ToolCall, Trace, trace_from_json
from sec_rag.validated_json import FirstVersion, InvalidDocument, parse_document, read_text

REVIEWS_FILE = "outcome-reviews.json"
REVIEW_DOCUMENT_FILE = "outcome-review.md"
REPORT_DATA_FILE = "report.json"
NEEDS_REVIEW = "needs_review"

OutcomeVerdict = Literal["verified", "rejected"]
# agent name, case id and run index, as they name the trace file of the session.
SessionKey = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9._-]+/[A-Za-z0-9_-]+/[1-9][0-9]*$")
]


class OutcomeReviewError(InvalidDocument):
    """A run has no report to review, the recorded verdicts cannot be used, or a verdict names
    a session that does not wait for one."""


class _ReviewModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class OutcomeReview(_ReviewModel):
    verdict: OutcomeVerdict
    date: datetime.date


class _Reviews(_ReviewModel):
    version: FirstVersion
    reviews: dict[SessionKey, OutcomeReview]


@dataclass(frozen=True)
class PendingSession:
    """A session of a run that waits for the user's verdict."""

    key: str
    agent: str
    case_id: str
    run_index: int
    trace_file: str
    check_id: str
    check_detail: str


def session_key(agent: str, case_id: str, run_index: int) -> str:
    return f"{agent}/{case_id}/{run_index}"


def run_directory(report_root: Path, run_id: str) -> Path:
    if not re.fullmatch(NAME_PATTERN, run_id):
        raise OutcomeReviewError("not a run id")
    return report_root / run_id


def read_outcome_reviews(directory: Path) -> dict[str, OutcomeReview]:
    """The verdicts recorded for the run in ``directory``; none when it has no file."""
    path = directory / REVIEWS_FILE
    if not path.exists():
        return {}
    document, _ = parse_document(
        _Reviews, read_text(path, OutcomeReviewError), str(path), OutcomeReviewError
    )
    return dict(document.reviews)


def pending_sessions(directory: Path) -> tuple[PendingSession, ...]:
    """The sessions of the run in ``directory`` with a check that is ``needs_review``, in the
    order of the report."""
    path = directory / REPORT_DATA_FILE
    try:
        report = json.loads(read_text(path, OutcomeReviewError))
        return tuple(_pending(report))
    except (ValueError, KeyError, TypeError):
        raise OutcomeReviewError(f"{path}: the run has no report that can be read") from None


def _pending(report: Mapping[str, Any]) -> Iterator[PendingSession]:
    for configuration in report["configurations"]:
        for case in configuration["cases"]:
            for session in case["sessions"]:
                for check in session["checks"]:
                    if check["outcome"] == NEEDS_REVIEW:
                        yield PendingSession(
                            key=session_key(
                                configuration["agent"], case["case_id"], session["run_index"]
                            ),
                            agent=configuration["agent"],
                            case_id=case["case_id"],
                            run_index=session["run_index"],
                            trace_file=session["trace_file"],
                            check_id=check["id"],
                            check_detail=check["detail"],
                        )


def record_outcome_reviews(
    directory: Path, verdicts: Mapping[str, OutcomeVerdict], on: datetime.date
) -> None:
    """Record the user's verdicts for sessions of the run in ``directory``.

    Nothing is written, and ``OutcomeReviewError`` is raised, when a key names a session that
    does not wait for a verdict, or when no verdict is given. A later verdict for a session
    replaces the earlier one.
    """
    waiting = {session.key for session in pending_sessions(directory)}
    unknown = [key for key in verdicts if key not in waiting]
    if not verdicts or unknown:
        raise OutcomeReviewError(
            "no session of the run waits for a verdict under: " + ", ".join(unknown)
            if unknown
            else "no verdict was given"
        )
    reviews = read_outcome_reviews(directory)
    for key, verdict in verdicts.items():
        reviews[key] = OutcomeReview(verdict=verdict, date=on)
    document = _Reviews(version=1, reviews=dict(sorted(reviews.items())))
    target = directory / REVIEWS_FILE
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(
        json.dumps(document.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, target)


# --------------------------------------------------------------------------- the document


def review_document(directory: Path) -> str:
    """What the user needs to judge each waiting session of the run in ``directory``: the
    question, the answer, what the agent searched and fetched, and the judge's reading."""
    reviews = read_outcome_reviews(directory)
    waiting = pending_sessions(directory)
    parts = ["# Outcome review", f"Sessions waiting for a verdict: {len(waiting)}."]
    for session in waiting:
        trace = _trace(directory, session)
        review = reviews.get(session.key)
        state = "no verdict yet" if review is None else f"{review.verdict} on {review.date}"
        parts += [
            f"## {session.key}",
            f"- Verdict: {state}\n- Check: {session.check_id}: {_line(session.check_detail)}",
            "**Question**\n\n" + _block(trace.turns[0].user.text),
            "**Answer**\n\n" + _block(_answer(trace)),
            "**Searches and fetches**\n\n" + _block(_sources(trace)),
        ]
    return "\n\n".join(parts) + "\n"


def write_review_document(directory: Path) -> Path:
    path = directory / REVIEW_DOCUMENT_FILE
    path.write_text(review_document(directory), encoding="utf-8", newline="\n")
    return path


def _trace(directory: Path, session: PendingSession) -> Trace:
    path = directory / session.trace_file
    try:
        return trace_from_json(read_text(path, OutcomeReviewError))
    except ValueError:
        raise OutcomeReviewError(f"{path}: the trace cannot be read") from None


def _answer(trace: Trace) -> str:
    return "\n\n".join(
        event.text
        for event in trace.turns[-1].events
        if isinstance(event, AssistantMessage)
    )


def _sources(trace: Trace) -> str:
    lines = [
        f"{event.name}: {json.dumps(event.input, ensure_ascii=False)}"
        for turn in trace.turns
        for event in turn.events
        if isinstance(event, ToolCall) and event.kind in ("web_search", "web_fetch")
    ]
    return "\n".join(lines) or "none"


def _line(text: str) -> str:
    return " ".join(text.split())


def _block(text: str) -> str:
    return "\n".join(f"> {line}" for line in text.splitlines()) or ">"
