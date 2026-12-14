"""The user's approval of evaluation cases: hash a case, read the approvals, record new ones.

A case counts in a gate only while the user's approval is of its current content: the SHA-256 of
the case's JSON object in canonical form, so that the layout of the file does not count and any
change of a value does. An approval is recorded only after the user approved those cases in the
session. This module is the only writer of ``approvals.json``, a file in the directory that holds
the cases of one evaluation.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints

from sec_rag.validated_json import FirstVersion, InvalidDocument, parse_document, read_text

APPROVALS_FILE = "approvals.json"

# Case ids name files and are listed on the command line.
CaseId = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)*$", max_length=64)
]
ApprovalState = Literal["approved", "changed", "unapproved"]


class ApprovalError(InvalidDocument):
    """The approvals file cannot be used, or no such case exists."""


class _ApprovalModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Approval(_ApprovalModel):
    date: datetime.date
    content_sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class Approvals(_ApprovalModel):
    version: FirstVersion
    approvals: dict[CaseId, Approval]


def content_sha256(content: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        content, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def approval_state(approval: Approval | None, current_sha256: str) -> ApprovalState:
    """Whether ``approval`` covers the case whose content hash is ``current_sha256``."""
    if approval is None:
        return "unapproved"
    return "approved" if approval.content_sha256 == current_sha256 else "changed"


def read_approvals(
    directory: Path, *, error: type[InvalidDocument] = ApprovalError
) -> dict[str, Approval]:
    """The recorded approvals by case id; none when the file does not exist.

    A file that cannot be used raises ``error``.
    """
    path = directory / APPROVALS_FILE
    if not path.exists():
        return {}
    document, _ = parse_document(Approvals, read_text(path, error), str(path), error)
    return document.approvals


def record_approvals(
    directory: Path,
    content_hashes: Mapping[str, str],
    identifiers: Sequence[str],
    on: datetime.date,
    *,
    error: type[InvalidDocument] = ApprovalError,
) -> None:
    """Record the user's approval of the current content of exactly the named cases.

    ``content_hashes`` holds the :func:`content_sha256` of every case by its id. Nothing is
    written, and ``error`` is raised, when an identifier names no case.
    """
    unknown = [identifier for identifier in identifiers if identifier not in content_hashes]
    if not identifiers or unknown:
        raise error(
            f"no such case: {', '.join(unknown)}" if unknown else "no case id was given"
        )
    approvals = read_approvals(directory, error=error)
    for identifier in identifiers:
        approvals[identifier] = Approval(date=on, content_sha256=content_hashes[identifier])
    document = Approvals(version=1, approvals=dict(sorted(approvals.items())))
    target = directory / APPROVALS_FILE
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(
        json.dumps(document.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, target)
