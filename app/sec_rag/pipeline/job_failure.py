"""Fixed failure codes of filing jobs.

A failed job records and shows callers one code from a closed set; the exception that caused it,
message and traceback, goes only to the operator log. The worker chooses the code by the
exception's type, never by reading its text. This module imports no client library: commands that
only read job status load it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# The filing has no usable primary document (missing, empty or without report text): the one
# failure that lets the host drop an amendment from a bundle.
PRIMARY_DOCUMENT_UNAVAILABLE = "primary_document_unavailable"
# The embedding provider failed or answered with an unusable response.
EMBEDDING_FAILED = "embedding_failed"
# Another worker took over the job's lease while this one was working on it.
LEASE_LOST = "lease_lost"
# Workers kept dying on the job; it was given up after MAX_LEASE_RECLAIMS reclaims.
LEASE_RECLAIM_LIMIT = "lease_reclaim_limit"
# The job request lacks a field the pipeline needs.
INVALID_JOB_PAYLOAD = "invalid_job_payload"
# The vector index does not hold the chunks written to the job's generation.
INDEX_VERIFICATION_FAILED = "index_verification_failed"
# Any other failure; the operator log has the detail.
UNEXPECTED_ERROR = "unexpected_error"

FAILURE_CODES = frozenset({
    PRIMARY_DOCUMENT_UNAVAILABLE, EMBEDDING_FAILED, LEASE_LOST, LEASE_RECLAIM_LIMIT,
    INVALID_JOB_PAYLOAD, INDEX_VERIFICATION_FAILED, UNEXPECTED_ERROR,
})

# Jobs failed by releases before these codes stored {"type": <exception class or record name>,
# "message": ...}. The type names below are the ones those releases wrote; any other maps to
# UNEXPECTED_ERROR and the stored message is never read.
_CODE_BY_STORED_TYPE = {
    "PrimaryDocumentUnavailable": PRIMARY_DOCUMENT_UNAVAILABLE,
    "EmbeddingError": EMBEDDING_FAILED,
    "LeaseLost": LEASE_LOST,
    "lease_reclaim_limit": LEASE_RECLAIM_LIMIT,
    "invalid_job_payload": INVALID_JOB_PAYLOAD,
}


def failure_record(code: str) -> dict[str, str]:
    """The error record a failed job stores: its code and nothing else."""
    if code not in FAILURE_CODES:
        raise ValueError("unknown job failure code")
    return {"code": code}


def stored_failure_code(error: Mapping[str, Any] | None) -> str | None:
    """The code of a job's stored error record, None when the job has none."""
    if error is None:
        return None
    code = error.get("code")
    if isinstance(code, str) and code in FAILURE_CODES:
        return code
    stored_type = error.get("type")
    if isinstance(stored_type, str):
        return _CODE_BY_STORED_TYPE.get(stored_type, UNEXPECTED_ERROR)
    return UNEXPECTED_ERROR
