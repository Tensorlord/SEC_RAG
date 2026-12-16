"""Per-command `--help`: syntax, one example request, statuses and the exit-code table.

The statuses per command are those of the table in `ON_DEMAND_CLI.md`; a test compares them.
"""

from __future__ import annotations

import argparse
from typing import Any

from sec_rag_client.envelope import EXIT_CODES

# Status names with the reasons the table lists for them: (status, (reason, ...)).
COMMAND_STATUSES: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "filings search": (
        ("ok", ()),
        ("refresh_required", ()),
        ("not_found", ()),
        (
            "needs_user_choice",
            (
                "period_required",
                "competing_report_bundles",
                "ambiguous_amendment_relationship",
                "fiscal_period_not_verified",
            ),
        ),
    ),
    "catalog refresh": (
        ("ok", ()),
        ("not_found", ("company_not_found",)),
        ("needs_user_choice", ("ambiguous_company",)),
    ),
    "filings index": (
        ("ready", ()),
        ("running", ()),
        ("failed", ()),
        ("needs_user_choice", ()),
        ("bundle_incomplete", ()),
    ),
    "jobs status": (("queued", ()), ("running", ()), ("ready", ()), ("failed", ())),
    "evidence search": (("ok", ()), ("evidence_absent", ()), ("bundle_incomplete", ())),
    "companies search": (("ok", ()),),
    "facts search": (
        ("ok", ()),
        ("no_match", ()),
        (
            "needs_user_choice",
            (
                "company_not_resolved",
                "ambiguous_company",
                "fiscal_period_required",
                "period_required",
            ),
        ),
    ),
}
# Any command can answer these as well (ON_DEMAND_CLI.md, below the statuses table).
COMMON_STATUSES = ("timeout", "invalid_request", "configuration_error", "internal_error")
# Statuses the remote client adds: they are exit codes 5 to 7 of the exit-code table.
REMOTE_STATUSES = ("authentication_error", "rate_limited", "service_unavailable")

EXAMPLE_REQUESTS: dict[str, str] = {
    "filings search": '{"company": "AAPL", "period": "FY2024", "form": "10-K"}',
    "catalog refresh": '{"company": "AAPL", "operation_id": "op-1"}',
    "filings index": '{"accessions": ["0000320193-24-000123"], "operation_id": "op-1"}',
    "jobs status": ('{"job_id": "123e4567-e89b-42d3-a456-426614174000", "operation_id": "op-1"}'),
    "evidence search": (
        '{"question": "What are the main risk factors?",'
        ' "accessions": ["0000320193-24-000123"], "operation_id": "op-1"}'
    ),
    "facts search": '{"company": "AAPL", "concept": "Revenues", "period": "FY2024"}',
    "companies search": '{"query": "acme harbor"}',
}

EXIT_CODE_MEANINGS = {
    "invalid_request": "the request was rejected",
    "configuration_error": "the client configuration or token file cannot be used",
    "internal_error": "the client or the service failed unexpectedly",
    "authentication_error": "the service rejected the token",
    "rate_limited": "the caller's request limit is reached",
    "service_unavailable": "the service could not be reached or did not answer with one envelope",
}


def exit_code_table() -> list[str]:
    lines = ["  0  any envelope without error_class (every business status)"]
    for error_class, code in sorted(EXIT_CODES.items(), key=lambda item: item[1]):
        lines.append(f"  {code}  {error_class}: {EXIT_CODE_MEANINGS[error_class]}")
    return lines


# Rules of one command that its statuses and the request schema do not show.
COMMAND_NOTES: dict[str, tuple[str, ...]] = {
    "facts search": (
        "company: a CIK (one to ten digits), or a whole ticker or full name of the SEC company",
        "list; a part of a name is not resolved. Several matches answer ambiguous_company with",
        "candidates. Without the list a name or ticker answers service_unavailable; a CIK works.",
    ),
}


def command_description(group: str, action: str) -> str:
    key = f"{group} {action}"
    lines = [
        "Syntax:",
        f"  sec-rag {key} --output json --request-json -",
        "  The request is one JSON object on stdin; the answer is one envelope line on stdout.",
        "",
        "Example request:",
        f"  echo '{EXAMPLE_REQUESTS[key]}' | sec-rag {key} --output json --request-json -",
        "  Fields and rules: sec-rag schema " + key,
        *(f"  {line}" for line in COMMAND_NOTES.get(key, ())),
        "",
        "Statuses of this command:",
    ]
    for status, reasons in COMMAND_STATUSES[key]:
        suffix = f" (reasons: {', '.join(reasons)})" if reasons else ""
        lines.append(f"  {status}{suffix}")
    lines += [
        "",
        "Any command can also answer: " + ", ".join(COMMON_STATUSES) + ".",
        "The remote client can also answer: " + ", ".join(REMOTE_STATUSES) + ".",
        "",
        "Exit codes:",
        *exit_code_table(),
    ]
    return "\n".join(lines)


def help_arguments(group: str, action: str) -> dict[str, Any]:
    """Keyword arguments for `add_parser` of one command."""
    return {
        "description": command_description(group, action),
        "formatter_class": argparse.RawDescriptionHelpFormatter,
    }
