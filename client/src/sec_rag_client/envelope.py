"""The versioned response envelope, the client-made error envelopes and the exit codes."""

from __future__ import annotations

import json
from typing import Any

ENVELOPE_VERSION = 1

EXIT_CODES = {
    "invalid_request": 2,
    "configuration_error": 3,
    "internal_error": 4,
    "authentication_error": 5,
    "rate_limited": 6,
    "service_unavailable": 7,
}
# An error class this client does not know is reported as an internal error.
UNKNOWN_ERROR_EXIT_CODE = EXIT_CODES["internal_error"]


def client_envelope(error_class: str, message: str) -> dict[str, Any]:
    """Envelope the client makes itself; the message is fixed text, never a value from outside."""
    return {
        "version": ENVELOPE_VERSION,
        "status": error_class,
        "body": {"message": message},
        "error_class": error_class,
    }


def exit_code(envelope: dict[str, Any]) -> int:
    error_class = envelope.get("error_class")
    if error_class is None:
        return 0
    return EXIT_CODES.get(error_class, UNKNOWN_ERROR_EXIT_CODE)


def parse_envelope(raw: bytes) -> dict[str, Any] | None:
    """Return the envelope held by `raw`, or None when it is not exactly one envelope."""

    def reject_constant(_name: str):
        raise ValueError("not JSON")

    try:
        document = json.loads(raw.decode("utf-8"), parse_constant=reject_constant)
    except ValueError:  # includes JSONDecodeError and UnicodeDecodeError
        return None
    if not isinstance(document, dict):
        return None
    if type(document.get("version")) is not int or document["version"] != ENVELOPE_VERSION:
        return None
    if not isinstance(document.get("status"), str) or not isinstance(document.get("body"), dict):
        return None
    if "error_class" not in document or not (
        document["error_class"] is None or isinstance(document["error_class"], str)
    ):
        return None
    return document


def render_envelope(envelope: dict[str, Any]) -> str:
    """The envelope as one line of JSON."""
    return json.dumps(envelope, ensure_ascii=False, allow_nan=False)
