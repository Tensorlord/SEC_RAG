"""Connect to Langfuse and send what an evaluation exports: traces, scores, stable ids.

The calls go through the Langfuse API client alone, which sends exactly the bodies given to it:
the tracing part of the SDK, which adds attributes of its own from the process and its
environment, is not used. What an export puts into a payload is the business of the evaluation
that builds it; this module sends the payloads, counts what Langfuse accepted and turns whatever
fails into a warning, because an export never changes the result of a run.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

# The secrets that the export signs in with, by their names in the secret store.
PUBLIC_KEY_SECRET = "LANGFUSE_PUBLIC_KEY"
SECRET_KEY_SECRET = "LANGFUSE_SECRET_KEY"
SECRET_NAMES = (PUBLIC_KEY_SECRET, SECRET_KEY_SECRET)

_REQUEST_TIMEOUT_SECONDS = 30.0
# The body limit of the endpoint that takes a batch of scores.
_SCORE_BATCH_BYTES = 1_000_000
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

# A client with the calls of ``langfuse.api.LangfuseAPI`` that an export makes.
Connect = Callable[[str, str, str], Any]


@dataclass(frozen=True)
class ExportResult:
    """What Langfuse accepted, and what to warn about in the report."""

    traces: int = 0
    observations: int = 0
    scores: int = 0
    warnings: tuple[str, ...] = ()

    @property
    def units(self) -> int:
        """The billable units: one per trace, observation and score."""
        return self.traces + self.observations + self.scores


class Rejected(Exception):
    """Langfuse refused a part of a request; the message holds counts only."""


@dataclass
class Sent:
    """What Langfuse has accepted so far."""

    traces: int = 0
    observations: int = 0
    scores: int = 0


def connect_langfuse(host: str, public_key: str, secret_key: str) -> Any:
    """The API client of the Langfuse project of these keys at ``host``."""
    # Imported here: the SDK belongs to the optional agent-eval extra.
    from langfuse.api import LangfuseAPI

    return LangfuseAPI(
        base_url=host,
        username=public_key,
        password=secret_key,
        # Spans sent directly are shown at once only under this ingestion version.
        headers={"x-langfuse-ingestion-version": "4"},
        timeout=_REQUEST_TIMEOUT_SECONDS,
        # What is sent goes to the configured host and nowhere it redirects to.
        follow_redirects=False,
    )


def run_export(
    host: str,
    secrets: Mapping[str, str],
    send: Callable[[Any, Sent], None],
    *,
    connect: Connect = connect_langfuse,
) -> ExportResult:
    """Connect to ``host`` with the keys among ``secrets`` and let ``send`` send through the client.

    ``send(api, sent)`` records what Langfuse accepted in ``sent``. Prints the number of units
    sent. It raises nothing: the result carries a warning for the report when anything failed.
    """
    sent = Sent()
    problem = None
    try:
        missing = [name for name in SECRET_NAMES if not secrets.get(name, "").strip()]
        if missing:
            problem = f"missing secret {', '.join(missing)}"
        else:
            api = connect(host, secrets[PUBLIC_KEY_SECRET], secrets[SECRET_KEY_SECRET])
            send(api, sent)
    # No failure of the export may change the result of the run.
    except Exception as failure:
        problem = describe_failure(failure)
    result = ExportResult(sent.traces, sent.observations, sent.scores)
    print(
        f"Langfuse export: {result.units} units sent ({result.traces} traces, "
        f"{result.observations} observations, {result.scores} scores)."
    )
    if problem is None:
        return result
    warning = f"The Langfuse export failed after {result.units} units were sent: {problem}."
    print(f"warning: {warning}", file=sys.stderr)
    return ExportResult(sent.traces, sent.observations, sent.scores, (warning,))


def describe_failure(failure: Exception) -> str:
    """The failure without its message, which could quote a request, an answer or a key."""
    if isinstance(failure, Rejected):
        return str(failure)
    if isinstance(failure, ModuleNotFoundError):
        return f"the Python package {failure.name} is not installed (the agent-eval extra)"
    status = getattr(failure, "status_code", None)
    answered = f" (HTTP status {status})" if isinstance(status, int) else ""
    return type(failure).__name__ + answered


def send_trace(api: Any, spans: list[dict[str, Any]], sent: Sent, *, scope_name: str) -> None:
    """Send the spans of one trace under the instrumentation scope ``scope_name``."""
    response = api.opentelemetry.export_traces(
        resource_spans=[
            {
                "resource": {"attributes": []},
                "scopeSpans": [{"scope": {"name": scope_name}, "spans": spans}],
            }
        ]
    )
    # An OTLP answer names what it did not take under partialSuccess.
    partial = getattr(response, "partialSuccess", None) or {}
    rejected = int(partial.get("rejectedSpans", 0))
    accepted = len(spans) - rejected
    sent.observations += accepted
    sent.traces += 1 if accepted else 0
    if rejected:
        raise Rejected(f"Langfuse rejected {rejected} of {len(spans)} observations of a trace")


def send_scores(api: Any, scores: Sequence[dict[str, Any]], sent: Sent) -> None:
    """Send the scores in as few requests as the body limit allows."""
    for batch in _batches(scores):
        response = api.scores.create(request=batch)
        rejected = getattr(response, "rejected", 0)
        sent.scores += len(batch) - rejected
        if rejected:
            raise Rejected(f"Langfuse rejected {rejected} of {len(batch)} scores")


def _batches(scores: Sequence[dict[str, Any]]) -> Iterator[list[dict[str, Any]]]:
    """The scores in as few requests as the body limit allows: requests are rate limited."""
    batch: list[dict[str, Any]] = []
    size = 0
    for score in scores:
        # The escaped form is the longest one a client may send; one more for the separator.
        length = len(json.dumps(score)) + 1
        if batch and size + length > _SCORE_BATCH_BYTES:
            yield batch
            batch, size = [], 0
        batch.append(score)
        size += length
    if batch:
        yield batch


def stable_id(length: int, *parts: str | int) -> str:
    """An id of ``length`` hexadecimal digits that is the same whenever the parts are."""
    return hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()[:length]


def nanoseconds(moment: datetime) -> str:
    """The OTLP timestamp of ``moment``: nanoseconds since the epoch, as text."""
    return str((moment - _EPOCH) // timedelta(microseconds=1) * 1000)
