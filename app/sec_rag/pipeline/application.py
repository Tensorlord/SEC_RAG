"""Transport-neutral application contract for SEC filing commands."""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any

from sec_rag.catalog import _company, parse_period
from sec_rag.errors import CompanyDirectoryUnavailable, ConfigurationError
from sec_rag.facts.query import CONCEPT_NAME, is_cik
from sec_rag.pipeline.chunk_index import ChunkFilters
from sec_rag.pipeline.company_directory import normalized_words
from sec_rag.pipeline.job_failure import PRIMARY_DOCUMENT_UNAVAILABLE, stored_failure_code
from sec_rag.pipeline.job_payload import PRIMARY_DOCUMENT_FIELD
from sec_rag.pipeline.operation_lifecycle import (
    ExpiredOperation,
    InvalidOperationRequest,
    OperationLifecycle,
)
from sec_rag.pipeline.retrieval import current_evidence_progress, track_evidence_progress
from sec_rag.pipeline.stage_events import (
    COMPANIES_SEARCH_FINISHED,
    EVIDENCE_SEARCH_FINISHED,
    FACTS_SEARCH_FINISHED,
    FILINGS_SEARCH_FINISHED,
    emit_stage_event,
)

logger = logging.getLogger(__name__)

RESPONSE_ENVELOPE_VERSION = 1

# The commands whose finish is one event with a duration and the response status.
_TIMED_SEARCH_EVENTS = {
    "facts search": FACTS_SEARCH_FINISHED,
    "filings search": FILINGS_SEARCH_FINISHED,
    "companies search": COMPANIES_SEARCH_FINISHED,
}

COMMANDS = frozenset({
    "filings search", "catalog refresh", "filings index", "jobs status",
    "evidence search", "facts search", "companies search",
})
_FIELDS = {
    "catalog refresh": {"company", "operation_id", "period", "form"},
    "filings index": {"accessions", "operation_id", "original_only_confirmed"},
    "jobs status": {"job_id", "operation_id"},
    "evidence search": {"question", "accessions", "operation_id", "original_only_confirmed"},
    "filings search": {"company", "period", "form", "operation_id"},
    "facts search": {"company", "period", "form", "concept"},
    "companies search": {"query"},
}
_REQUIRED_FIELDS = {
    "filings search": ("company",), "catalog refresh": ("company", "operation_id"),
    "filings index": ("accessions", "operation_id"), "jobs status": ("job_id", "operation_id"),
    "evidence search": ("question", "accessions", "operation_id"),
    "facts search": ("company", "concept"),
    "companies search": ("query",),
}
_NONBLANK_STRING_FIELDS = frozenset({
    "company", "period", "form", "question", "concept", "job_id", "operation_id"})
# The fixed message for a ``concept`` that is not an element name (a phrase, a prefixed name).
CONCEPT_MESSAGE = (
    "concept must be an XBRL element name without a prefix, letters and digits only, "
    "such as NetIncomeLoss")
_ACCESSION_PATTERN = r"\d{10}-\d{2}-\d{6}"
_FORMS = frozenset({"10-K", "10-K/A", "10-Q", "10-Q/A"})
_BUNDLE_COMMANDS = frozenset({"filings index", "evidence search"})
# Commands that start no operation, keep no state and answer without a ``deadline``.
_STATELESS_COMMANDS = frozenset({"facts search", "companies search"})
# The commands that read the company directory, so the only ones it can leave unanswered.
_DIRECTORY_COMMANDS = frozenset({"facts search", "companies search"})
# The longest ``companies search`` query, in characters as sent. Exported as ``max_length``.
COMPANY_QUERY_MAX_CHARACTERS = 200
# The four ``invalid_request`` causes of ``companies search`` and their fixed messages. A
# message never repeats or describes any part of the request.
QUERY_MALFORMED_MESSAGE = 'The request must be one JSON object with the single field "query", a string.'
QUERY_TOO_LONG_MESSAGE = (
    f"The query is too long: at most {COMPANY_QUERY_MAX_CHARACTERS} characters are allowed.")
QUERY_UNPRINTABLE_MESSAGE = (
    "The query contains a character that cannot be printed, such as a tab or a line break inside the text.")
QUERY_NO_WORD_MESSAGE = "The query has no letter or digit to search for."
# The answer when the company directory has no catalog to answer from.
COMPANY_DIRECTORY_UNAVAILABLE_MESSAGE = (
    "The company directory is temporarily unavailable; retry in a few seconds.")
# The version of the request contract: the fields, types and rules of every command, exported to
# the client's contract.json and declared by each HTTP request in its route (``/v2/...``). Raised
# when a change refuses requests that the previous version accepted; version 2 replaced the
# ``question`` of ``facts search`` with the required ``concept``.
REQUEST_CONTRACT_VERSION = 2
# The answer to a request that declares another contract version: names the supported version
# and never repeats the request.
UNSUPPORTED_CONTRACT_VERSION_MESSAGE = (
    f"This service accepts request contract version {REQUEST_CONTRACT_VERSION} only. "
    "Update the sec-rag client to 0.3.0 or later.")


class InvalidRequest(ValueError):
    """The command or request does not satisfy the public contract."""


@dataclass(frozen=True)
class RequestContext:
    """Per-request identity; ``deadline`` is wall-clock epoch seconds.

    ``request_id`` is the id a transport gave the request (the HTTP service returns it to the
    caller); the search stage events carry it so a caller can find the event of its request.
    """

    caller: str
    transport: str
    deadline: float
    request_id: str | None = None


@dataclass
class _BundleScope:
    """The filings a bundle command may use, or the answer that replaces running it."""

    bundle: list[str] | None = None  # the complete returned bundle that was requested
    excluded: list[str] | None = None  # amendments dropped by a confirmed original-only scope
    result: dict[str, Any] | None = None


class Application:
    """Dispatch validated command requests to capability services."""

    def __init__(self, *, catalog, catalog_search, catalog_refresher, pipeline, worker, jobs, retrieval,
                 embedder, index, reranker, facts, foreground_timeout_seconds,
                 poll_interval_seconds, response_reserve_seconds, operation_store=None, selection_store=None,
                 company_directory=None, facts_loader=None, clock=time.time, sleep=asyncio.sleep,
                 monotonic=time.monotonic):
        self.catalog = catalog
        self.catalog_search = catalog_search
        self.catalog_refresher = catalog_refresher
        self.pipeline = pipeline
        self.worker = worker
        self.jobs = jobs
        self.retrieval = retrieval
        self.embedder, self.index, self.reranker = embedder, index, reranker
        self.facts = facts
        # Loads the facts of a company the store holds none of; None answers from the store alone.
        self.facts_loader = facts_loader
        self.company_directory = company_directory
        self.foreground_timeout_seconds = foreground_timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self.response_reserve_seconds = response_reserve_seconds
        # Epoch seconds: every deadline that is persisted or returned must be
        # meaningful to other processes and remote callers. asyncio.timeout and
        # sleeps only ever receive durations computed as ``deadline - clock()``.
        self.clock = clock
        self.sleep = sleep
        self.monotonic = monotonic  # durations of stage events; never a deadline
        self.lifecycle = (OperationLifecycle(operation_store, selection_store or operation_store,
                                              foreground_timeout_seconds, clock=clock)
                          if operation_store is not None else None)

    async def execute(self, command: str, request: dict[str, Any], context: RequestContext) -> dict[str, Any]:
        if command == "evidence search":
            return await self._execute_evidence_search(request, context)
        started = self.monotonic()
        response = await self._execute(command, request, context)
        event = _TIMED_SEARCH_EVENTS.get(command)
        if event is not None:
            emit_stage_event(event, request_id=_event_request_id(context),
                             status=response["status"],
                             duration_seconds=self.monotonic() - started)
        return response

    async def _execute_evidence_search(self, request, context) -> dict[str, Any]:
        """Run an evidence search and emit its one event, whatever the response status is.

        The event is emitted when the search itself began (not for a request refused or
        answered before it, such as an invalid request or an incomplete bundle), also when it
        failed or timed out: the stages that ended before the failure are reported, the rest is
        null.
        """
        with track_evidence_progress() as progress:
            response = await self._execute("evidence search", request, context)
        if progress.started is not None:
            emit_stage_event(
                EVIDENCE_SEARCH_FINISHED, request_id=_event_request_id(context),
                status=response["status"],
                duration_seconds=self.monotonic() - progress.started,
                **_evidence_stage_fields(progress.stages, progress.passage_count))
        return response

    async def _execute(self, command: str, request: dict[str, Any], context: RequestContext) -> dict[str, Any]:
        try:
            _validate(command, request)
            if not isinstance(context, RequestContext) or not context.transport:
                raise InvalidRequest("A transport context is required")
            operation = state = None
            operation_deadline = context.deadline
            was_paused = False
            if (command in _BUNDLE_COMMANDS and request.get("original_only_confirmed") is True
                    and self.lifecycle is not None):
                # validate() resumes a paused operation, so ask first.
                was_paused = await self.lifecycle.is_paused(request["operation_id"])
            if command not in _STATELESS_COMMANDS and not (
                    command == "filings search" and not request.get("operation_id")):
                if self.lifecycle is None:
                    raise InvalidRequest("Operation state is unavailable")
                operation, state, operation_deadline = await self.lifecycle.validate(command, request)

            if command in {"filings search", "facts search"} and not request.get("period"):
                result = {"status": "needs_user_choice", "reason": "period_required"}
            else:
                request_deadline = (context.deadline if command == "jobs status" else
                                    min(context.deadline, operation_deadline))
                async with asyncio.timeout(max(0.001, request_deadline - self.clock())):
                    scope = None
                    if command in _BUNDLE_COMMANDS:
                        scope = await self._bundle_scope(request, state, was_paused)
                    if scope is not None and scope.result is not None:
                        result = scope.result
                    else:
                        result = await self._dispatch(command, request, RequestContext(
                            context.caller, context.transport, request_deadline,
                            context.request_id))
                        if scope is not None:
                            result = await self._complete_bundle_result(
                                command, state, scope, result)
                if command == "filings search" and not request.get("operation_id"):
                    if self.lifecycle is None:
                        raise InvalidRequest("Operation state is unavailable")
                    operation_id, deadline = await self.lifecycle.begin(request, result)
                    result = {**result, "operation_id": operation_id, "deadline": deadline}
                elif operation is not None:
                    deadline = await self.lifecycle.finish(
                        operation, state, result, operation_id=request["operation_id"],
                        command=command, request=request)
                    if command == "filings search":
                        result = {**result, "operation_id": request["operation_id"], "deadline": deadline}
                    elif result.get("status") == "needs_user_choice":
                        result = {**result, "deadline": deadline}
            if command == "filings search" and not request.get("operation_id") and "operation_id" not in result:
                if self.lifecycle is None:
                    raise InvalidRequest("Operation state is unavailable")
                operation_id, deadline = await self.lifecycle.begin(request, result)
                result.update({"operation_id": operation_id, "deadline": deadline})
            return {"version": RESPONSE_ENVELOPE_VERSION, "status": str(result.pop("status", "ok")),
                    "body": result, "error_class": None}
        except InvalidRequest as exc:
            return _error("invalid_request", "invalid_request", str(exc))
        except InvalidOperationRequest as exc:
            return _error("invalid_request", "invalid_request", str(exc))
        except ExpiredOperation:
            return {"version": RESPONSE_ENVELOPE_VERSION, "status": "timeout", "body": {}, "error_class": None}
        except ConfigurationError:
            return _error("configuration_error", "configuration_error", "Application configuration is unavailable or invalid.")
        except TimeoutError:
            return {"version": RESPONSE_ENVELOPE_VERSION, "status": "timeout", "body": {}, "error_class": None}
        except CompanyDirectoryUnavailable as exc:
            if command in _DIRECTORY_COMMANDS:
                return _error("service_unavailable", "service_unavailable",
                              COMPANY_DIRECTORY_UNAVAILABLE_MESSAGE)
            return _internal_error(command, exc)  # no other command reads the directory
        except Exception as exc:
            return _internal_error(command, exc)

    async def _bundle_scope(self, request, state, was_paused: bool) -> _BundleScope:
        """Apply the incomplete-bundle rules before a bundle command runs.

        A bundle with an amendment that is known unavailable is offered to the host
        without running anything. The host may confirm the original filing alone
        (``original_only_confirmed``) only after that offer, for that exact filing; a
        later request for the original alone then uses and discloses the narrowed scope.
        """
        accessions = request["accessions"]
        confirmation = request.get("original_only_confirmed")
        bundles = state.get("bundles", [])
        bundle = next((entry for entry in bundles if entry == accessions), None)
        narrowed = next(
            (entry for entry in bundles if len(entry) > 1 and entry[:1] == accessions), None)
        if confirmation is True:
            offer = state.get("original_offer")
            if (not was_paused or narrowed is None or not offer
                    or offer.get("accessions") != accessions):
                raise InvalidRequest("Original-only scope requires a previously offered user choice")
            state["original_scope"] = list(accessions)
        elif confirmation is False:
            state.pop("original_scope", None)
        if bundle is not None:
            return _BundleScope(bundle=bundle, result=await self._offer_original(state, bundle))
        if (state.get("original_scope") == accessions
                and await self._unavailable_among(narrowed[1:])):
            return _BundleScope(excluded=narrowed[1:])
        return _BundleScope(result={"status": "bundle_incomplete", "reason": "select_complete_bundle"})

    async def _complete_bundle_result(self, command, state, scope, result):
        """Offer the original alone when running the bundle just made an amendment unavailable."""
        if command == "filings index" and scope.bundle is not None and result.get("status") == "failed":
            result = await self._offer_original(state, scope.bundle) or result
        if scope.excluded:
            result = {**result, "excluded_accessions": scope.excluded, "scope": "original_only"}
        return result

    async def _offer_original(self, state, bundle: list[str]) -> dict[str, Any] | None:
        if len(bundle) < 2 or not await self._unavailable_among(bundle[1:]):
            return None
        state["original_offer"] = {"accessions": bundle[:1]}
        return {"status": "needs_user_choice", "reason": "bundle_incomplete",
                "bundle_status": "bundle_incomplete", "original_accessions": bundle[:1],
                "excluded_accessions": bundle[1:]}

    async def _unavailable_among(self, accessions) -> list[str]:
        """Accessions whose newest job failed because the filing has no usable document."""
        found = []
        for accession in accessions:
            jobs = await self.jobs.list_for_accession(
                accession, ("ready", "failed", "queued", "running"))
            newest = jobs[-1] if jobs else None  # creation order
            if (newest is not None and newest.status == "failed"
                    and not any(job.status == "ready" for job in jobs)
                    and stored_failure_code(newest.error) == PRIMARY_DOCUMENT_UNAVAILABLE):
                found.append(accession)
        return found

    async def _dispatch(self, command, request, context):
        if command == "filings search":
            return await self.catalog_search.search(
                request["company"], request.get("period"), request.get("form")
            )
        if command == "catalog refresh":
            return await self.catalog_refresher.refresh(request["company"])
        if command == "filings index":
            jobs = []
            deadline = min(context.deadline, self.clock() + self.foreground_timeout_seconds)
            wait_deadline = deadline - self.response_reserve_seconds
            for accession in request["accessions"]:
                filing = await self.catalog.filing(accession)
                if filing is None:
                    return {"status": "failed", "reason": "filing_not_in_catalog"}
                payload = {"accession": accession, "cik": str(filing["cik"]).zfill(10),
                           "form": filing["form"], "year": int(filing["filing_date"][:4]),
                           PRIMARY_DOCUMENT_FIELD: filing.get("primary_document") or filing.get("primaryDocument"),
                           "source_url": filing.get("primary_document_url")}
                # The key names the filing, not the caller: one indexed generation per
                # filing. The caller stays in the worker id below and in transport audit.
                job = await self.pipeline.submit(f"filing:{accession}", payload)
                if job.status != "ready" and self.worker is not None:
                    try:
                        await self.worker.run_once(f"cli:{context.caller}")
                    except Exception:
                        # A pipeline stage failure is terminal and persisted by
                        # Pipeline.run_once; an unrecorded worker failure is internal.
                        job = await self.jobs.get(job.id)
                        if job.status != "failed":
                            raise
                    job = await self.jobs.get(job.id)
                while job.status not in {"ready", "failed"} and self.clock() < wait_deadline:
                    await self.sleep(min(self.poll_interval_seconds, max(0, wait_deadline - self.clock())))
                    job = await self.jobs.get(job.id)
                jobs.append({"job_id": str(job.id), "status": job.status, "accession": accession})
            statuses = {job["status"] for job in jobs}
            status = "failed" if "failed" in statuses else "ready" if statuses == {"ready"} else "running"
            return {"status": status, "jobs": jobs}
        if command == "jobs status":
            try:
                job = await self.jobs.get(uuid.UUID(request["job_id"]))
            except (ValueError, KeyError):
                return {"status": "failed", "reason": "job_not_found"}
            code = stored_failure_code(job.error)
            # A failed job shows its fixed code only; the operator log has the detail.
            return {"status": job.status, "job_id": str(job.id), "manifest": job.manifest,
                    "error": None if code is None else {"code": code}}
        if command == "evidence search":
            filters = ChunkFilters(accessions=tuple(request["accessions"]),
                                   cik=request.get("company"), form=request.get("form"),
                                   year=request.get("year"))
            # Only the generation published by a ready job is searchable; an accession
            # without one yields no passages and so reports evidence_absent.
            progress = current_evidence_progress()
            if progress is not None:
                progress.started = self.monotonic()
            published = await self._published_generations(request["accessions"])
            hits = await self.retrieval(request["question"], embedder=self.embedder,
                                        index=self.index, reranker=self.reranker, filters=filters,
                                        allowed_accessions=set(request["accessions"]),
                                        published_generations=published)
            if progress is not None:
                progress.stages = getattr(hits, "stages", None)  # a retrieval that reports none: nulls
                progress.passage_count = len(hits)
            if not hits:
                return {"status": "evidence_absent", "passages": []}
            return {"status": "ok", "passages": [
                {"accession": hit.chunk.accession, "start": hit.chunk.start,
                 "end": hit.chunk.end, "label": hit.chunk.label, "text": hit.chunk.text}
                for hit in hits]}
        if command == "companies search":
            return await self._directory().search(request["query"])
        if command == "facts search":
            return await self._search_facts(request, context)
        raise InvalidRequest("Unknown command")

    async def _search_facts(self, request, context) -> dict[str, Any]:
        """Resolve ``company`` to one CIK, then answer from that registrant's facts.

        A CIK (one to ten digits) is used as it is. Any other value must be, whole, a ticker or a
        full name of the company directory, the list ``companies search`` reads: no CIK and
        several CIKs are answered with a choice for the user, never with a guess.
        """
        company = request["company"].strip()
        if is_cik(company):
            cik = company.zfill(10)
        else:
            matches = await self._directory().listed_as(company)
            if len(matches) > 1:
                return {"status": "needs_user_choice", "reason": "ambiguous_company",
                        "candidates": matches, "source": "xbrl"}
            if not matches:
                return {"status": "needs_user_choice", "reason": "company_not_resolved",
                        "source": "xbrl"}
            cik = matches[0]["cik"]
        if self.facts_loader is not None:
            await self.facts_loader.load_missing(cik, max(0.001, context.deadline - self.clock()))
        return await asyncio.to_thread(
            self.facts.search, {**request, "company": cik},
            max(0.001, context.deadline - self.clock())
        )

    def _directory(self):
        if self.company_directory is None:
            raise ConfigurationError("The company directory is not configured")
        return self.company_directory

    async def _published_generations(self, accessions) -> dict[str, str]:
        """Map each accession to the generation of its newest ready job."""
        published: dict[str, str] = {}
        for accession in accessions:
            for job in await self.jobs.list_for_accession(accession, ("ready",)):
                generation = (job.manifest or {}).get("generation")
                if generation:
                    published[accession] = generation  # creation order: the newest wins
        return published


def request_contract() -> dict[str, Any]:
    """The request contract of every command, derived from the tables ``_validate`` enforces.

    A field that ``_validate`` has no rule for is an error here, so the contract cannot
    silently omit a rule when a field is added to ``_FIELDS``.
    """
    def field_contract(name: str) -> dict[str, Any]:
        if name == "accessions":
            return {"type": "array", "min_items": 1, "unique": True,
                    "items": {"type": "string", "pattern": f"^{_ACCESSION_PATTERN}$"}}
        if name == "original_only_confirmed":
            return {"type": "boolean"}
        if name == "query":
            return {"type": "string", "non_blank": True, "max_length": COMPANY_QUERY_MAX_CHARACTERS}
        if name not in _NONBLANK_STRING_FIELDS:
            raise ValueError(f"Request field {name!r} has no contract")
        contract: dict[str, Any] = {"type": "string", "non_blank": True}
        if name == "job_id":
            contract["format"] = "uuid"
        if name == "form":
            contract["enum"] = sorted(_FORMS)
        if name == "concept":
            contract["pattern"] = f"^{CONCEPT_NAME.pattern}$"
        return contract

    return {"version": REQUEST_CONTRACT_VERSION, "commands": {
        command: {"required": list(_REQUIRED_FIELDS[command]),
                  "fields": {name: field_contract(name) for name in sorted(_FIELDS[command])}}
        for command in sorted(COMMANDS)}}


def _validate(command: str, request: Any) -> None:
    if command not in COMMANDS:
        raise InvalidRequest("Unknown command")
    if command == "companies search":
        _validate_company_query(request)
        return
    if not isinstance(request, dict) or request.keys() - _FIELDS[command]:
        raise InvalidRequest("Request must be one JSON object with supported fields")
    required = _REQUIRED_FIELDS[command]
    if any(field not in request for field in required):
        raise InvalidRequest("Required request fields are missing")
    for key, value in request.items():
        if key == "accessions":
            if (not isinstance(value, list) or not value
                    or any(not isinstance(item, str) or not re.fullmatch(_ACCESSION_PATTERN, item)
                           for item in value) or len(set(value)) != len(value)):
                raise InvalidRequest("accessions must be a nonempty unique SEC accession list")
        elif key == "original_only_confirmed":
            if not isinstance(value, bool):
                raise InvalidRequest("original_only_confirmed must be a boolean")
        elif key == "year":
            if type(value) is not int or value < 1900:
                raise InvalidRequest("year must be an integer")
        elif key in _NONBLANK_STRING_FIELDS and (
            not isinstance(value, str) or not value.strip()
        ):
            raise InvalidRequest(f"{key} must be a nonempty string")
    if command == "jobs status":
        try:
            uuid.UUID(request["job_id"])
        except ValueError as exc:
            raise InvalidRequest("job_id must be a UUID") from exc
    if command in {"filings search", "catalog refresh"}:
        try:
            _company(request["company"])
        except ValueError:
            raise InvalidRequest("company must be a ticker, a company name or a CIK") from None
    if command == "filings search" and "period" in request:
        try:
            parse_period(request["period"])
        except ValueError:
            raise InvalidRequest(
                "period must be latest, an ISO report date, FY2024 or Q3 FY2024") from None
    if "concept" in request and not CONCEPT_NAME.fullmatch(request["concept"]):
        raise InvalidRequest(CONCEPT_MESSAGE)
    if "form" in request and request["form"] not in _FORMS:
        raise InvalidRequest("Unsupported filing form")


def _validate_company_query(request: Any) -> None:
    """Validate a ``companies search`` request; the first cause that applies decides the message."""
    if not isinstance(request, dict) or set(request) != {"query"} or not isinstance(request["query"], str):
        raise InvalidRequest(QUERY_MALFORMED_MESSAGE)
    query = request["query"]
    if len(query) > COMPANY_QUERY_MAX_CHARACTERS:
        raise InvalidRequest(QUERY_TOO_LONG_MESSAGE)
    if not query.strip().isprintable():
        raise InvalidRequest(QUERY_UNPRINTABLE_MESSAGE)
    if not normalized_words(query):
        raise InvalidRequest(QUERY_NO_WORD_MESSAGE)


def _event_request_id(context: Any) -> str | None:
    """The request id for a stage event; None when the context has none (or is not a context,
    which ``_execute`` answers as an invalid request)."""
    request_id = getattr(context, "request_id", None)
    return request_id if isinstance(request_id, str) else None


def _evidence_stage_fields(stages, passage_count: int) -> dict[str, Any]:
    """The stage fields of an evidence search; stages that did not end (or a retrieval that
    reports none) give nulls."""
    return {name: getattr(stages, name, None) for name in (
        "embed_seconds", "search_seconds", "rerank_seconds", "candidate_count",
        "embedding_tokens", "rerank_tokens")} | {"passage_count": passage_count}


def _log_internal_error(command: str, exc: Exception) -> None:
    """Log the whole exception for the operator; the response stays a fixed message."""
    logger.error("Unexpected error executing %r", command, exc_info=exc)


def _internal_error(command: str, exc: Exception) -> dict[str, Any]:
    _log_internal_error(command, exc)
    return _error("internal_error", "internal_error", "Requested evidence is temporarily unavailable.")


def _error(status: str, error_class: str, message: str) -> dict[str, Any]:
    return {"version": RESPONSE_ENVELOPE_VERSION, "status": status,
            "body": {"message": message}, "error_class": error_class}
