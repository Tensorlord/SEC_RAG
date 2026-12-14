"""Search checks: run facts, filings and companies cases through the service and compare.

Each case is sent as its request and the answer is compared field by field with what the case
expects. A mismatch names the field and both values. The expected values come from the case, which
took them from the filing or from EDGAR, never from the service.

Fields compared:

- ``facts``: ``status`` (and ``reason`` when the case states one) for a case that expects a status;
  for a case that expects a fact: ``status`` ``ok``, then ``unit``, ``value`` (as a decimal number),
  ``period_end`` and ``accession`` of the fact of that unit, and ``period_start`` only when the
  answer states one. The service answers without ``start_date`` (it returns the longest duration of
  the report), so the start of the period is checked through the value.
- ``filings``: ``status``, ``reason`` when the case states one, and ``bundles`` (the accessions of
  each bundle, in any order). A catalog that must be refreshed first is refreshed, as an agent
  would, and the search repeated.
- ``companies``: ``status`` ``ok`` and ``expected_cik`` among the matches.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from sec_rag.pipeline_eval.cases import (
    CompaniesCase,
    FactsCase,
    FilingsCase,
    Kind,
    LoadedCase,
)
from sec_rag.pipeline_eval.service_client import Reply, ServiceClient, ServiceRunStop

SEARCH_KINDS: tuple[Kind, ...] = ("facts", "filings", "companies")
_OK = "ok"
_REFRESH_REQUIRED = "refresh_required"


@dataclass(frozen=True)
class Mismatch:
    """One field of the answer that is not what the case expects."""

    field: str
    expected: str
    actual: str

    def describe(self) -> str:
        return f"{self.field}: expected {self.expected}, got {self.actual}"


@dataclass(frozen=True)
class CheckResult:
    case_id: str
    kind: Kind
    approved: bool  # only the user's approval of the current content makes a result count
    gates: bool
    mismatches: tuple[Mismatch, ...]

    @property
    def passed(self) -> bool:
        return not self.mismatches


@dataclass(frozen=True)
class ChecksRun:
    """The results, and why the run stopped sending before the last case (None when it did not)."""

    results: tuple[CheckResult, ...]
    stopped: str | None = None


@dataclass(frozen=True)
class KindSummary:
    """The counted results of one kind: only approved cases count; the others are listed."""

    kind: Kind
    counted: int
    passed: int
    unapproved: int

    @property
    def failed(self) -> int:
        return self.counted - self.passed


def run_search_checks(client: ServiceClient, cases: Sequence[LoadedCase]) -> ChecksRun:
    """Run the facts, filings and companies cases, in order, and compare each answer.

    Stops, keeping the results so far, when the client stops sending.
    """
    results: list[CheckResult] = []
    try:
        for loaded in cases:
            results.append(_check(client, loaded))
    except ServiceRunStop as stop:
        return ChecksRun(tuple(results), stop.reason)
    return ChecksRun(tuple(results))


def summarize_checks(results: Sequence[CheckResult]) -> tuple[KindSummary, ...]:
    summaries = []
    for kind in SEARCH_KINDS:
        of_kind = [result for result in results if result.kind == kind]
        counted = [result for result in of_kind if result.approved]
        summaries.append(KindSummary(
            kind, len(counted), sum(result.passed for result in counted),
            len(of_kind) - len(counted)))
    return tuple(summaries)


# --------------------------------------------------------------------------- running a case


def _check(client: ServiceClient, loaded: LoadedCase) -> CheckResult:
    case = loaded.case
    if isinstance(case, FactsCase):
        mismatches = compare_facts(case, _send(client, "facts search", case.request))
    elif isinstance(case, FilingsCase):
        mismatches = compare_filings(case, _search_filings(client, case))
    elif isinstance(case, CompaniesCase):
        mismatches = compare_companies(
            case, _send(client, "companies search", {"query": case.query}))
    else:
        raise ValueError(f"case {loaded.id} is a {loaded.kind} case; only search cases run here")
    return CheckResult(loaded.id, loaded.kind, loaded.approved, loaded.gates, tuple(mismatches))


def _request(request) -> dict[str, str]:
    return {name: value for name, value in request.model_dump().items() if value is not None}


def _send(client: ServiceClient, command: str, request) -> Reply:
    return client.call(command, request if isinstance(request, dict) else _request(request))


def _search_filings(client: ServiceClient, case: FilingsCase) -> Reply:
    request = _request(case.request)
    reply = client.call("filings search", request)
    operation_id = reply.body.get("operation_id")
    if reply.status != _REFRESH_REQUIRED or not isinstance(operation_id, str):
        return reply
    refreshed = client.call(
        "catalog refresh", {"company": request["company"], "operation_id": operation_id})
    if refreshed.status != _OK:
        return refreshed
    return client.call("filings search", {**request, "operation_id": operation_id})


# --------------------------------------------------------------------------- comparing


def compare_facts(case: FactsCase, reply: Reply) -> list[Mismatch]:
    if case.expected_status is not None:
        return _status_mismatches(reply, case.expected_status, case.expected_reason)
    mismatches = _status_mismatches(reply, _OK, None)
    if mismatches:
        return mismatches
    expected = case.expected_fact
    facts = [fact for fact in reply.body.get("facts", []) if isinstance(fact, dict)]
    matching = [fact for fact in facts if fact.get("unit") == expected.unit]
    if not matching:
        units = sorted({str(fact.get("unit")) for fact in facts})
        return [Mismatch("unit", expected.unit, ", ".join(units) or "no fact in the answer")]
    # One fact per concept, unit and end date; prefer the one that ends when the case says.
    fact = next((item for item in matching
                 if item.get("end_date") == expected.period_end.isoformat()), matching[0])
    found = [
        _compare("value", expected.value, fact.get("value"), _same_number),
        _compare("period_end", expected.period_end.isoformat(), fact.get("end_date")),
        _compare("accession", expected.accession, fact.get("accession")),
    ]
    if "start_date" in fact:
        start = None if expected.period_start is None else expected.period_start.isoformat()
        found.append(_compare("period_start", start, fact["start_date"]))
    return [mismatch for mismatch in found if mismatch is not None]


def compare_filings(case: FilingsCase, reply: Reply) -> list[Mismatch]:
    mismatches = _status_mismatches(reply, case.expected_status, case.expected_reason)
    expected = _bundle_set(case.expected_bundles)
    actual = _bundle_set(
        bundle.get("accessions", []) for bundle in reply.body.get("bundles", [])
        if isinstance(bundle, dict))
    if expected != actual:
        mismatches.append(Mismatch("bundles", _describe_bundles(expected),
                                   _describe_bundles(actual)))
    return mismatches


def compare_companies(case: CompaniesCase, reply: Reply) -> list[Mismatch]:
    mismatches = _status_mismatches(reply, _OK, None)
    if mismatches:
        return mismatches
    ciks = [match.get("cik") for match in reply.body.get("matches", [])
            if isinstance(match, dict)]
    if case.expected_cik not in ciks:
        return [Mismatch("expected_cik", case.expected_cik,
                         ", ".join(str(cik) for cik in ciks) or "no match")]
    return []


def _status_mismatches(reply: Reply, status: str, reason: str | None) -> list[Mismatch]:
    mismatches = []
    if reply.status != status:
        mismatches.append(Mismatch("status", status, reply.status))
    # A case that names no reason does not constrain it.
    if reason is not None and reply.body.get("reason") != reason:
        mismatches.append(Mismatch("reason", reason, str(reply.body.get("reason"))))
    return mismatches


def _compare(field: str, expected: Any, actual: Any,
             same: Callable[[Any, Any], bool] = lambda a, b: a == b) -> Mismatch | None:
    return None if same(expected, actual) else Mismatch(field, str(expected), str(actual))


def _same_number(expected: str, actual: Any) -> bool:
    if isinstance(actual, bool) or not isinstance(actual, str | int | float):
        return False
    try:
        return Decimal(expected) == Decimal(str(actual))
    except InvalidOperation:
        return False


def _bundle_set(bundles) -> Counter[tuple[str, ...]]:
    return Counter(tuple(sorted(bundle)) for bundle in bundles)


def _describe_bundles(bundles: Counter[tuple[str, ...]]) -> str:
    return "; ".join(" + ".join(bundle) for bundle in sorted(bundles.elements())) or "none"
