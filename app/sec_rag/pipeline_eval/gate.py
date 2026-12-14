"""The gate of the pipeline evaluation: the production variant and the search checks against the
configured thresholds.

The exit codes are those of the agent evaluation: 0 the gate passed, 1 it failed, 2 the run cannot
be graded. A run cannot be graded when a stack, corpus, secret or provider failure ended or
falsified it (a fault), when the production variant did not run, when the reranker fell back to
the index's order (the measured variant is then not the configured one), when the search checks
stopped before the last case, or when nothing in the run gates.

Each threshold is a minimum over the approved gating cases: the mean
``evidence_recall_at_budget`` of the retrieval cases and the pass share of the facts, filings and
companies cases. A threshold over no gating case is not decided and does not fail the gate. While
``thresholds.provisional`` is true no threshold is applied: a run that can be graded exits 0 with
the status ``provisional``, and the report says so.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from sec_rag.pipeline_eval.retrieval_summary import VariantSummary
from sec_rag.pipeline_eval.search_checks import CheckResult
from sec_rag.pipeline_eval.settings import Thresholds

GateStatus = Literal["passed", "failed", "provisional", "incomplete"]
EXIT_CODES: dict[GateStatus, int] = {"passed": 0, "failed": 1, "provisional": 0, "incomplete": 2}
RECALL_THRESHOLD = "evidence_recall_at_budget"
# The threshold of each kind of search check.
PASS_SHARE_THRESHOLDS = {
    "facts": "facts_pass_share",
    "filings": "filings_pass_share",
    "companies": "companies_pass_share",
}


@dataclass(frozen=True)
class ThresholdResult:
    """One threshold: its value over ``counted`` gating cases and whether it holds.

    ``met`` is None when the threshold is not set or no gating case counts into it.
    """

    name: str
    minimum: float | None
    value: float | None
    counted: int
    met: bool | None


@dataclass(frozen=True)
class GateResult:
    status: GateStatus
    provisional: bool
    thresholds: tuple[ThresholdResult, ...]
    incomplete_reasons: tuple[str, ...]

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.status]

    @property
    def failing(self) -> tuple[str, ...]:
        return tuple(result.name for result in self.thresholds if result.met is False)


def _threshold(name: str, minimum: float | None, value: float | None,
               counted: int) -> ThresholdResult:
    met = None if minimum is None or value is None or not counted else value >= minimum
    return ThresholdResult(name, minimum, value, counted, met)


def evaluate_gate(
    *,
    retrieval: VariantSummary | None,
    checks: Sequence[CheckResult],
    checks_stopped: str | None,
    thresholds: Thresholds,
    faults: Sequence[str] = (),
) -> GateResult:
    """Decide a gate run.

    ``retrieval`` is the production variant's summary (None when the run had no retrieval case
    or did not get to run it), ``checks`` the search checks, ``checks_stopped`` why they stopped
    early, ``faults`` the failures that ended the run, in words for the report.
    """
    limits = thresholds.values()
    results = [_threshold(
        RECALL_THRESHOLD, limits[RECALL_THRESHOLD],
        None if retrieval is None else retrieval.gating_recall,
        0 if retrieval is None or retrieval.status != "ok" else retrieval.gating_cases)]
    for kind, name in PASS_SHARE_THRESHOLDS.items():
        gating = [check for check in checks if check.kind == kind and check.gates]
        share = sum(check.passed for check in gating) / len(gating) if gating else None
        results.append(_threshold(name, limits[name], share, len(gating)))

    incomplete = list(faults)
    if retrieval is not None:
        if retrieval.status != "ok":
            incomplete.append(f"the production variant did not run: {retrieval.reason}")
        elif retrieval.reranker_fallbacks:
            incomplete.append(
                f"the reranker failed on {retrieval.reranker_fallbacks} cases and the index's "
                "order was used, so the measured variant is not the configured one")
    if checks_stopped is not None:
        incomplete.append(f"the search checks stopped before the last case: {checks_stopped}")
    if not faults and not any(result.counted for result in results):
        incomplete.append("nothing in this run gates: no approved gating case was graded")

    status: GateStatus
    if incomplete:
        status = "incomplete"
    elif thresholds.provisional:
        status = "provisional"
    elif any(result.met is False for result in results):
        status = "failed"
    else:
        status = "passed"
    return GateResult(status, thresholds.provisional, tuple(results), tuple(incomplete))
