"""The gate: case results, layer metrics and the decision that sets the exit code.

:func:`evaluate_gate` takes the plan of a run and the checked sessions it produced. The result
is ``passed`` (exit 0), ``failed`` (exit 1) or ``incomplete`` (exit 2). A run is incomplete when
the harness reports a fault, when a planned session has no result, or when too many judge calls
failed; an incomplete run is never passed, whatever its sessions did.

The gate passes when, for every gating agent configuration, every gating case passes and every
layer metric meets its threshold. A case gates when the user approved its current content and
it is not marked as non-gating.

An answer case is graded only while every rubric item of its content is calibrated for the judge
model; otherwise its outcome is ``not_graded``, which is no pass. A run is also incomplete when
nothing in it gates, and when an approved answer case of a gating configuration is not graded:
neither run can say that the agents pass.

A case whose sessions wait for the user's verdict on a value that the answer took from another
source (``needs_review``) is no pass and no failure: the run is incomplete when such a case
belongs to a gating configuration, because the verdict is still to come.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Literal

from sec_rag.agent_eval.assertions import SessionAssessment, content_items
from sec_rag.agent_eval.cases import AnswerCase, LoadedCase
from sec_rag.agent_eval.judge import JudgeCounts
from sec_rag.agent_eval.session_plan import RunPlan
from sec_rag.agent_eval.settings import AgentConfiguration, Bound, Layer, share_within
from sec_rag.case_approval import ApprovalState

GateStatus = Literal["passed", "failed", "incomplete"]
EXIT_CODES: dict[GateStatus, int] = {"passed": 0, "failed": 1, "incomplete": 2}
CaseOutcome = Literal["passed", "failed", "not_finished", "not_graded", "needs_review"]
MetricName = Literal["trigger_recall", "false_trigger_rate", "answer_case_pass_share"]


@dataclass(frozen=True)
class SessionResult:
    assessment: SessionAssessment
    passed: bool


@dataclass(frozen=True)
class CaseResult:
    """The sessions of one case with one agent configuration."""

    agent: str
    agent_gating: bool
    layer: Layer
    case_id: str
    gating: bool  # of the case: approved in its current content and not marked non-gating
    approval_state: ApprovalState
    known_gap: str | None
    sessions: tuple[SessionResult, ...]  # in the order of their run index
    runs_planned: int
    required_passes: int
    # Of an answer case: the rubric items of its content that are not calibrated.
    uncalibrated_items: tuple[str, ...] = ()

    @property
    def runs_done(self) -> int:
        return len(self.sessions)

    @property
    def passed_runs(self) -> int:
        return sum(session.passed for session in self.sessions)

    @property
    def review_runs(self) -> int:
        """The sessions that did not pass and wait for the user's verdict."""
        return sum(
            not session.passed and session.assessment.needs_review for session in self.sessions
        )

    @property
    def outcome(self) -> CaseOutcome:
        if self.uncalibrated_items:
            return "not_graded"
        if self.passed_runs >= self.required_passes:
            return "passed"
        if self.passed_runs + self.review_runs >= self.required_passes:
            return "needs_review"
        still_possible = self.passed_runs + self.runs_planned - self.runs_done
        return "not_finished" if still_possible >= self.required_passes else "failed"

    @property
    def passes_every_run(self) -> bool:
        """For a known gap: it may be made gating."""
        return self.passed_runs == self.runs_planned

    @property
    def fails_gate(self) -> bool:
        return self.agent_gating and self.gating and self.outcome == "failed"


@dataclass(frozen=True)
class Metric:
    name: MetricName
    layer: Layer
    numerator: int
    denominator: int
    threshold: float
    bound: Bound
    # None: not decided, because no approved case counts into it, sessions are missing or a
    # case that counts is not graded.
    met: bool | None

    @property
    def value(self) -> float | None:
        return self.numerator / self.denominator if self.denominator else None


@dataclass(frozen=True)
class ConfigurationResult:
    agent: AgentConfiguration
    cases: tuple[CaseResult, ...]  # by layer, then in the order of the dataset
    metrics: tuple[Metric, ...]  # of the layers of the run

    @property
    def failing_cases(self) -> tuple[CaseResult, ...]:
        """The cases that fail the gate."""
        return tuple(case for case in self.cases if case.fails_gate)

    @property
    def failing_metrics(self) -> tuple[Metric, ...]:
        """The metrics that fail the gate."""
        return tuple(
            metric for metric in self.metrics if self.agent.gating and metric.met is False
        )


@dataclass(frozen=True)
class GateResult:
    status: GateStatus
    configurations: tuple[ConfigurationResult, ...]
    incomplete_reasons: tuple[str, ...]
    gating_items: frozenset[str]  # the calibrated rubric items
    judge_counts: JudgeCounts

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.status]


def evaluate_gate(
    plan: RunPlan,
    sessions: Sequence[SessionAssessment],
    *,
    judge_counts: JudgeCounts,
    gating_items: Collection[str],
    faults: Sequence[str] = (),
) -> GateResult:
    """Decide the run of ``plan`` from its checked ``sessions``.

    ``gating_items`` are the calibrated rubric items. ``faults`` are the harness faults that
    kept the run from finishing, in words for the report.
    """
    gating_items = frozenset(gating_items)
    results = _by_planned_session(plan, sessions)
    configurations = tuple(
        _configuration(plan, agent, results, gating_items) for agent in plan.profile.agents
    )

    incomplete = list(faults)
    planned = sum(count.sessions for count in plan.session_counts())
    if len(results) < planned:
        incomplete.append(
            f"{planned - len(results)} of {planned} planned sessions have no result"
        )
    threshold = plan.settings.thresholds.judge_failure_share
    if judge_counts.calls and not share_within(
        judge_counts.failures, judge_counts.calls, threshold, "at_most"
    ):
        incomplete.append(
            f"{judge_counts.failures} of {judge_counts.calls} judge calls failed, above the "
            f"share of {threshold}"
        )

    if not any(map(_gates_something, configurations)):
        incomplete.append(
            "nothing in this run gates: no gating agent configuration has an approved case "
            "that gates or counts into a layer metric"
        )
    not_graded = [
        case
        for item in configurations
        for case in item.cases
        if item.agent.gating and case.approval_state == "approved" and case.uncalibrated_items
    ]
    if not_graded:
        cases = ", ".join(f"{case.agent} {case.case_id}" for case in not_graded)
        items = sorted({name for case in not_graded for name in case.uncalibrated_items})
        incomplete.append(
            f"approved answer cases of gating agent configurations are not graded ({cases}), "
            "because these rubric items are not calibrated for the judge model "
            f"{plan.settings.judge.model}: {', '.join(items)}"
        )

    waiting = [
        case
        for item in configurations
        for case in item.cases
        if item.agent.gating and case.approval_state == "approved" and case.outcome == "needs_review"
    ]
    if waiting:
        incomplete.append(
            "answers wait for the user's verdict (review-outcomes): "
            + ", ".join(f"{case.agent} {case.case_id}" for case in waiting)
        )

    status: GateStatus = "passed"
    if incomplete:
        status = "incomplete"
    elif any(item.failing_cases or item.failing_metrics for item in configurations):
        status = "failed"
    return GateResult(status, configurations, tuple(incomplete), gating_items, judge_counts)


def _gates_something(configuration: ConfigurationResult) -> bool:
    """Whether a result of this configuration can change the verdict."""
    return configuration.agent.gating and any(
        # An approved answer case counts into the pass share, whether it gates or not.
        case.gating or (case.layer == "answer" and case.approval_state == "approved")
        for case in configuration.cases
    )


def _by_planned_session(
    plan: RunPlan, sessions: Sequence[SessionAssessment]
) -> dict[tuple[str, Layer, str, int], SessionAssessment]:
    planned = {
        (agent.name, layer, item.id, run)
        for agent in plan.profile.agents
        for layer, cases in plan.cases.items()
        for item in cases
        for run in range(1, plan.profile.runs + 1)
    }
    results: dict[tuple[str, Layer, str, int], SessionAssessment] = {}
    for session in sessions:
        key = (session.agent, session.layer, session.case_id, session.run_index)
        if key not in planned or key in results:
            raise ValueError(f"a session was not planned, or has two results: {key}")
        results[key] = session
    return results


def _configuration(
    plan: RunPlan,
    agent: AgentConfiguration,
    results: dict[tuple[str, Layer, str, int], SessionAssessment],
    gating_items: frozenset[str],
) -> ConfigurationResult:
    def case_result(layer: Layer, item: LoadedCase) -> CaseResult:
        done = tuple(
            results[key]
            for run in range(1, plan.profile.runs + 1)
            if (key := (agent.name, layer, item.id, run)) in results
        )
        uncalibrated: tuple[str, ...] = ()
        if isinstance(item.case, AnswerCase):
            uncalibrated = tuple(
                name
                for name in content_items(item.case, skill=agent.skill)
                if name not in gating_items
            )
        return CaseResult(
            agent=agent.name,
            agent_gating=agent.gating,
            layer=layer,
            case_id=item.id,
            gating=item.gates,
            approval_state=item.approval_state,
            known_gap=getattr(item.case, "known_gap", None),
            sessions=tuple(
                SessionResult(session, not uncalibrated and session.passes(gating_items))
                for session in done
            ),
            runs_planned=plan.profile.runs,
            required_passes=plan.profile.required_passes,
            uncalibrated_items=uncalibrated,
        )

    cases: list[CaseResult] = []
    metrics: list[Metric] = []
    thresholds = plan.settings.thresholds
    for layer, loaded in plan.cases.items():
        in_layer = [(item, case_result(layer, item)) for item in loaded]
        cases += [result for _, result in in_layer]
        # Only cases that the user approved in their current content count into a metric.
        approved = [(item, result) for item, result in in_layer if item.approval_state == "approved"]
        if layer == "trigger":
            for name, expected, threshold, bound in (
                ("trigger_recall", True, thresholds.trigger_recall, "at_least"),
                ("false_trigger_rate", False, thresholds.false_trigger_rate, "at_most"),
            ):
                counted = [
                    result for item, result in approved if item.case.expected_trigger is expected
                ]
                uses = [
                    session.assessment.skill_used
                    for result in counted
                    for session in result.sessions
                ]
                metrics.append(
                    _metric(name, layer, sum(uses), len(uses), threshold, bound, counted)
                )
        if layer == "answer":
            # Of all approved answer cases, gating or not.
            counted = [result for _, result in approved]
            passing = sum(result.outcome == "passed" for result in counted)
            metrics.append(
                _metric(
                    "answer_case_pass_share",
                    layer,
                    passing,
                    len(counted),
                    thresholds.answer_case_pass_share,
                    "at_least",
                    counted,
                )
            )
    return ConfigurationResult(agent, tuple(cases), tuple(metrics))


def _metric(
    name: MetricName,
    layer: Layer,
    numerator: int,
    denominator: int,
    threshold: float,
    bound: Bound,
    counted: Sequence[CaseResult],
) -> Metric:
    decided = all(
        result.runs_done == result.runs_planned
        and not result.uncalibrated_items
        and result.outcome != "needs_review"
        for result in counted
    )
    met = None
    if denominator and decided:
        met = share_within(numerator, denominator, threshold, bound)
    return Metric(name, layer, numerator, denominator, threshold, bound, met)
