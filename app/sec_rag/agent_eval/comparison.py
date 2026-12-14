"""The comparison of the arms: per arm and per case, from stored runs.

An arm is what an agent configuration has, the skill and its client or the web tools, and for
the skill the state of the index at the start of the answer layer (``settings.arm_name``). The
comparison reads the answer layer of one or more runs, each from its directory under the report
root: ``report.json`` for the checks and times, the traces for the tool calls and the usage per
model, ``stage-events.json`` for the pipeline's usage, and ``outcome-reviews.json`` for the
user's verdicts. A verdict recorded after the run decides the session's ``needs_review`` checks
here (``assertions.apply_outcome_review``); the run's own report does not change. Two runs may
not hold the same arm, so that warm and cold, or two repetitions of one arm, never mix in one
figure.

The comparison is descriptive: it has no threshold and no exit code of its own. Only the cases
that the user approved count. The headline pass share counts a session as passed when every
check that counts passed: a deterministic check, or a check on a judge item that gates in the
run (``gating_judge_items`` of its report, from the latest calibrations), as the gate counts it
(``SessionAssessment.passes``). The judge's verdicts on items that are not calibrated never
enter it: they are shown apart, marked ``uncalibrated``, as the pass share that every judged
check would give. ``needs_review`` is no pass.

An index is cold only at the start of the layer: once a session has indexed a filing, the later
sessions of the run find it indexed. In the arm of a cold index the first session of each filing
(the earliest session, by its start, of a case that names a filing that no earlier session of
the run named, unapproved cases included) is therefore reported apart from the other sessions,
in time and cost.

Cost is what the APIs would have billed, at the dated prices of the configuration, since the
agents run on the subscription: each model's tokens by kind at that model's price, the web
searches at their price, and the pipeline's provider usage from the stage events of the local
stack at the prices of ``pipeline_eval.json``. A cost is ``None`` (unknown), never an estimate,
when a usage it needs was not recorded or has no price. The usage per model is a total over the
session, so a price that depends on the length of one request's prompt is taken at the
configured (lowest) tier.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sec_rag.agent_eval.assertions import (
    Check,
    SessionAssessment,
    SessionVerdicts,
    apply_outcome_review,
)
from sec_rag.agent_eval.comparison_markdown import render_comparison
from sec_rag.agent_eval.outcome_review import (
    OutcomeReview,
    read_outcome_reviews,
    run_directory,
    session_key,
)
from sec_rag.agent_eval.session_stage_events import (
    EventWindow,
    RunStageEvents,
    read_stage_events,
)
from sec_rag.agent_eval.settings import AgentPrices, Settings, TokenPrice, arm_name
from sec_rag.agent_eval.trace import ModelUsage, ToolCall, Trace, redact, trace_from_json
from sec_rag.pipeline.stage_events import EVIDENCE_SEARCH_FINISHED, INDEX_JOB_FINISHED
from sec_rag.pipeline_eval.cost import evidence_search_cost, index_job_cost
from sec_rag.pipeline_eval.settings import SETTINGS_PATH as PIPELINE_SETTINGS_PATH
from sec_rag.pipeline_eval.settings import Prices as PipelinePrices
from sec_rag.pipeline_eval.settings import load_settings as load_pipeline_settings
from sec_rag.statistics import quantile
from sec_rag.validated_json import InvalidDocument, read_text

COMPARISON_VERSION = 2
COMPARISON_DATA_FILE = "comparison.json"
COMPARISON_TEXT_FILE = "comparison.md"
_REPORT_DATA_FILE = "report.json"
_LAYER = "answer"
_TOKENS_PER_PRICE_UNIT = 1_000_000
_SEARCHES_PER_PRICE_UNIT = 1000
_DIGITS = 6
# The token kinds of a model's usage, each with the field of its price.
_PRICED_KINDS = {
    "uncached_input_tokens": "input_usd_per_million_tokens",
    "cache_write_5m_tokens": "cache_write_5m_usd_per_million_tokens",
    "cache_write_1h_tokens": "cache_write_1h_usd_per_million_tokens",
    "cache_read_tokens": "cache_read_usd_per_million_tokens",
    "output_tokens": "output_usd_per_million_tokens",
}
_OUTCOMES = ("passed", "failed", "no_verdict", "needs_review", "not_checked")


class ComparisonError(InvalidDocument):
    """The runs cannot be compared: a run cannot be read, or two runs hold the same arm."""


# --------------------------------------------------------------------------- reading the runs


@dataclass(frozen=True)
class StoredRun:
    """What one run left in its directory."""

    run_id: str
    directory: Path
    report: Mapping[str, Any]
    stage_events: RunStageEvents | None
    reviews: Mapping[str, OutcomeReview]

    def first_sessions_per_filing(self) -> frozenset[str] | None:
        """The keys of the sessions that were the first of the run to need one of their case's
        filings, among the answer sessions of the configurations with the skill (which share
        the index), approved cases or not. None: the report records no filings of its cases."""
        sessions = []
        for configuration in self.report["configurations"]:
            if not configuration["skill"]:
                continue
            for case in configuration["cases"]:
                if case["layer"] != _LAYER:
                    continue
                if "filings" not in case:
                    return None
                for session in case["sessions"]:
                    key = session_key(configuration["agent"], case["case_id"],
                                      session["run_index"])
                    started = self.trace(session).session.started_at
                    sessions.append((started, key, case["filings"]))
        indexed: set[str] = set()
        first = set()
        for _, key, filings in sorted(sessions):
            if not indexed.issuperset(filings):
                first.add(key)
                indexed.update(filings)
        return frozenset(first)

    def trace(self, session: Mapping[str, Any]) -> Trace:
        path = self.directory / session["trace_file"]
        try:
            return trace_from_json(read_text(path, ComparisonError))
        except ValueError:
            raise ComparisonError(f"{path}: the trace cannot be read") from None


def load_run(report_root: Path, run_id: str) -> StoredRun:
    directory = run_directory(report_root, run_id)
    path = directory / _REPORT_DATA_FILE
    try:
        report = json.loads(read_text(path, ComparisonError))
    except ValueError:
        raise ComparisonError(f"{path}: the run has no report that can be read") from None
    return StoredRun(
        run_id=run_id,
        directory=directory,
        report=report,
        stage_events=read_stage_events(directory),
        reviews=read_outcome_reviews(directory),
    )


# --------------------------------------------------------------------------- one session


@dataclass(frozen=True)
class _Agent:
    """The agent configuration of a stored run, as its report names it."""

    name: str
    model: str
    skill: bool
    web: bool


@dataclass(frozen=True)
class _Session:
    """One session of an arm, its checks decided by the user's verdict where there is one."""

    key: str
    case_id: str
    checks: tuple[Check, ...]
    trace: Trace
    wall_time_seconds: float
    answered: bool
    pipeline: EventWindow | None  # None: the arm has no pipeline, or no window was recorded
    uses_pipeline: bool

    @property
    def needs_review(self) -> bool:
        return any(check.outcome == "needs_review" for check in self.checks)

    def passes(self, calibrated: frozenset[str]) -> bool:
        """Whether every check that counts passed, a judge item counting only when it is in
        ``calibrated``: the headline."""
        return SessionAssessment(self.trace, self.checks, False, SessionVerdicts()).passes(
            calibrated
        )

    @property
    def judge_items(self) -> frozenset[str]:
        return frozenset(
            check.judge_item for check in self.checks if check.judge_item is not None
        )

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [
            event
            for turn in self.trace.turns
            for event in turn.events
            if isinstance(event, ToolCall)
        ]


def _check(data: Mapping[str, Any]) -> Check:
    return Check(
        id=data["id"],
        kind=data["kind"],
        description=data["description"],
        outcome=data["outcome"],
        detail=data["detail"],
        judge_item=data["judge_item"],
        reported=data["reported"],
    )


def _decided(checks: tuple[Check, ...], trace: Trace, review: OutcomeReview | None):
    if review is None:
        return checks
    assessment = SessionAssessment(trace, checks, False, SessionVerdicts())
    return apply_outcome_review(assessment, review).checks


# --------------------------------------------------------------------------- the comparison


def compare_runs(
    runs: Sequence[StoredRun], prices: AgentPrices, pipeline_prices: PipelinePrices
) -> dict[str, Any]:
    """The comparison of the arms of ``runs``, as the data of ``comparison.json``."""
    if not runs:
        raise ComparisonError("no run to compare")
    arms: dict[str, dict[str, Any]] = {}
    applied, excluded = [], []
    for run in runs:
        report = run.report
        index = report["run"]["index"]
        calibrated = frozenset(report["run"]["gating_judge_items"])
        first_keys = run.first_sessions_per_filing() if index == "cold" else None
        for configuration in report["configurations"]:
            agent = _Agent(
                configuration["agent"],
                configuration["model"],
                configuration["skill"],
                configuration["web"],
            )
            answer = [case for case in configuration["cases"] if case["layer"] == _LAYER]
            if not answer:
                continue
            arm = arm_name(skill=agent.skill, web=agent.web, index=index)
            if arm in arms:
                raise ComparisonError(
                    f"the arm {arm} is in two runs ({arms[arm]['run_id']} and {run.run_id}): "
                    "compare runs that hold different arms"
                )
            sessions = []
            for case in answer:
                if case["approval_state"] != "approved":
                    excluded.append(
                        {"run_id": run.run_id, "arm": arm, "case_id": case["case_id"],
                         "approval_state": case["approval_state"]}
                    )
                    continue
                for session in case["sessions"]:
                    key = session_key(agent.name, case["case_id"], session["run_index"])
                    review = run.reviews.get(key)
                    trace = run.trace(session)
                    checks = tuple(_check(check) for check in session["checks"])
                    if review is not None and any(c.outcome == "needs_review" for c in checks):
                        applied.append(
                            {"run_id": run.run_id, "session": key, "verdict": review.verdict,
                             "date": review.date.isoformat()}
                        )
                    window = None
                    if agent.skill and run.stage_events is not None:
                        window = run.stage_events.sessions.get(key)
                    turn_ends = session["turn_ends"]
                    sessions.append(
                        _Session(
                            key=key,
                            case_id=case["case_id"],
                            checks=_decided(checks, trace, review),
                            trace=trace,
                            wall_time_seconds=session["wall_time_seconds"],
                            answered=bool(turn_ends) and turn_ends[-1] == "answer",
                            pipeline=window,
                            uses_pipeline=agent.skill,
                        )
                    )
            costing = _Costing(prices, pipeline_prices, run.stage_events)
            arms[arm] = {
                "arm": arm,
                "run_id": run.run_id,
                "agent": agent.name,
                "model": agent.model,
                "skill": agent.skill,
                "web": agent.web,
                "index": index if agent.skill else None,
                **_figures(sessions, calibrated, costing),
                "setup": _setup(agent, run.stage_events, costing),
                "cold_sessions": (
                    _cold_sessions(sessions, first_keys, costing)
                    if agent.skill and index == "cold"
                    else None
                ),
                "cases": [
                    {"case_id": case_id, **_figures(of_case, calibrated, costing)}
                    for case_id, of_case in _by_case(sessions).items()
                ],
            }
    return {
        "version": COMPARISON_VERSION,
        "runs": [_run(run) for run in runs],
        "prices": {
            "agent": prices.model_dump(mode="json"),
            "pipeline": {
                "read_on": pipeline_prices.read_on.isoformat(),
                "models": sorted(
                    {
                        model
                        for run in runs
                        if run.stage_events is not None
                        for model in (run.stage_events.models.embedding,
                                      run.stage_events.models.rerank)
                        if model is not None
                    }
                ),
            },
            "cost_basis": "api_equivalent",
        },
        "verdicts_applied": applied,
        "excluded_cases": excluded,
        "arms": list(arms.values()),
    }


def write_comparison(
    runs: Sequence[StoredRun],
    prices: AgentPrices,
    pipeline_prices: PipelinePrices,
    *,
    secrets: Mapping[str, str] | None = None,
) -> Path:
    """Write ``comparison.json`` and ``comparison.md`` into the directory of the first run and
    return that directory."""
    data = redact(compare_runs(runs, prices, pipeline_prices), secrets or {})
    directory = runs[0].directory
    documents = {
        COMPARISON_DATA_FILE: json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        COMPARISON_TEXT_FILE: redact(render_comparison(data), secrets or {}),
    }
    for name, text in documents.items():
        (directory / name).write_text(text, encoding="utf-8", newline="\n")
    return directory


def _run(run: StoredRun) -> dict[str, Any]:
    report = run.report
    return {
        "run_id": run.run_id,
        "profile": report["run"]["profile"],
        "index": report["run"]["index"],
        "status": report["status"],
        "incomplete_reasons": list(report["incomplete_reasons"]),
        "git_commit": report["run"]["git_commit"],
        "judge_model": report["run"]["judge"]["model"],
        "calibrated_judge_items": list(report["run"]["gating_judge_items"]),
    }


def _by_case(sessions: Iterable[_Session]) -> dict[str, list[_Session]]:
    cases: dict[str, list[_Session]] = {}
    for session in sessions:
        cases.setdefault(session.case_id, []).append(session)
    return cases


# --------------------------------------------------------------------------- figures


def _figures(
    sessions: Sequence[_Session], calibrated: frozenset[str], costing: _Costing
) -> dict[str, Any]:
    """The figures of a set of sessions of one arm."""
    passed = sum(session.passes(calibrated) for session in sessions)
    calls = [session.tool_calls for session in sessions]
    costs = [costing.session(session) for session in sessions]
    answered = sum(session.answered for session in sessions)
    cost = _cost(sessions, costs)
    total = cost["total"]
    return {
        "sessions": len(sessions),
        "passed_sessions": passed,
        "pass_share": _share(passed, len(sessions)),
        "needs_review": sum(session.needs_review for session in sessions),
        "uncalibrated": _uncalibrated(sessions, calibrated),
        "checks": _checks(sessions, calibrated),
        "wall_time_seconds": _spread([session.wall_time_seconds for session in sessions]),
        "turns": _spread([len(session.trace.turns) for session in sessions]),
        "tool_calls": sum(map(len, calls)),
        "sessions_without_tool_call": sum(not made for made in calls),
        "web_searches": sum(call.kind == "web_search" for made in calls for call in made),
        "web_fetches": sum(call.kind == "web_fetch" for made in calls for call in made),
        "sec_rag_commands": sum(len(session.trace.commands) for session in sessions),
        "web_search_requests": _sum(_search_requests(session.trace) for session in sessions),
        "tokens": _tokens(sessions),
        "answered_sessions": answered,
        "cost_usd": {
            **cost,
            "per_answered_question": (
                None if total is None or not answered else _round(total / answered)
            ),
        },
        "unknown_costs": _unknown(costs),
    }


def _uncalibrated(
    sessions: Sequence[_Session], calibrated: frozenset[str]
) -> dict[str, Any] | None:
    """The judge's verdicts on the items that do not gate in the run, apart from the headline:
    the items of the checks that would count if they gated (not those only reported), and the
    sessions that pass when they count too. None: no session has such a verdict."""
    items = sorted(
        {
            check.judge_item
            for session in sessions
            for check in session.checks
            if check.judge_item is not None
            and check.outcome != "not_checked"
            and not check.reported
            and check.judge_item not in calibrated
        }
    )
    if not items:
        return None
    passed = sum(session.passes(calibrated | session.judge_items) for session in sessions)
    return {
        "items": items,
        "passed_sessions": passed,
        "pass_share": _share(passed, len(sessions)),
    }


def _cold_sessions(
    sessions: Sequence[_Session], first_keys: frozenset[str] | None, costing: _Costing
) -> dict[str, Any]:
    """The sessions of a cold index split into the first session of each filing and the
    others, in time and cost; both None when the run's report records no filings."""
    if first_keys is None:
        return {"first_per_filing": None, "later": None}
    return {
        "first_per_filing": _time_and_cost(
            [session for session in sessions if session.key in first_keys], costing
        ),
        "later": _time_and_cost(
            [session for session in sessions if session.key not in first_keys], costing
        ),
    }


def _time_and_cost(sessions: Sequence[_Session], costing: _Costing) -> dict[str, Any]:
    costs = [costing.session(session) for session in sessions]
    windows = [session.pipeline for session in sessions]
    return {
        "sessions": len(sessions),
        "session_keys": [session.key for session in sessions],
        "wall_time_seconds": _spread([session.wall_time_seconds for session in sessions]),
        "index_jobs": None if any(window is None for window in windows) else sum(
            event.name == INDEX_JOB_FINISHED
            for window in windows
            for event in window.events  # type: ignore[union-attr]
        ),
        "cost_usd": _cost(sessions, costs),
        "unknown_costs": _unknown(costs),
    }


def _cost(sessions: Sequence[_Session], costs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = _sum(cost["total_usd"] for cost in costs)
    return {
        "agent": _sum(cost["agent_usd"] for cost in costs),
        "web_search": _sum(cost["web_search_usd"] for cost in costs),
        "pipeline": _sum(cost["pipeline_usd"] for cost in costs),
        "total": total,
        "per_session": None if total is None or not sessions else _round(total / len(sessions)),
    }


def _unknown(costs: Iterable[Mapping[str, Any]]) -> list[str]:
    return sorted({reason for cost in costs for reason in cost["unknown"]})


def _checks(sessions: Sequence[_Session], calibrated: frozenset[str]) -> list[dict[str, Any]]:
    """Per check, named by its judge item or else its kind: how often each outcome came."""
    results: dict[str, dict[str, Any]] = {}
    for session in sessions:
        for check in session.checks:
            name = check.judge_item or check.kind
            entry = results.setdefault(
                name,
                {
                    "check": name,
                    "judge_item": check.judge_item is not None,
                    "uncalibrated": check.judge_item is not None
                    and check.judge_item not in calibrated,
                    "reported": check.reported,
                    **dict.fromkeys(_OUTCOMES, 0),
                },
            )
            entry[check.outcome] += 1
    return list(results.values())


def _search_requests(trace: Trace) -> int | None:
    if trace.model_usage is None:
        return None
    return sum(usage.web_search_requests for usage in trace.model_usage)


def _tokens(sessions: Sequence[_Session]) -> dict[str, Any]:
    """Tokens by kind, summed over the sessions and the models, and by model; a sum is None
    when a session recorded no usage per model."""
    usages = [session.trace.model_usage for session in sessions]
    kinds = ("uncached_input_tokens", "cache_read_tokens", "cache_write_tokens",
             "cache_write_5m_tokens", "cache_write_1h_tokens", "output_tokens")
    if any(usage is None for usage in usages):
        return {"total": dict.fromkeys(kinds), "by_model": {}}
    by_model: dict[str, dict[str, int | None]] = {}
    for usage in usages:
        for entry in usage or ():
            counts = by_model.setdefault(entry.model, dict.fromkeys(kinds, 0))
            for kind in kinds:
                value = getattr(entry, kind)
                counts[kind] = None if value is None or counts[kind] is None else (
                    counts[kind] + value
                )
    total = {
        kind: _sum_counts(counts[kind] for counts in by_model.values()) for kind in kinds
    }
    return {"total": total, "by_model": dict(sorted(by_model.items()))}


def _setup(
    agent: _Agent, events: RunStageEvents | None, costing: _Costing
) -> dict[str, Any] | None:
    """The pipeline's cost while the stack started: the indexing of a warm index. It is the
    run's, not a session's, and enters no figure per session."""
    if not agent.skill:
        return None
    if events is None:
        return {"index_jobs": None, "pipeline_usd": None}
    jobs = [event for event in events.setup.events if event.name == INDEX_JOB_FINISHED]
    cost, _ = costing.pipeline(events.setup)
    return {"index_jobs": len(jobs), "pipeline_usd": cost}


# --------------------------------------------------------------------------- cost


class _Costing:
    def __init__(
        self, prices: AgentPrices, pipeline_prices: PipelinePrices, events: RunStageEvents | None
    ) -> None:
        self.prices = prices
        self.pipeline_prices = pipeline_prices
        self.events = events

    def session(self, session: _Session) -> dict[str, Any]:
        unknown: list[str] = []
        agent, search = None, None
        usage = session.trace.model_usage
        if usage is None:
            unknown.append("a session recorded no usage per model")
        else:
            agent = _sum(self._model(entry, unknown) for entry in usage)
            searches = sum(entry.web_search_requests for entry in usage)
            search = _round(
                searches * self.prices.usd_per_thousand_web_searches / _SEARCHES_PER_PRICE_UNIT
            )
        pipeline: float | None = 0.0
        if session.uses_pipeline:
            if session.pipeline is None:
                pipeline = None
                unknown.append("a session has no recorded stage events of the local stack")
            else:
                pipeline, reasons = self.pipeline(session.pipeline)
                unknown += reasons
        return {
            "agent_usd": agent,
            "web_search_usd": search,
            "pipeline_usd": pipeline,
            "total_usd": _sum([agent, search, pipeline]),
            "unknown": unknown,
        }

    def _model(self, usage: ModelUsage, unknown: list[str]) -> float | None:
        price = self.prices.models.get(usage.model)
        if price is None:
            unknown.append(f"the model {usage.model} has no price")
            return None
        split = (usage.cache_write_5m_tokens or 0) + (usage.cache_write_1h_tokens or 0)
        if split != usage.cache_write_tokens:
            unknown.append(f"cache writes of {usage.model} without the time they are kept")
            return None
        return _token_cost(usage, price)

    def pipeline(self, window: EventWindow) -> tuple[float | None, list[str]]:
        """The provider cost of the events of a window, and why it is unknown if it is."""
        if not window.available:
            return None, ["the logs of the local stack could not be read"]
        if self.events is None:
            return None, ["the run recorded no models of the pipeline"]
        models = self.events.models
        costs = []
        for event in window.events:
            if event.name == INDEX_JOB_FINISHED:
                # A job that failed before it embedded anything has no usage to report.
                if event.fields["embedding_tokens"] is None and event.fields["embed_seconds"] is None:
                    costs.append(0.0)
                else:
                    costs.append(index_job_cost(event, self.pipeline_prices, models))
            elif event.name == EVIDENCE_SEARCH_FINISHED:
                costs.append(evidence_search_cost(event, self.pipeline_prices, models))
        cost = _sum(costs)
        if cost is None:
            return None, ["a stage event reported no tokens, or its model has no price"]
        return cost, []


def _token_cost(usage: ModelUsage, price: TokenPrice) -> float:
    return sum(
        (getattr(usage, kind) or 0) * getattr(price, field)
        for kind, field in _PRICED_KINDS.items()
    ) / _TOKENS_PER_PRICE_UNIT


# --------------------------------------------------------------------------- numbers


def _sum(values: Iterable[float | int | None]) -> float | None:
    """The sum, or None as soon as one value is unknown."""
    values = list(values)
    if any(value is None for value in values):
        return None
    return _round(sum(values))  # type: ignore[arg-type]


def _sum_counts(values: Iterable[int | None]) -> int | None:
    values = list(values)
    return None if any(value is None for value in values) else sum(values)  # type: ignore[arg-type]


def _round(value: float) -> float:
    return round(value, _DIGITS)


def _share(numerator: int, denominator: int) -> float | None:
    return None if not denominator else _round(numerator / denominator)


def _spread(values: Sequence[float]) -> dict[str, float] | None:
    """The median and the 95th percentile, interpolated between the closest ranks."""
    if not values:
        return None
    ordered = sorted(values)
    return {"p50": _round(quantile(ordered, 0.5)), "p95": _round(quantile(ordered, 0.95))}


def write_run_comparison(
    settings: Settings,
    run_ids: Sequence[str],
    *,
    pipeline_settings_path: Path = PIPELINE_SETTINGS_PATH,
) -> Path:
    """Compare the stored runs ``run_ids`` of the report root of ``settings`` and write the
    comparison into the first run's directory, with the agents' prices of ``settings`` and the
    pipeline's prices of ``pipeline_eval.json``."""
    runs = [load_run(settings.report_root, run_id) for run_id in run_ids]
    pipeline_prices = load_pipeline_settings(pipeline_settings_path).prices
    return write_comparison(runs, settings.prices, pipeline_prices)
