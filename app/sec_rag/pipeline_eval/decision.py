"""Variant comparison and the pre-registered decision rule.

The rule is fixed in the configuration before a sweep runs; these functions only apply it and
return every condition's value next to the outcome. A cost or latency that is unknown (the
provider reported no usage) cannot satisfy its condition: production stays.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from statistics import fmean

from sec_rag import statistics

RECOMMEND = "recommend_variant"
KEEP_PRODUCTION = "keep_production"


@dataclass(frozen=True)
class DecisionRule:
    """The numbers of the decision rule, read from the ``decision_rule`` configuration section."""

    min_improvement: float
    max_latency_p95_ratio: float
    max_query_cost_ratio: float
    max_index_cost_ratio: float

    def __post_init__(self) -> None:
        for name in (
            "min_improvement",
            "max_latency_p95_ratio",
            "max_query_cost_ratio",
            "max_index_cost_ratio",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive number")


@dataclass(frozen=True)
class Measure:
    """A variant's and production's value of one latency or cost; ``None`` means unknown."""

    variant: float | None
    production: float | None


@dataclass(frozen=True)
class Condition:
    """One condition of the rule: its observed value, its limit and whether it holds."""

    name: str
    value: float | None
    limit: float
    comparison: str
    met: bool


@dataclass(frozen=True)
class Decision:
    outcome: str
    conditions: tuple[Condition, ...]

    def to_dict(self) -> dict:
        return {
            "outcome": self.outcome,
            "conditions": [
                {
                    "name": c.name,
                    "value": c.value,
                    "limit": c.limit,
                    "comparison": c.comparison,
                    "met": c.met,
                }
                for c in self.conditions
            ],
        }


def paired_comparison(
    production: Mapping[str, float],
    variant: Mapping[str, float],
    filing_of_case: Mapping[str, str],
    *,
    replicates: int,
    seed: int,
    confidence: float,
) -> dict:
    """Paired cluster bootstrap of the per-case difference ``variant - production``.

    ``production`` and ``variant`` map each case id to its ``evidence_recall_at_budget``;
    clusters are the filings of ``filing_of_case``. Cases are ordered by id, so the result does
    not depend on the order of the mappings.
    """
    if set(production) != set(variant):
        raise ValueError("production and variant must score the same cases")
    missing = sorted(set(production) - set(filing_of_case))
    if missing:
        raise ValueError(f"no filing for cases {missing}")
    case_ids = sorted(production)
    return statistics.cluster_bootstrap(
        [variant[case] - production[case] for case in case_ids],
        [filing_of_case[case] for case in case_ids],
        replicates=replicates,
        seed=seed,
        confidence=confidence,
    )


def best_variant(scores: Mapping[str, Mapping[str, float]]) -> str:
    """The variant with the highest mean ``evidence_recall_at_budget`` (selection, on tuning).

    ``scores`` maps variant name to its per-case scores over the same cases. A tie goes to the
    earlier entry, so callers list the production variant first.
    """
    if not scores:
        raise ValueError("no variants to select from")
    case_sets = {frozenset(per_case) for per_case in scores.values()}
    if len(case_sets) != 1 or not next(iter(case_sets)):
        raise ValueError("variants must score the same, non-empty set of cases")
    best_name, best_mean = None, -math.inf
    for name, per_case in scores.items():
        mean = fmean(per_case.values())
        if mean > best_mean:
            best_name, best_mean = name, mean
    return best_name


def _ratio(measure: Measure) -> float | None:
    if measure.variant is None or measure.production is None:
        return None
    if measure.variant < 0 or measure.production < 0:
        raise ValueError("latency and cost must not be negative")
    if measure.production == 0:
        return 1.0 if measure.variant == 0 else math.inf
    return measure.variant / measure.production


def decide(
    improvement: Mapping,
    *,
    latency_p95: Measure,
    query_cost: Measure,
    index_cost: Measure,
    rule: DecisionRule,
) -> Decision:
    """Apply the decision rule: recommend the variant only when every condition holds, else keep production.

    ``improvement`` is the result of :func:`paired_comparison` on the confirmation split.
    ``latency_p95`` is the server-side evidence latency p95, ``query_cost`` the cost per query
    and ``index_cost`` the cost per indexed filing.
    """
    ratios = (
        ("latency_p95_ratio", _ratio(latency_p95), rule.max_latency_p95_ratio),
        ("query_cost_ratio", _ratio(query_cost), rule.max_query_cost_ratio),
        ("index_cost_ratio", _ratio(index_cost), rule.max_index_cost_ratio),
    )
    mean_difference = improvement["mean_difference"]
    lower = improvement["lower"]
    conditions = [
        Condition(
            "mean_improvement",
            mean_difference,
            rule.min_improvement,
            ">=",
            mean_difference >= rule.min_improvement,
        ),
        Condition("interval_lower_bound", lower, 0.0, ">", lower > 0),
        *(
            Condition(name, value, limit, "<=", value is not None and value <= limit)
            for name, value, limit in ratios
        ),
    ]
    outcome = RECOMMEND if all(c.met for c in conditions) else KEEP_PRODUCTION
    return Decision(outcome, tuple(conditions))
