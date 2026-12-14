"""The paired comparison and the decision rule, one row per condition."""

import dataclasses

import pytest

from sec_rag.pipeline_eval.decision import (
    KEEP_PRODUCTION,
    RECOMMEND,
    DecisionRule,
    Measure,
    best_variant,
    decide,
    paired_comparison,
)

RULE = DecisionRule(
    min_improvement=0.05,
    max_latency_p95_ratio=1.5,
    max_query_cost_ratio=1.5,
    max_index_cost_ratio=2.0,
)
BOOTSTRAP = {"replicates": 500, "seed": 7, "confidence": 0.95}


def passing():
    """A decision input that satisfies every condition; each row below breaks one thing."""
    return {
        "improvement": {"mean_difference": 0.08, "lower": 0.02},
        "latency_p95": Measure(variant=120.0, production=100.0),
        "query_cost": Measure(variant=130.0, production=100.0),
        "index_cost": Measure(variant=150.0, production=100.0),
    }


def test_all_conditions_hold_recommends_the_variant_and_reports_each_value():
    decision = decide(**passing(), rule=RULE)
    assert decision.outcome == RECOMMEND
    values = {c.name: (c.value, c.limit, c.met) for c in decision.conditions}
    assert values == {
        "mean_improvement": (0.08, 0.05, True),
        "interval_lower_bound": (0.02, 0.0, True),
        "latency_p95_ratio": (1.2, 1.5, True),
        "query_cost_ratio": (1.3, 1.5, True),
        "index_cost_ratio": (1.5, 2.0, True),
    }
    assert decision.to_dict()["outcome"] == RECOMMEND


FAILURES = [
    (
        "improvement below the minimum",
        {"improvement": {"mean_difference": 0.0499, "lower": 0.02}},
        "mean_improvement",
    ),
    (
        "interval includes zero",
        {"improvement": {"mean_difference": 0.08, "lower": 0.0}},
        "interval_lower_bound",
    ),
    (
        "interval below zero",
        {"improvement": {"mean_difference": 0.08, "lower": -0.01}},
        "interval_lower_bound",
    ),
    ("latency over the multiple", {"latency_p95": Measure(151.0, 100.0)}, "latency_p95_ratio"),
    ("query cost over the multiple", {"query_cost": Measure(2.0, 1.0)}, "query_cost_ratio"),
    ("index cost over the multiple", {"index_cost": Measure(250.0, 100.0)}, "index_cost_ratio"),
    ("unknown query cost", {"query_cost": Measure(None, 1.0)}, "query_cost_ratio"),
    ("unknown production latency", {"latency_p95": Measure(1.0, None)}, "latency_p95_ratio"),
    ("cost above a zero production cost", {"index_cost": Measure(1.0, 0.0)}, "index_cost_ratio"),
]


@pytest.mark.parametrize(("label", "change", "failed"), FAILURES, ids=[f[0] for f in FAILURES])
def test_one_failed_condition_keeps_production(label, change, failed):
    decision = decide(**{**passing(), **change}, rule=RULE)
    assert decision.outcome == KEEP_PRODUCTION
    assert [c.name for c in decision.conditions if not c.met] == [failed]


def test_limits_are_inclusive_for_improvement_and_ratios_and_exclusive_for_the_interval():
    edges = {
        "improvement": {"mean_difference": 0.05, "lower": 1e-9},
        "latency_p95": Measure(150.0, 100.0),
        "query_cost": Measure(150.0, 100.0),
        "index_cost": Measure(200.0, 100.0),
    }
    assert decide(**edges, rule=RULE).outcome == RECOMMEND


def test_a_unknown_cost_has_no_value_and_equal_zero_costs_are_a_ratio_of_one():
    unknown = decide(**{**passing(), "query_cost": Measure(None, 1.0)}, rule=RULE)
    assert {c.name: c.value for c in unknown.conditions}["query_cost_ratio"] is None
    zero = decide(**{**passing(), "query_cost": Measure(0.0, 0.0)}, rule=RULE)
    assert {c.name: c.value for c in zero.conditions}["query_cost_ratio"] == 1.0


def test_rule_numbers_must_be_positive():
    with pytest.raises(ValueError, match="min_improvement"):
        dataclasses.replace(RULE, min_improvement=0.0)


# --- the paired comparison ---

PRODUCTION = {"c1": 0.5, "c2": 0.5, "c3": 0.25, "c4": 0.75, "c5": 0.5, "c6": 0.0}
FILINGS = {"c1": "f1", "c2": "f1", "c3": "f2", "c4": "f3", "c5": "f3", "c6": "f4"}


def test_constant_improvement_has_a_degenerate_interval_at_that_value():
    variant = {case: score + 0.25 for case, score in PRODUCTION.items()}
    result = paired_comparison(PRODUCTION, variant, FILINGS, **BOOTSTRAP)
    assert result["mean_difference"] == pytest.approx(0.25)
    assert result["lower"] == pytest.approx(0.25)
    assert result["upper"] == pytest.approx(0.25)
    assert (result["clusters"], result["queries"]) == (4, 6)


def test_bootstrap_with_a_fixed_seed_reproduces_and_another_seed_differs():
    variant = {"c1": 1.0, "c2": 0.5, "c3": 0.25, "c4": 0.75, "c5": 1.0, "c6": 0.5}
    first = paired_comparison(PRODUCTION, variant, FILINGS, **BOOTSTRAP)
    again = paired_comparison(PRODUCTION, variant, FILINGS, **BOOTSTRAP)
    assert first == again
    # differences 0.5, 0, 0, 0, 0.5, 0.5 over 6 queries
    assert first["mean_difference"] == pytest.approx(0.25)
    assert first["lower"] <= first["mean_difference"] <= first["upper"]


def test_a_different_seed_resamples_differently():
    # Twelve filings with distinct differences give many distinct bootstrap means.
    cases = [f"c{i}" for i in range(12)]
    production = dict.fromkeys(cases, 0.0)
    variant = {case: i / 12 for i, case in enumerate(cases)}
    filings = {case: f"f{i}" for i, case in enumerate(cases)}
    first = paired_comparison(production, variant, filings, **BOOTSTRAP)
    other = paired_comparison(production, variant, filings, **{**BOOTSTRAP, "seed": 8})
    assert (first["lower"], first["upper"]) != (other["lower"], other["upper"])


def test_comparison_does_not_depend_on_the_order_of_the_mappings():
    variant = {"c1": 1.0, "c2": 0.5, "c3": 0.25, "c4": 0.75, "c5": 1.0, "c6": 0.5}
    reordered = {case: variant[case] for case in reversed(list(variant))}
    assert paired_comparison(PRODUCTION, variant, FILINGS, **BOOTSTRAP) == paired_comparison(
        dict(reversed(list(PRODUCTION.items()))), reordered, FILINGS, **BOOTSTRAP
    )


def test_comparison_requires_the_same_cases_and_a_filing_for_each():
    with pytest.raises(ValueError, match="same cases"):
        paired_comparison(PRODUCTION, {"c1": 1.0}, FILINGS, **BOOTSTRAP)
    with pytest.raises(ValueError, match="no filing"):
        paired_comparison(PRODUCTION, PRODUCTION, {"c1": "f1"}, **BOOTSTRAP)


# --- selection of a stage's best variant (tuning split) ---


def test_best_variant_has_the_highest_mean_and_a_tie_goes_to_the_earlier_variant():
    scores = {
        "production": {"c1": 0.5, "c2": 0.5},
        "wide": {"c1": 1.0, "c2": 0.25},  # mean 0.625
        "same": {"c1": 0.5, "c2": 0.75},  # mean 0.625
    }
    assert best_variant(scores) == "wide"
    assert best_variant({"production": {"c1": 0.5}, "other": {"c1": 0.5}}) == "production"


def test_best_variant_requires_the_same_cases():
    with pytest.raises(ValueError, match="same"):
        best_variant({"a": {"c1": 1.0}, "b": {"c2": 1.0}})
    with pytest.raises(ValueError):
        best_variant({})
