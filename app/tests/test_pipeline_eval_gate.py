"""The gate of the pipeline evaluation: exit 0 passed, 1 failed, 2 cannot be
graded; provisional thresholds make the exit code say only whether the run could be graded."""

from __future__ import annotations

import pytest

from sec_rag.pipeline_eval.gate import evaluate_gate
from sec_rag.pipeline_eval.retrieval_summary import summarize_run
from sec_rag.pipeline_eval.search_checks import CheckResult, Mismatch
from sec_rag.pipeline_eval.settings import SETTINGS_PATH, Thresholds, load_settings
from sec_rag.pipeline_eval.variants import production_variant
from tests.pipeline_eval_run_support import retrieval, retrieval_run

PRICES = load_settings(SETTINGS_PATH).prices
PRODUCTION = production_variant()
CASES = [retrieval("R1", 1), retrieval("R2", 2), retrieval("R3", 3, gating=False),
         retrieval("R4", 4, approved=False)]
SCORES = {"R1": 1.0, "R2": 0.5, "R3": 0.0, "R4": 0.0}


def thresholds(provisional=False, **values) -> Thresholds:
    limits = {"evidence_recall_at_budget": 0.7, "facts_pass_share": 1.0,
              "filings_pass_share": 1.0, "companies_pass_share": 1.0} | values
    return Thresholds(provisional=provisional, **limits)


def summary(*, not_run=(), fallbacks=0):
    run = retrieval_run([PRODUCTION], CASES, lambda _, case: SCORES[case], not_run=not_run)
    if fallbacks:
        result = run.variants[0]
        run = type(run)(run.parser_version, run.parse_seconds, run.builds,
                        (type(result)(**{**result.__dict__, "reranker_fallbacks": fallbacks}),))
    return summarize_run(run, [PRODUCTION], CASES, PRICES)[0]


def check(case_id, kind="facts", *, passed=True, gates=True):
    mismatches = () if passed else (Mismatch("status", "ok", "no_match"),)
    return CheckResult(case_id, kind, approved=True, gates=gates, mismatches=mismatches)


CHECKS = [check("F1"), check("G1", "filings"), check("C1", "companies"),
          check("F2", passed=False, gates=False)]


def test_the_retrieval_figure_is_the_mean_over_the_gating_cases():
    # R3 does not gate and R4 is not approved: (1.0 + 0.5) / 2.
    assert summary().gating_recall == pytest.approx(0.75)
    assert summary().gating_cases == 2


@pytest.mark.parametrize(
    ("limits", "checks", "status", "exit_code"),
    [
        ({}, CHECKS, "passed", 0),
        ({"evidence_recall_at_budget": 0.8}, CHECKS, "failed", 1),
        ({}, [*CHECKS, check("F3", passed=False)], "failed", 1),
        # A failing case that does not gate changes nothing.
        ({}, [*CHECKS, check("G2", "filings", passed=False, gates=False)], "passed", 0),
        ({"facts_pass_share": 0.5}, [*CHECKS, check("F3", passed=False)], "passed", 0),
    ],
    ids=["all hold", "recall below", "a facts case fails", "non-gating failure",
         "share at the minimum"],
)
def test_thresholds_decide_the_exit_code(limits, checks, status, exit_code):
    gate = evaluate_gate(retrieval=summary(), checks=checks, checks_stopped=None,
                         thresholds=thresholds(**limits))

    assert (gate.status, gate.exit_code) == (status, exit_code)


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [
        ({"retrieval": "not_run"}, "production variant did not run"),
        ({"retrieval": "fallback"}, "reranker failed"),
        ({"checks_stopped": "the request cap is reached"}, "search checks stopped"),
        ({"faults": ["StackError: the stack did not start"]}, "StackError"),
    ],
    ids=["provider failure", "reranker fallback", "checks stopped", "stack failure"],
)
def test_a_run_that_cannot_be_graded_exits_2(arguments, reason):
    retrieval = {"not_run": summary(not_run=("production",)), "fallback": summary(fallbacks=1)}
    gate = evaluate_gate(
        retrieval=retrieval.get(arguments.get("retrieval"), summary()), checks=CHECKS,
        checks_stopped=arguments.get("checks_stopped"), thresholds=thresholds(),
        faults=arguments.get("faults", ()))

    assert (gate.status, gate.exit_code) == ("incomplete", 2)
    assert any(reason in text for text in gate.incomplete_reasons)


def test_nothing_that_gates_cannot_be_graded():
    gate = evaluate_gate(retrieval=None, checks=[check("F1", gates=False)], checks_stopped=None,
                         thresholds=thresholds())

    assert gate.exit_code == 2
    assert "nothing in this run gates" in gate.incomplete_reasons[0]


def test_provisional_thresholds_exit_0_even_when_a_value_is_below():
    gate = evaluate_gate(retrieval=summary(), checks=[*CHECKS, check("F3", passed=False)],
                         checks_stopped=None,
                         thresholds=thresholds(provisional=True, evidence_recall_at_budget=0.9))

    assert (gate.status, gate.exit_code) == ("provisional", 0)
    assert gate.provisional
    assert set(gate.failing) == {"evidence_recall_at_budget", "facts_pass_share"}


def test_provisional_thresholds_still_exit_2_when_the_run_cannot_be_graded():
    gate = evaluate_gate(retrieval=summary(not_run=("production",)), checks=CHECKS,
                         checks_stopped=None, thresholds=thresholds(provisional=True))

    assert gate.exit_code == 2


def test_an_unset_threshold_is_not_decided():
    unset = Thresholds(provisional=True, evidence_recall_at_budget=None, facts_pass_share=None,
                       filings_pass_share=None, companies_pass_share=None)
    gate = evaluate_gate(retrieval=summary(), checks=CHECKS, checks_stopped=None,
                         thresholds=unset)

    assert [result.met for result in gate.thresholds] == [None] * 4
    assert [result.value for result in gate.thresholds] == [0.75, 1.0, 1.0, 1.0]


def test_final_thresholds_need_every_value():
    with pytest.raises(ValueError, match="facts_pass_share"):
        Thresholds(provisional=False, evidence_recall_at_budget=0.5, facts_pass_share=None,
                   filings_pass_share=0.5, companies_pass_share=0.5)
