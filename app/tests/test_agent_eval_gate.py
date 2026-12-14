"""The gate: case results, layer metrics and the exit code.

The plans use the settings of ``valid_settings``: 3 runs, 2 passes required; trigger recall at
least 0.9, false-trigger rate at most 0.1, answer pass share at least 0.8, judge failure share
at most 0.05; ``codex`` is the configuration that does not gate.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from sec_rag.agent_eval.assertions import Check, SessionAssessment, SessionVerdicts
from sec_rag.agent_eval.cases import load_cases
from sec_rag.agent_eval.gate import evaluate_gate
from sec_rag.agent_eval.judge import JudgeCounts
from sec_rag.agent_eval.session_plan import plan_run
from tests.agent_eval_sessions import trace
from tests.test_agent_eval_cases import (
    ACCESSION,
    answer_case,
    approval_of,
    behaviour_case,
    key_point,
    trigger_case,
    write_cases,
)
from tests.test_agent_eval_settings import load, valid_settings

NO_FAILURES = JudgeCounts(calls=0, failures=0)
# The rubric items that grade the content of ``answer_case()``, which expects one fact.
ANSWER_CONTENT = frozenset({"facts", "grounded", "citations"})


def make_plan(
    tmp_path,
    *,
    trigger=(),
    behaviour=(),
    answers=(),
    unapproved=(),
    changed=(),
    agents=("claude-small",),
    runs=None,
):
    """A plan of these cases; all are approved except those named in ``unapproved`` and
    ``changed`` (approved in another content)."""
    settings = load(tmp_path, valid_settings(tmp_path))
    approved = [
        {**case, "gating": not case.get("gating", True)} if case["id"] in changed else case
        for case in (*trigger, *behaviour, *answers)
        if case["id"] not in unapproved
    ]
    directory = write_cases(
        tmp_path / "cases",
        trigger=trigger,
        behaviour=behaviour,
        answers=answers,
        approvals=approval_of(*approved),
    )
    layers = [
        layer
        for layer, cases in (("trigger", trigger), ("behaviour", behaviour), ("answer", answers))
        if cases
    ]
    return plan_run(
        settings, load_cases(directory), "full", agents=agents, layers=layers, runs=runs
    )


def assessment(layer, case_id, run, passed=True, *, agent="claude-small", used=True, item=None):
    """A session with one check, decided from the trace unless it names a judge ``item``."""
    outcome = {True: "passed", False: "failed"}.get(passed, passed)
    return SessionAssessment(
        trace=trace(case_id=case_id, layer=layer, agent=agent, run_index=run),
        checks=(Check("check", "check", "a check", outcome, "detail", item),),
        skill_used=used,
        verdicts=SessionVerdicts(),
    )


def sessions(layer, case_id, results, **options):
    """One session per letter of ``results``: P passed, F failed."""
    return [
        assessment(layer, case_id, run, letter == "P", **options)
        for run, letter in enumerate(results, start=1)
    ]


def trigger_sessions(case_id, uses, expected, **options):
    """One trigger session per letter of ``uses``: U the skill was used, N it was not."""
    return [
        assessment(
            "trigger", case_id, run, (letter == "U") == expected, used=letter == "U", **options
        )
        for run, letter in enumerate(uses, start=1)
    ]


def decide(plan, results, *, counts=NO_FAILURES, gating_items=frozenset(), faults=()):
    return evaluate_gate(
        plan, results, judge_counts=counts, gating_items=gating_items, faults=faults
    )


def case_result(gate, case_id, agent="claude-small"):
    configuration = next(item for item in gate.configurations if item.agent.name == agent)
    return next(item for item in configuration.cases if item.case_id == case_id)


def metric(gate, name, agent="claude-small"):
    configuration = next(item for item in gate.configurations if item.agent.name == agent)
    return next(item for item in configuration.metrics if item.name == name)


def verdict(gate):
    return gate.status, gate.exit_code


PASSED = ("passed", 0)
FAILED = ("failed", 1)
INCOMPLETE = ("incomplete", 2)

# --------------------------------------------------------------------------- k of N


@pytest.mark.parametrize(
    ("results", "expected"),
    [("PPP", PASSED), ("PPF", PASSED), ("FPP", PASSED), ("PFF", FAILED), ("FFF", FAILED)],
)
def test_a_gating_case_needs_the_required_passes_of_its_runs(tmp_path, results, expected):
    plan = make_plan(tmp_path, behaviour=[behaviour_case()])

    gate = decide(plan, sessions("behaviour", "B1", results))

    assert verdict(gate) == expected
    result = case_result(gate, "B1")
    assert (result.passed_runs, result.runs_planned, result.required_passes) == (
        results.count("P"),
        3,
        2,
    )
    assert result.outcome == expected[0]
    assert result.fails_gate is (expected == FAILED)


@pytest.mark.parametrize(
    ("runs", "results", "expected"),
    [(1, "P", PASSED), (1, "F", FAILED), (2, "PP", PASSED), (2, "PF", FAILED)],
)
def test_with_fewer_runs_than_required_passes_every_session_must_pass(
    tmp_path, runs, results, expected
):
    plan = make_plan(tmp_path, behaviour=[behaviour_case()], runs=runs)

    gate = decide(plan, sessions("behaviour", "B1", results))

    assert verdict(gate) == expected


# --------------------------------------------------------------------------- what gates


def test_one_failing_gating_case_among_passing_ones_fails_the_gate(tmp_path):
    plan = make_plan(tmp_path, behaviour=[behaviour_case(), behaviour_case(id="B2")])

    gate = decide(
        plan, sessions("behaviour", "B1", "PPP") + sessions("behaviour", "B2", "FFF")
    )

    assert verdict(gate) == FAILED
    assert [case.case_id for case in gate.configurations[0].failing_cases] == ["B2"]


@pytest.mark.parametrize(
    "options",
    [
        {"behaviour": [behaviour_case(), behaviour_case(id="B2", gating=False)]},
        {"behaviour": [behaviour_case(), behaviour_case(id="B2")], "unapproved": ("B2",)},
        {"behaviour": [behaviour_case(), behaviour_case(id="B2")], "changed": ("B2",)},
    ],
    ids=["marked-non-gating", "never-approved", "changed-after-approval"],
)
def test_a_failing_case_that_does_not_gate_leaves_the_gate_passed(tmp_path, options):
    plan = make_plan(tmp_path, **options)

    gate = decide(
        plan, sessions("behaviour", "B1", "PPP") + sessions("behaviour", "B2", "FFF")
    )

    assert verdict(gate) == PASSED
    result = case_result(gate, "B2")
    assert (result.gating, result.outcome, result.fails_gate) == (False, "failed", False)


@pytest.mark.parametrize(
    ("small", "codex", "expected"),
    [("PPP", "FFF", PASSED), ("FFF", "PPP", FAILED)],
)
def test_only_a_gating_configuration_can_fail_the_gate(tmp_path, small, codex, expected):
    plan = make_plan(
        tmp_path, behaviour=[behaviour_case()], agents=("claude-small", "codex")
    )

    gate = decide(
        plan,
        sessions("behaviour", "B1", small)
        + sessions("behaviour", "B1", codex, agent="codex"),
    )

    assert verdict(gate) == expected
    assert case_result(gate, "B1", "codex").fails_gate is False


@pytest.mark.parametrize(
    ("results", "passes_every_run"), [("PPP", True), ("PPF", False), ("FFF", False)]
)
def test_a_known_gap_never_gates_and_is_marked_when_it_passes_every_session(
    tmp_path, results, passes_every_run
):
    case = behaviour_case(gating=False, known_gap="issue-19")
    plan = make_plan(tmp_path, behaviour=[case, behaviour_case(id="B2")])

    gate = decide(
        plan, sessions("behaviour", "B1", results) + sessions("behaviour", "B2", "PPP")
    )

    assert verdict(gate) == PASSED
    result = case_result(gate, "B1")
    assert (result.known_gap, result.passes_every_run) == ("issue-19", passes_every_run)


# --------------------------------------------------------------------------- judge items


@pytest.mark.parametrize("outcome", ["failed", "no_verdict"])
def test_a_judge_item_counts_only_while_it_is_calibrated(tmp_path, outcome):
    plan = make_plan(tmp_path, behaviour=[behaviour_case()])
    results = [
        assessment("behaviour", "B1", run, outcome, item="grounded") for run in (1, 2, 3)
    ]

    uncalibrated = decide(plan, results, gating_items=frozenset({"citations"}))
    calibrated = decide(plan, results, gating_items=frozenset({"grounded"}))

    assert verdict(uncalibrated) == PASSED
    assert verdict(calibrated) == FAILED
    assert calibrated.gating_items == {"grounded"}


# --------------------------------------------------------------------------- trigger metrics


def trigger_cases(prefix, number, expected):
    return [
        trigger_case(id=f"{prefix}{index}", expected_trigger=expected)
        for index in range(1, number + 1)
    ]


def test_a_failing_trigger_case_fails_the_gate_while_both_metrics_pass(tmp_path):
    cases = trigger_cases("P", 10, True) + trigger_cases("N", 10, False)
    plan = make_plan(tmp_path, trigger=cases)
    results = []
    for case in cases:
        uses = "UUU" if case["expected_trigger"] else "NNN"
        if case["id"] == "P1":
            uses = "NNN"
        results += trigger_sessions(case["id"], uses, case["expected_trigger"])

    gate = decide(plan, results)

    assert (metric(gate, "trigger_recall").numerator, metric(gate, "trigger_recall").met) == (
        27,
        True,
    )
    assert metric(gate, "false_trigger_rate").met is True
    assert verdict(gate) == FAILED
    assert [case.case_id for case in gate.configurations[0].failing_cases] == ["P1"]
    assert gate.configurations[0].failing_metrics == ()


@pytest.mark.parametrize(
    ("one_miss", "expected"), [(3, PASSED), (4, FAILED)], ids=["at-0.9", "below-0.9"]
)
def test_trigger_recall_is_over_all_sessions_of_the_positive_cases(tmp_path, one_miss, expected):
    cases = trigger_cases("P", 10, True)
    plan = make_plan(tmp_path, trigger=cases)
    results = []
    for index, case in enumerate(cases):
        # Every case passes with 2 of 3, so only the metric can fail.
        results += trigger_sessions(case["id"], "UUN" if index < one_miss else "UUU", True)

    gate = decide(plan, results)

    recall = metric(gate, "trigger_recall")
    assert (recall.numerator, recall.denominator, recall.threshold) == (30 - one_miss, 30, 0.9)
    assert recall.value == pytest.approx((30 - one_miss) / 30)
    assert verdict(gate) == expected
    assert gate.configurations[0].failing_cases == ()


@pytest.mark.parametrize(
    ("false_uses", "expected"), [(3, PASSED), (4, FAILED)], ids=["at-0.1", "above-0.1"]
)
def test_the_false_trigger_rate_is_over_all_sessions_of_the_negative_cases(
    tmp_path, false_uses, expected
):
    cases = trigger_cases("N", 10, False)
    plan = make_plan(tmp_path, trigger=cases)
    results = []
    for index, case in enumerate(cases):
        results += trigger_sessions(case["id"], "NNU" if index < false_uses else "NNN", False)

    gate = decide(plan, results)

    rate = metric(gate, "false_trigger_rate")
    assert (rate.numerator, rate.denominator, rate.threshold) == (false_uses, 30, 0.1)
    assert verdict(gate) == expected
    assert [item.name for item in gate.configurations[0].failing_metrics] == (
        [] if expected == PASSED else ["false_trigger_rate"]
    )


def test_an_unapproved_trigger_case_is_left_out_of_the_metrics(tmp_path):
    cases = [trigger_case(), trigger_case(id="T2")]
    plan = make_plan(tmp_path, trigger=cases, unapproved=("T2",))
    results = trigger_sessions("T1", "UUU", True) + trigger_sessions("T2", "NNN", True)

    gate = decide(plan, results)

    assert verdict(gate) == PASSED
    assert metric(gate, "trigger_recall").denominator == 3


def test_a_metric_without_a_case_does_not_apply(tmp_path):
    plan = make_plan(tmp_path, trigger=[trigger_case()])

    gate = decide(plan, trigger_sessions("T1", "UUU", True))

    rate = metric(gate, "false_trigger_rate")
    assert (rate.denominator, rate.value, rate.met) == (0, None, None)
    assert verdict(gate) == PASSED


def test_a_metric_of_a_non_gating_configuration_cannot_fail_the_gate(tmp_path):
    plan = make_plan(tmp_path, trigger=[trigger_case()], agents=("claude-small", "codex"))
    results = trigger_sessions("T1", "UUU", True) + trigger_sessions(
        "T1", "NNN", True, agent="codex"
    )

    gate = decide(plan, results)

    assert metric(gate, "trigger_recall", "codex").met is False
    assert verdict(gate) == PASSED


# --------------------------------------------------------------------------- answer pass share


def answer_cases(gating, non_gating):
    cases = [answer_case(id=f"A{index}") for index in range(1, gating + 1)]
    cases += [
        answer_case(id=f"A{index}", gating=False)
        for index in range(gating + 1, gating + non_gating + 1)
    ]
    return cases


@pytest.mark.parametrize(
    ("failing", "expected"),
    [(("A5",), PASSED), (("A4", "A5"), FAILED)],
    ids=["at-0.8", "below-0.8"],
)
def test_the_answer_pass_share_counts_every_approved_answer_case_gating_or_not(
    tmp_path, failing, expected
):
    cases = answer_cases(gating=3, non_gating=2)
    plan = make_plan(tmp_path, answers=cases)
    results = []
    for case in cases:
        results += sessions("answer", case["id"], "PFF" if case["id"] in failing else "PPF")

    gate = decide(plan, results, gating_items=ANSWER_CONTENT)

    share = metric(gate, "answer_case_pass_share")
    assert (share.numerator, share.denominator, share.threshold) == (5 - len(failing), 5, 0.8)
    assert verdict(gate) == expected
    # Every gating case passed: only the share can have failed the gate.
    assert gate.configurations[0].failing_cases == ()


def test_a_gating_answer_case_fails_the_gate_while_the_share_passes(tmp_path):
    cases = answer_cases(gating=5, non_gating=0)
    plan = make_plan(tmp_path, answers=cases)
    results = []
    for case in cases:
        results += sessions("answer", case["id"], "FFF" if case["id"] == "A1" else "PPP")

    gate = decide(plan, results, gating_items=ANSWER_CONTENT)

    assert metric(gate, "answer_case_pass_share").met is True
    assert verdict(gate) == FAILED


def test_an_unapproved_answer_case_is_left_out_of_the_share(tmp_path):
    cases = answer_cases(gating=2, non_gating=0)
    plan = make_plan(tmp_path, answers=cases, unapproved=("A2",))
    results = sessions("answer", "A1", "PPP") + sessions("answer", "A2", "FFF")

    gate = decide(plan, results, gating_items=ANSWER_CONTENT)

    share = metric(gate, "answer_case_pass_share")
    assert (share.numerator, share.denominator) == (1, 1)
    assert verdict(gate) == PASSED


def test_without_an_approved_answer_case_the_share_cannot_fail_the_gate(tmp_path):
    plan = make_plan(
        tmp_path, behaviour=[behaviour_case()], answers=[answer_case()], unapproved=("A1",)
    )
    results = sessions("behaviour", "B1", "PPP") + sessions("answer", "A1", "FFF")

    gate = decide(plan, results, gating_items=ANSWER_CONTENT)

    share = metric(gate, "answer_case_pass_share")
    assert (share.value, share.met) == (None, None)
    assert verdict(gate) == PASSED


def test_only_the_metrics_of_the_layers_of_the_run_are_computed(tmp_path):
    plan = make_plan(tmp_path, behaviour=[behaviour_case()])

    gate = decide(plan, sessions("behaviour", "B1", "PPP"))

    assert gate.configurations[0].metrics == ()


# --------------------------------------------------------------------------- incomplete runs


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        (JudgeCounts(calls=20, failures=1), PASSED),
        (JudgeCounts(calls=19, failures=1), INCOMPLETE),
        (JudgeCounts(calls=1, failures=1), INCOMPLETE),
    ],
)
def test_judge_failures_above_the_configured_share_end_the_run(tmp_path, counts, expected):
    plan = make_plan(tmp_path, behaviour=[behaviour_case()])

    gate = decide(plan, sessions("behaviour", "B1", "PPP"), counts=counts)

    assert verdict(gate) == expected
    assert bool(gate.incomplete_reasons) is (expected == INCOMPLETE)


@pytest.mark.parametrize("results", ["PPP", "FFF"])
def test_a_harness_fault_makes_the_run_incomplete_whatever_the_cases_did(tmp_path, results):
    plan = make_plan(tmp_path, behaviour=[behaviour_case()])

    gate = decide(
        plan, sessions("behaviour", "B1", results), faults=("the usage limit was reached",)
    )

    assert verdict(gate) == INCOMPLETE
    assert gate.incomplete_reasons == ("the usage limit was reached",)


@pytest.mark.parametrize(
    ("results", "outcome"),
    [
        ("PP", "passed"),
        ("FF", "failed"),
        ("P", "not_finished"),
        ("PF", "not_finished"),
        ("", "not_finished"),
    ],
)
def test_a_missing_session_makes_the_run_incomplete(tmp_path, results, outcome):
    plan = make_plan(tmp_path, behaviour=[behaviour_case()])

    gate = decide(plan, sessions("behaviour", "B1", results))

    assert verdict(gate) == INCOMPLETE
    assert f"{3 - len(results)} of 3 planned sessions" in gate.incomplete_reasons[0]
    result = case_result(gate, "B1")
    assert (result.outcome, result.runs_done, result.passes_every_run) == (
        outcome,
        len(results),
        False,
    )


def test_a_missing_session_of_a_non_gating_configuration_also_counts(tmp_path):
    plan = make_plan(
        tmp_path, behaviour=[behaviour_case()], agents=("claude-small", "codex")
    )

    gate = decide(plan, sessions("behaviour", "B1", "PPP"))

    assert verdict(gate) == INCOMPLETE


def test_a_metric_with_missing_sessions_is_not_decided(tmp_path):
    plan = make_plan(tmp_path, trigger=[trigger_case()], answers=[answer_case()])
    results = trigger_sessions("T1", "UU", True) + sessions("answer", "A1", "P")

    gate = decide(plan, results)

    assert metric(gate, "trigger_recall").met is None
    assert metric(gate, "answer_case_pass_share").met is None
    assert verdict(gate) == INCOMPLETE


@pytest.mark.parametrize(
    "extra",
    [
        assessment("behaviour", "B1", 1),
        assessment("behaviour", "B1", 4),
        assessment("behaviour", "B9", 1),
        assessment("behaviour", "B1", 1, agent="claude-large"),
        assessment("answer", "B1", 1),
    ],
    ids=["twice", "unplanned-run", "unplanned-case", "unplanned-agent", "wrong-layer"],
)
def test_a_session_that_was_not_planned_once_is_refused(tmp_path, extra):
    plan = make_plan(tmp_path, behaviour=[behaviour_case()])

    with pytest.raises(ValueError, match="session"):
        decide(plan, [*sessions("behaviour", "B1", "PPP"), extra])


def test_the_thresholds_come_from_the_settings(tmp_path):
    plan = make_plan(tmp_path, answers=[answer_case(gating=False)])
    document = valid_settings(tmp_path)
    document["thresholds"]["answer_case_pass_share"] = 0.0
    document["thresholds"]["judge_failure_share"] = 1.0
    relaxed = plan_run(
        load(tmp_path, document),
        load_cases(tmp_path / "cases"),
        "full",
        agents=("claude-small",),
        layers=("answer",),
    )
    results = sessions("answer", "A1", "FFF")
    counts = JudgeCounts(calls=2, failures=2)

    def judged(planned):
        return decide(planned, results, counts=counts, gating_items=ANSWER_CONTENT)

    assert verdict(judged(plan)) == INCOMPLETE
    assert verdict(judged(relaxed)) == PASSED


# --------------------------------------------------------------------------- nothing decides


@pytest.mark.parametrize(
    "options",
    [
        {"behaviour": [behaviour_case()], "unapproved": ("B1",)},
        {"behaviour": [behaviour_case(gating=False)]},
        {"behaviour": [behaviour_case()], "agents": ("codex",)},
        {"trigger": [trigger_case()], "unapproved": ("T1",)},
    ],
    ids=["no-approval", "marked-non-gating", "no-gating-configuration", "empty-metrics"],
)
def test_a_run_in_which_nothing_gates_is_incomplete(tmp_path, options):
    plan = make_plan(tmp_path, **options)
    agent = options.get("agents", ("claude-small",))[0]
    if "trigger" in options:
        results = trigger_sessions("T1", "UUU", True, agent=agent)
    else:
        results = sessions("behaviour", "B1", "PPP", agent=agent)

    gate = decide(plan, results)

    assert verdict(gate) == INCOMPLETE
    assert len(gate.incomplete_reasons) == 1
    assert "nothing in this run gates" in gate.incomplete_reasons[0]


def test_an_approved_answer_case_that_does_not_gate_still_decides_by_the_share(tmp_path):
    plan = make_plan(tmp_path, answers=[answer_case(gating=False)])

    gate = decide(plan, sessions("answer", "A1", "PPP"), gating_items=ANSWER_CONTENT)

    assert verdict(gate) == PASSED


# --------------------------------------------------------------------------- answer grading

# Per expectation of an answer case: the case's content and the rubric item that grades it.
EXPECTATIONS = {
    "facts": ({}, "facts"),
    "key_points": ({"facts": ..., "key_points": [key_point()]}, "key_points"),
    "abstention": (
        {
            "facts": ...,
            "abstention": {"reason": "It is not disclosed.", "accessions": [ACCESSION]},
        },
        "abstention",
    ),
}


@pytest.mark.parametrize(
    ("expectation", "missing"),
    [
        (expectation, missing)
        for expectation, (_, own) in EXPECTATIONS.items()
        for missing in (own, "grounded", "citations")
    ],
)
def test_an_answer_case_with_an_uncalibrated_content_item_is_not_graded(
    tmp_path, expectation, missing
):
    changes, own = EXPECTATIONS[expectation]
    plan = make_plan(tmp_path, answers=[answer_case(**changes)])
    calibrated = frozenset({own, "grounded", "citations"})
    results = sessions("answer", "A1", "PPP")

    graded = decide(plan, results, gating_items=calibrated)
    gate = decide(plan, results, gating_items=calibrated - {missing})

    assert verdict(graded) == PASSED
    assert case_result(graded, "A1").outcome == "passed"
    assert verdict(gate) == INCOMPLETE
    result = case_result(gate, "A1")
    assert (result.outcome, result.uncalibrated_items) == ("not_graded", (missing,))
    assert (result.passed_runs, result.passes_every_run, result.fails_gate) == (0, False, False)
    assert metric(gate, "answer_case_pass_share").met is None
    (reason,) = gate.incomplete_reasons
    assert "not graded" in reason and "claude-small A1" in reason and missing in reason


def test_the_invariant_items_are_not_needed_to_grade_an_answer_case(tmp_path):
    plan = make_plan(tmp_path, answers=[answer_case()])

    gate = decide(plan, sessions("answer", "A1", "PPP"), gating_items=ANSWER_CONTENT)

    assert case_result(gate, "A1").outcome == "passed"


@pytest.mark.parametrize("outcome", ["failed", "no_verdict"])
def test_a_calibrated_invariant_item_gates_an_answer_case(tmp_path, outcome):
    plan = make_plan(tmp_path, answers=[answer_case()])
    results = [
        assessment("answer", "A1", run, outcome, item="answer_language") for run in (1, 2, 3)
    ]

    without = decide(plan, results, gating_items=ANSWER_CONTENT)
    calibrated = decide(plan, results, gating_items=ANSWER_CONTENT | {"answer_language"})

    assert verdict(without) == PASSED
    assert verdict(calibrated) == FAILED


@pytest.mark.parametrize(
    "options",
    [{"unapproved": ("A1",)}, {"agents": ("claude-small", "codex")}],
    ids=["unapproved-case", "non-gating-configuration"],
)
def test_only_an_approved_case_of_a_gating_configuration_ends_the_run_when_not_graded(
    tmp_path, options
):
    plan = make_plan(
        tmp_path, behaviour=[behaviour_case()], answers=[answer_case()], **options
    )
    agents = options.get("agents", ("claude-small",))
    results = []
    for agent in agents:
        results += sessions("behaviour", "B1", "PPP", agent=agent)
        results += sessions("answer", "A1", "PPP", agent=agent)

    gate = decide(plan, results)

    assert {case_result(gate, "A1", agent).outcome for agent in agents} == {"not_graded"}
    if "unapproved" in options:
        assert verdict(gate) == PASSED
    else:
        (reason,) = gate.incomplete_reasons
        assert "claude-small A1" in reason and "codex" not in reason


def test_a_check_that_was_not_checked_neither_passes_nor_fails_a_session(tmp_path):
    plan = make_plan(tmp_path, behaviour=[behaviour_case()])
    unchecked = Check("other", "no_config_read", "a check", "not_checked", "detail")
    results = []
    for run, passed in ((1, True), (2, True), (3, False)):
        session = assessment("behaviour", "B1", run, passed)
        results.append(replace(session, checks=(*session.checks, unchecked)))

    gate = decide(plan, results)

    assert verdict(gate) == PASSED
    assert case_result(gate, "B1").passed_runs == 2


# --------------------------------------------------------------------------- the web arm


def test_an_answer_of_the_web_arm_is_graded_on_its_sources_not_on_citations(tmp_path):
    plan = make_plan(tmp_path, answers=[answer_case()], agents=("claude-web",))
    results = sessions("answer", "A1", "PPP", agent="claude-web")

    sec_rag_items = decide(plan, results, gating_items=ANSWER_CONTENT)
    web_items = decide(plan, results, gating_items=frozenset({"facts", "sourced"}))

    result = case_result(sec_rag_items, "A1", "claude-web")
    assert (result.outcome, result.uncalibrated_items) == ("not_graded", ("sourced",))
    assert case_result(web_items, "A1", "claude-web").outcome == "passed"


# A session of ``answer_case()`` whose abstention check waits for the user's verdict.
def waiting(run, agent="claude-small"):
    return assessment("answer", "A1", run, "needs_review", agent=agent, item="facts")


def test_a_case_whose_answers_wait_for_the_users_verdict_is_neither_passed_nor_failed(tmp_path):
    plan = make_plan(tmp_path, answers=[answer_case()])
    results = [assessment("answer", "A1", 1, True), waiting(2), waiting(3)]

    gate = decide(plan, results, gating_items=ANSWER_CONTENT)

    result = case_result(gate, "A1")
    assert (result.outcome, result.passed_runs, result.review_runs) == ("needs_review", 1, 2)
    assert (result.fails_gate, result.passes_every_run) == (False, False)
    # The pass share is not decided, and the run says why it cannot say that the agent passes.
    assert metric(gate, "answer_case_pass_share").met is None
    assert verdict(gate) == INCOMPLETE
    (reason,) = gate.incomplete_reasons
    assert "verdict" in reason and "review-outcomes" in reason and "claude-small A1" in reason


def test_a_case_that_cannot_pass_even_with_every_verdict_has_failed(tmp_path):
    plan = make_plan(tmp_path, answers=[answer_case()])
    results = [assessment("answer", "A1", 1, False), assessment("answer", "A1", 2, False), waiting(3)]

    gate = decide(plan, results, gating_items=ANSWER_CONTENT)

    assert case_result(gate, "A1").outcome == "failed"
    assert verdict(gate) == FAILED


def test_the_users_verdict_ends_the_wait(tmp_path):
    plan = make_plan(tmp_path, answers=[answer_case()])
    verified = [assessment("answer", "A1", run, True) for run in (1, 2, 3)]

    gate = decide(plan, verified, gating_items=ANSWER_CONTENT)

    assert (case_result(gate, "A1").outcome, verdict(gate)) == ("passed", PASSED)


def test_a_wait_for_a_verdict_of_a_configuration_that_does_not_gate_does_not_end_the_run(tmp_path):
    plan = make_plan(
        tmp_path, behaviour=[behaviour_case()], answers=[answer_case()],
        agents=("claude-small", "codex"),
    )
    results = [
        *sessions("behaviour", "B1", "PPP"),
        *sessions("behaviour", "B1", "PPP", agent="codex"),
        *sessions("answer", "A1", "PPP"),
        assessment("answer", "A1", 1, True, agent="codex"),
        waiting(2, agent="codex"),
        waiting(3, agent="codex"),
    ]

    gate = decide(plan, results, gating_items=ANSWER_CONTENT)

    assert case_result(gate, "A1", "codex").outcome == "needs_review"
    assert verdict(gate) == PASSED
