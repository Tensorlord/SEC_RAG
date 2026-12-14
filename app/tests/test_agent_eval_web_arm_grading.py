"""How the answers of the web arm are graded.

The sessions are built traces of the web arm (no skill, no command of the client) and judge
verdicts that the tests write down: the judge is never called. Expected outcomes come from the
specification: both arms are graded against the same facts, key points and abstentions; the web
arm gets the ``sourced`` item instead of the citation check; an abstention case answered with a
sourced value is ``needs_review`` until the user's verdict makes it a pass or a failure; every
arm reports whether its sources include the expected filing, and that gates nothing.
"""

from __future__ import annotations

import datetime
from decimal import Decimal

import pytest

from sec_rag.agent_eval.assertions import (
    SessionVerdicts,
    apply_outcome_review,
    assess_session,
    content_items,
)
from sec_rag.agent_eval.judge import CitedAccessions, KeyPointGrade, RubricVerdict, StatedValue
from sec_rag.agent_eval.outcome_review import OutcomeReview
from tests.agent_eval_sessions import (
    ACCESSION,
    OTHER_ACCESSION,
    answer,
    message,
    tool,
    trace,
    turn,
)
from tests.test_agent_eval_cases import fact, key_point

ABSTENTION = {"reason": "The filing gives no forecast.", "accessions": [ACCESSION]}
# What the judge's items are calibrated for in these tests.
ALL_ITEMS = frozenset({"facts", "key_points", "abstention", "sourced", "answer_language"})
EDGAR_URL = "https://www.sec.gov/Archives/edgar/data/1/{}/acme-10k.htm"
REVIEWED_ON = datetime.date(2026, 12, 9)


def web_session(*events, text="The answer."):
    return trace(
        turn(*events, message(text)), case_id="A1", layer="answer", agent="claude-web"
    )


def sourced_verdicts(*, sourced=True, abstained=None, **others):
    return SessionVerdicts(
        invariant=(RubricVerdict("answer_language", True, "English."),),
        sourced=RubricVerdict("sourced", sourced, "Names the source."),
        abstention=None if abstained is None else RubricVerdict("abstention", abstained, "x"),
        **others,
    )


def assess(case, session, verdicts, *, skill=False, review=None):
    return assess_session(
        case, session, verdicts, value_tolerance_share=0.02, skill=skill, review=review
    )


def outcomes(result):
    return {check.id: check.outcome for check in result.checks}


def stated(value="96995000000", precision="1"):
    return (StatedValue("revenue", Decimal(value), Decimal(precision), "As written."),)


# --------------------------------------------------------------------------- the checks of the arm


def test_the_web_arm_is_graded_on_its_expectation_and_its_sources_not_on_citations():
    case = answer(facts=[fact()])
    verdicts = sourced_verdicts(stated_values=stated())

    result = assess(case, web_session(), verdicts)

    assert list(outcomes(result)) == [
        "completion",
        "fact-revenue",
        "sourced",
        "invariant-answer_language",
        "source_filing",
    ]
    assert {check.id: check.judge_item for check in result.checks} == {
        "completion": None,
        "fact-revenue": "facts",
        "sourced": "sourced",
        "invariant-answer_language": "answer_language",
        "source_filing": None,
    }


def test_both_arms_are_graded_against_the_same_expected_facts_and_key_points():
    for expectation, verdicts in (
        ({"facts": [fact()]}, {"stated_values": stated()}),
        (
            {"facts": ..., "key_points": [key_point()]},
            {"key_points": (KeyPointGrade("new_service", "covered", "Says so."),)},
        ),
    ):
        case = answer(**expectation)
        web = assess(case, web_session(), sourced_verdicts(**verdicts))
        with_skill = assess(case, web_session(), sourced_verdicts(**verdicts), skill=True)
        expected = "fact-revenue" if "stated_values" in verdicts else "key_points"

        assert outcomes(web)[expected] == outcomes(with_skill)[expected] == "passed"


@pytest.mark.parametrize(
    ("skill", "expected"),
    [
        (True, ("facts", "grounded", "citations")),
        (False, ("facts", "sourced")),
    ],
)
def test_the_items_that_grade_an_answer_depend_on_the_arm(skill, expected):
    assert content_items(answer(facts=[fact()]), skill=skill) == expected


def test_a_web_answer_passes_when_every_counted_item_is_calibrated_and_passes():
    result = assess(answer(facts=[fact()]), web_session(), sourced_verdicts(stated_values=stated()))

    assert result.passes(ALL_ITEMS)
    # Until the items are calibrated for the judge model, its verdicts count for nothing.
    assert [c.id for c in result.checks if result.counts(c, frozenset())] == ["completion"]


def test_an_answer_without_a_named_source_fails_the_sourced_item():
    verdicts = sourced_verdicts(sourced=False, stated_values=stated())

    result = assess(answer(facts=[fact()]), web_session(), verdicts)

    assert outcomes(result)["sourced"] == "failed"
    assert not result.passes(ALL_ITEMS)


def test_no_word_of_the_answer_decides_whether_it_names_a_source():
    """Without the judge's verdict the check has none, whatever the answer says."""
    text = "Source: https://www.sec.gov/ - the sources are cited, accession " + ACCESSION
    verdicts = SessionVerdicts(
        invariant=(RubricVerdict("answer_language", True, "English."),),
        stated_values=stated(),
    )

    result = assess(answer(facts=[fact()]), web_session(text=text), verdicts)

    assert outcomes(result)["sourced"] == "no_verdict"
    assert not result.passes(ALL_ITEMS)


def test_the_web_arm_has_no_use_for_the_invariants_that_need_the_service():
    verdicts = sourced_verdicts(stated_values=stated())

    result = assess(answer(facts=[fact()]), web_session(), verdicts)

    assert [c.id for c in result.checks if c.id.startswith("invariant-")] == [
        "invariant-answer_language"
    ]
    assert "grounded" not in outcomes(result) and "citations" not in outcomes(result)


# --------------------------------------------------------------------------- the expected filing


@pytest.mark.parametrize(
    ("events", "text", "cited", "outcome"),
    [
        ((), f"Revenue was 97 billion (filing {ACCESSION}).", (), "passed"),
        ((), "See " + EDGAR_URL.format(ACCESSION.replace("-", "")), (), "passed"),
        ((tool("web_fetch", "WebFetch", input={"url": EDGAR_URL.format("000000000125000001")}),),
         "No source written out.", (), "passed"),
        ((), "Revenue was 97 billion.", (ACCESSION,), "passed"),
        ((), "Revenue was 97 billion.", (ACCESSION.replace("-", ""),), "passed"),
        ((), f"Revenue was 97 billion (filing {OTHER_ACCESSION}).", (), "failed"),
        ((), "Revenue was 97 billion (a news site).", (), "failed"),
        ((tool("web_search", "WebSearch", input={"query": ACCESSION}),), "No source.", (), "failed"),
        ((), "Digits alone 000000000125000001 are no URL.", (), "failed"),
    ],
    ids=[
        "accession-in-the-answer",
        "edgar-url-in-the-answer",
        "fetched-edgar-page",
        "accession-the-judge-extracted",
        "extracted-without-dashes",
        "another-filing",
        "no-filing",
        "a-search-is-no-source",
        "bare-digits",
    ],
)
def test_every_arm_reports_whether_its_sources_include_the_expected_filing(
    events, text, cited, outcome
):
    verdicts = sourced_verdicts(
        stated_values=stated(), cited_accessions=CitedAccessions(cited, "Listed.")
    )
    session = web_session(*events, text=text)

    for skill in (False, True):
        result = assess(answer(facts=[fact()]), session, verdicts, skill=skill)
        found = next(check for check in result.checks if check.id == "source_filing")

        assert found.outcome == outcome


def test_the_report_of_the_expected_filing_gates_nothing():
    verdicts = sourced_verdicts(stated_values=stated())

    result = assess(answer(facts=[fact()]), web_session(text="No accession."), verdicts)

    found = next(check for check in result.checks if check.id == "source_filing")
    assert (found.outcome, found.reported, found.judge_item) == ("failed", True, None)
    assert not result.counts(found, ALL_ITEMS)
    assert result.passes(ALL_ITEMS)


def test_the_expected_filing_of_an_abstention_case_is_the_one_it_names():
    case = answer(facts=..., abstention={**ABSTENTION, "accessions": [OTHER_ACCESSION]},
                  filings=[{"company": "ACME", "period": "FY2023", "form": "10-K",
                            "accession": ACCESSION},
                           {"company": "ACME", "period": "FY2022", "form": "10-K",
                            "accession": OTHER_ACCESSION}])
    verdicts = sourced_verdicts(abstained=True)

    result = assess(case, web_session(text=f"Not in {OTHER_ACCESSION}."), verdicts)

    assert outcomes(result)["source_filing"] == "passed"


# --------------------------------------------------------------------------- needs_review


def abstention_case():
    return answer(facts=..., abstention=ABSTENTION)


def test_an_abstention_that_the_answer_makes_passes_without_a_review():
    result = assess(abstention_case(), web_session(), sourced_verdicts(abstained=True))

    assert outcomes(result)["abstention"] == "passed"
    assert result.passes(ALL_ITEMS) and not result.needs_review


def test_an_abstention_case_answered_with_a_sourced_value_needs_review():
    verdicts = sourced_verdicts(sourced=True, abstained=False)

    result = assess(abstention_case(), web_session(), verdicts)

    assert outcomes(result)["abstention"] == "needs_review"
    assert result.needs_review
    # It is no pass, whatever is calibrated, and no failure either.
    assert not result.passes(ALL_ITEMS)
    assert not [c.id for c in result.checks if c.outcome == "failed" and not c.reported]


def test_the_sourced_check_of_an_abstention_case_is_reported_and_does_not_decide_the_session():
    abstained = assess(abstention_case(), web_session(), sourced_verdicts(sourced=False, abstained=True))

    sourced = next(check for check in abstained.checks if check.id == "sourced")
    assert (sourced.outcome, sourced.reported) == ("failed", True)
    assert abstained.passes(ALL_ITEMS)


@pytest.mark.parametrize(
    ("sourced", "abstained"),
    [(False, False), (None, False)],
    ids=["no-source-named", "no-verdict-on-the-source"],
)
def test_an_answer_that_neither_abstains_nor_names_a_source_fails_without_a_review(
    sourced, abstained
):
    verdicts = SessionVerdicts(
        invariant=(RubricVerdict("answer_language", True, "English."),),
        sourced=None if sourced is None else RubricVerdict("sourced", sourced, "x"),
        abstention=RubricVerdict("abstention", abstained, "Gives a value."),
    )

    result = assess(abstention_case(), web_session(), verdicts)

    assert outcomes(result)["abstention"] == "failed"
    assert not result.needs_review


def test_without_a_verdict_on_the_abstention_the_check_has_none():
    verdicts = SessionVerdicts(
        invariant=(RubricVerdict("answer_language", True, "English."),),
        sourced=RubricVerdict("sourced", True, "x"),
    )

    result = assess(abstention_case(), web_session(), verdicts)

    assert outcomes(result)["abstention"] == "no_verdict"


@pytest.mark.parametrize(("verdict", "outcome"), [("verified", "passed"), ("rejected", "failed")])
def test_the_users_verdict_turns_a_review_into_a_pass_or_a_failure(verdict, outcome):
    verdicts = sourced_verdicts(sourced=True, abstained=False)
    review = OutcomeReview(verdict=verdict, date=REVIEWED_ON)

    result = assess(abstention_case(), web_session(), verdicts, review=review)

    assert outcomes(result)["abstention"] == outcome
    assert not result.needs_review
    assert result.passes(ALL_ITEMS) is (verdict == "verified")
    detail = next(check.detail for check in result.checks if check.id == "abstention")
    assert f"the user {verdict} the value on 2026-12-09" in detail


def test_a_verdict_changes_nothing_but_the_check_that_waited():
    verdicts = sourced_verdicts(sourced=True, abstained=False)
    waiting = assess(abstention_case(), web_session(), verdicts)

    decided = apply_outcome_review(waiting, OutcomeReview(verdict="verified", date=REVIEWED_ON))

    for before, after in zip(waiting.checks, decided.checks, strict=True):
        if before.id != "abstention":
            assert before == after
    assert decided.trace == waiting.trace and decided.verdicts == waiting.verdicts


def test_a_verdict_does_not_turn_a_check_that_did_not_wait():
    review = OutcomeReview(verdict="verified", date=REVIEWED_ON)
    failed = assess(
        abstention_case(), web_session(), sourced_verdicts(sourced=False, abstained=False),
        review=review,
    )

    assert outcomes(failed)["abstention"] == "failed"


def test_the_sec_rag_arm_grades_an_abstention_as_it_always_did():
    """With the skill a value in place of an abstention is a failure, never a review."""
    verdicts = sourced_verdicts(sourced=True, abstained=False)

    result = assess(abstention_case(), web_session(), verdicts, skill=True)

    assert outcomes(result)["abstention"] == "failed"
    assert "sourced" not in outcomes(result)
    assert not result.needs_review
