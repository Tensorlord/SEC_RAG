"""The comparison of the arms, from recorded runs of both arms.

Two stored runs are made with the real grading, gate and report: a warm run of the ``sec-rag``
arm and the ``web`` arm, and a cold run of the ``sec-rag`` arm. Their traces carry the usage per
model that the agent reported, and the warm and cold runs the stage events of the local stack.
Every expected figure below is worked out by hand from the specification: a pass is every
counted check passed (a deterministic check or one on a judge item that gates; the verdicts on
uncalibrated items are shown apart), ``needs_review`` is no pass until the user's verdict, the
first session of each filing on a cold index is shown apart from the later ones, the cost is the
tokens of each model at its configured price plus the web searches at theirs plus the pipeline's
provider usage at the prices of ``pipeline_eval.json``, and p50/p95 interpolate between ranks.
"""

from __future__ import annotations

import datetime
import json
from dataclasses import replace
from decimal import Decimal

import pytest

from sec_rag.agent_eval.assertions import SessionVerdicts, assess_session
from sec_rag.agent_eval.comparison import (
    ComparisonError,
    compare_runs,
    load_run,
    write_comparison,
)
from sec_rag.agent_eval.gate import evaluate_gate
from sec_rag.agent_eval.judge import (
    INVARIANT_RUBRIC,
    CitedAccessions,
    JudgeCounts,
    RubricVerdict,
    StatedValue,
    UnsupportedClaims,
)
from sec_rag.agent_eval.outcome_review import record_outcome_reviews
from sec_rag.agent_eval.report import write_report
from sec_rag.agent_eval.session_stage_events import (
    STAGE_EVENTS_FILE,
    EventWindow,
    RunStageEvents,
    read_stage_events,
    stage_events_document,
)
from sec_rag.agent_eval.trace import ModelUsage
from sec_rag.pipeline.stage_events import (
    EVENT_FIELDS,
    EVIDENCE_SEARCH_FINISHED,
    INDEX_JOB_FINISHED,
)
from sec_rag.pipeline_eval.cost import PricedModels
from sec_rag.pipeline_eval.settings import Prices
from sec_rag.pipeline_eval.stage_event_records import StageEvent
from tests.agent_eval_sessions import (
    ACCESSION,
    command,
    message,
    skill_use,
    tool,
    trace,
    turn,
)
from tests.test_agent_eval_cases import OTHER_ACCESSION, answer_case, fact, filing
from tests.test_agent_eval_gate import make_plan
from tests.test_agent_eval_report import metadata

WARM, COLD = "run-warm", "run-cold"
SEC_RAG, WEB = "claude-small", "claude-web"
# What the judge is calibrated for in both runs: every item but the web arm's ``sourced``.
CALIBRATED = frozenset(
    {"facts", "abstention", "grounded", "citations", *(item.item_id for item in INVARIANT_RUBRIC)}
)
ABSTENTION = {"reason": "The filing gives no forecast.", "accessions": [ACCESSION]}
PIPELINE_PRICES = Prices.model_validate_json(
    json.dumps({
        "read_on": "2026-12-09",
        "embedding": {"openai/emb-s": {"input": 0.02, "source": "https://prices.example/e"}},
        "rerank": {"voyage/rr": {"input": 0.05, "source": "https://prices.example/r"}},
    })
)
MODELS = PricedModels("openai/emb-s", "voyage/rr")


# --------------------------------------------------------------------------- builders


def usage(model="model-a", *, uncached=0, output=0, read=0, write_5m=0, write_1h=0, searches=0):
    return ModelUsage(
        model=model,
        uncached_input_tokens=uncached,
        output_tokens=output,
        cache_read_tokens=read,
        cache_write_tokens=write_5m + write_1h,
        cache_write_5m_tokens=write_5m,
        cache_write_1h_tokens=write_1h,
        web_search_requests=searches,
    )


def event(name, **fields):
    return StageEvent(name, {**dict.fromkeys(EVENT_FIELDS[name]), "event": name, **fields})


def evidence_search(embedding=100, rerank=1000):
    return event(
        EVIDENCE_SEARCH_FINISHED,
        status="ok",
        duration_seconds=1.0,
        embed_seconds=0.1,
        embedding_tokens=embedding,
        rerank_tokens=rerank,
    )


def index_job(embedding=50000):
    return event(
        INDEX_JOB_FINISHED,
        job_id="job-1",
        accession=ACCESSION,
        embed_seconds=3.0,
        chunk_count=100,
        embedding_tokens=embedding,
        outcome="ready",
    )


def stated(value):
    return (StatedValue("revenue", Decimal(value), Decimal("1"), "As written."),)


def sec_rag_verdicts(*, revenue="96995000000", abstained=None):
    return SessionVerdicts(
        invariant=tuple(RubricVerdict(item.item_id, True, "Holds.") for item in INVARIANT_RUBRIC),
        unsupported_claims=UnsupportedClaims((), "Nothing unsupported."),
        cited_accessions=CitedAccessions((ACCESSION,), "Listed."),
        stated_values=None if abstained is not None else stated(revenue),
        abstention=None if abstained is None else RubricVerdict("abstention", abstained, "x"),
    )


def web_verdicts(*, sourced=True, abstained=None):
    return SessionVerdicts(
        invariant=(RubricVerdict("answer_language", True, "English."),),
        sourced=RubricVerdict("sourced", sourced, "Names its source."),
        stated_values=None if abstained is not None else stated("96995000000"),
        abstention=None if abstained is None else RubricVerdict("abstention", abstained, "x"),
    )


class StoredRun:
    """One run of the plan: sessions graded for real, its report, stage events and verdicts."""

    def __init__(self, plan, run_id, *, calibrated=CALIBRATED):
        self.plan, self.run_id, self.calibrated = plan, run_id, calibrated
        self.cases = {item.id: item.case for item in plan.cases["answer"]}
        self.sessions = []
        self.windows = {}
        self.setup = EventWindow(())

    def session(self, agent, case_id, run_index, *, events, verdicts, wall, models,
                commands=(), window=None, started_after=0):
        recorded = trace(
            turn(*events, message("The answer.")),
            commands=commands,
            case_id=case_id,
            layer="answer",
            agent=agent,
            run_index=run_index,
            wall_seconds=wall,
            run_id=self.run_id,
            started_after=started_after,
        ).model_copy(update={"model_usage": models})
        skill = agent == SEC_RAG
        self.sessions.append(
            assess_session(
                self.cases[case_id], recorded, verdicts, value_tolerance_share=0.02, skill=skill
            )
        )
        if window is not None:
            self.windows[f"{agent}/{case_id}/{run_index}"] = window

    def sec_rag(self, case_id, run_index, *, wall, models, events=(), verdicts=None, **options):
        self.session(
            SEC_RAG, case_id, run_index,
            events=(skill_use(), tool("shell", "Bash")),
            commands=(command("evidence search", body={"accession": ACCESSION}),),
            verdicts=verdicts or sec_rag_verdicts(),
            wall=wall,
            models=models,
            window=EventWindow(tuple(events)),
            **options,
        )

    def write(self):
        gate = evaluate_gate(
            self.plan,
            self.sessions,
            judge_counts=JudgeCounts(calls=10, failures=0),
            gating_items=self.calibrated,
        )
        directory = write_report(self.plan, gate, metadata(run_id=self.run_id), secrets={})
        if self.windows:
            document = stage_events_document(RunStageEvents(MODELS, self.setup, self.windows))
            (directory / STAGE_EVENTS_FILE).write_text(json.dumps(document), encoding="utf-8")
        return directory


def recorded_runs(tmp_path, *, verdicts=True, calibrated=CALIBRATED):
    """The warm run of both arms and the cold run of the sec-rag arm, as the report root holds
    them, with the user's verdict on one session of the web arm. ``calibrated``: the judge items
    that gate in both runs."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    plan = make_plan(
        tmp_path,
        answers=[
            answer_case(id="A1"),
            answer_case(id="A2", facts=..., abstention=ABSTENTION),
            answer_case(id="A3"),
        ],
        unapproved=("A3",),
        agents=(SEC_RAG, WEB),
        runs=2,
    )
    warm = StoredRun(plan, WARM, calibrated=calibrated)
    warm.setup = EventWindow((index_job(), index_job()))
    warm.sec_rag("A1", 1, wall=20, events=[evidence_search()],
                 models=(usage(uncached=1000, output=500, read=10000, write_1h=2000),))
    warm.sec_rag("A1", 2, wall=40, events=[evidence_search()],
                 verdicts=sec_rag_verdicts(revenue="50000000000"),
                 models=(usage(uncached=1000, output=500, read=10000, write_1h=2000),))
    warm.sec_rag("A2", 1, wall=30, events=[evidence_search(), evidence_search()],
                 verdicts=sec_rag_verdicts(abstained=True),
                 models=(usage(uncached=2000, output=1000),))
    warm.sec_rag("A2", 2, wall=60, verdicts=sec_rag_verdicts(abstained=True),
                 models=(usage(uncached=2000, output=1000),))
    warm.sec_rag("A3", 1, wall=500, models=(usage(uncached=10**6),))
    searched = (tool("other", "ToolSearch"), tool("web_search", "WebSearch"))
    warm.session(WEB, "A1", 1, events=(*searched, tool("web_fetch", "WebFetch")),
                 verdicts=web_verdicts(), wall=25,
                 models=(usage(uncached=10, output=300, read=40000, write_1h=1000),
                         usage("model-h", uncached=20000, output=500, searches=2)))
    # From memory, without a tool call and without naming a source.
    warm.session(WEB, "A1", 2, events=(), verdicts=web_verdicts(sourced=False), wall=10,
                 models=(usage(uncached=5, output=100, write_1h=20000),))
    for run_index, wall in ((1, 35), (2, 45)):
        # The filing gives no forecast; the answer gives one and names its source.
        warm.session(WEB, "A2", run_index, events=(tool("web_search", "WebSearch"),),
                     verdicts=web_verdicts(abstained=False), wall=wall,
                     models=(usage(uncached=10, output=200, read=30000),
                             usage("model-h", uncached=10000, output=200, searches=1)))
    warm_directory = warm.write()
    if verdicts:
        record_outcome_reviews(
            warm_directory, {f"{WEB}/A2/1": "verified"}, datetime.date(2026, 12, 11)
        )

    cold_plan = replace(
        plan,
        profile=replace(plan.profile, agents=plan.profile.agents[:1], index="cold"),
    )
    cold = StoredRun(cold_plan, COLD, calibrated=calibrated)
    cold.sec_rag("A1", 1, wall=90, events=[index_job(), evidence_search()],
                 models=(usage(uncached=3000, output=1000, read=50000, write_5m=1000,
                               write_1h=4000),))
    cold.sec_rag("A1", 2, wall=30, started_after=100, events=[evidence_search(embedding=None)],
                 models=(usage(uncached=1000, output=500, read=10000, write_1h=2000),))
    cold.write()
    root = plan.settings.report_root
    return plan.settings, [load_run(root, WARM), load_run(root, COLD)]


def comparison(tmp_path, **options):
    settings, runs = recorded_runs(tmp_path, **options)
    return compare_runs(runs, settings.prices, PIPELINE_PRICES)


def arm(data, name):
    return next(item for item in data["arms"] if item["arm"] == name)


def case_of(arm_data, case_id):
    return next(item for item in arm_data["cases"] if item["case_id"] == case_id)


# --------------------------------------------------------------------------- the arms


def test_the_arms_are_named_by_what_the_agent_has_and_the_index_and_kept_apart(tmp_path):
    data = comparison(tmp_path)

    assert [(item["arm"], item["run_id"], item["agent"], item["index"]) for item in data["arms"]] == [
        ("sec-rag-warm", WARM, SEC_RAG, "warm"),
        ("web", WARM, WEB, None),
        ("sec-rag-cold", COLD, SEC_RAG, "cold"),
    ]
    assert [run["run_id"] for run in data["runs"]] == [WARM, COLD]


def test_pass_shares_count_the_deterministic_checks_and_the_gating_judge_items(tmp_path):
    data = comparison(tmp_path)

    warm, web, cold = (arm(data, name) for name in ("sec-rag-warm", "web", "sec-rag-cold"))
    # sec-rag warm: A1/2 states another value; the other three pass.
    assert (warm["sessions"], warm["passed_sessions"], warm["pass_share"]) == (4, 3, 0.75)
    assert [(case["case_id"], case["passed_sessions"], case["pass_share"])
            for case in warm["cases"]] == [("A1", 1, 0.5), ("A2", 2, 1.0)]
    assert warm["uncalibrated"] is None
    # web: A1/1 passes; A1/2 names no source, but sourced does not gate, so it passes the
    # headline; A2/1 passes by the user's verdict; A2/2 still waits for it.
    assert (web["sessions"], web["passed_sessions"], web["pass_share"]) == (4, 3, 0.75)
    assert (cold["sessions"], cold["passed_sessions"], cold["pass_share"]) == (2, 2, 1.0)


def test_verdicts_on_uncalibrated_items_are_shown_apart_from_the_headline(tmp_path):
    web = arm(comparison(tmp_path), "web")

    # With the verdict on sourced, A1/2 fails: 2 of 4 sessions.
    assert web["uncalibrated"] == {"items": ["sourced"], "passed_sessions": 2, "pass_share": 0.5}
    assert case_of(web, "A1")["uncalibrated"] == {
        "items": ["sourced"], "passed_sessions": 1, "pass_share": 0.5
    }
    assert (case_of(web, "A1")["passed_sessions"], case_of(web, "A1")["pass_share"]) == (2, 1.0)
    # On the abstention case sourced is only reported: nothing uncalibrated would count.
    assert case_of(web, "A2")["uncalibrated"] is None


def test_a_content_item_that_does_not_gate_leaves_the_headline(tmp_path):
    data = comparison(tmp_path, calibrated=CALIBRATED - {"facts"})

    warm, web = arm(data, "sec-rag-warm"), arm(data, "web")
    # sec-rag warm: the wrong value of A1/2 fails only facts, which no longer counts.
    assert (warm["passed_sessions"], warm["pass_share"]) == (4, 1.0)
    assert warm["uncalibrated"] == {"items": ["facts"], "passed_sessions": 3, "pass_share": 0.75}
    # web: headline as before (A2/2 waits for the user's verdict); with facts and sourced
    # counted, A1/2 fails on sourced.
    assert (web["passed_sessions"], web["pass_share"]) == (3, 0.75)
    assert web["uncalibrated"] == {
        "items": ["facts", "sourced"], "passed_sessions": 2, "pass_share": 0.5
    }


def test_needs_review_is_counted_and_is_no_pass_until_the_user_decides(tmp_path):
    without = arm(comparison(tmp_path / "without", verdicts=False), "web")
    with_verdict = comparison(tmp_path / "with")

    # A1/1 and A1/2 pass the headline; both A2 sessions wait for the user's verdict.
    assert (without["needs_review"], without["passed_sessions"]) == (2, 2)
    web = arm(with_verdict, "web")
    assert (web["needs_review"], web["passed_sessions"]) == (1, 3)
    assert (case_of(web, "A2")["needs_review"], case_of(web, "A2")["passed_sessions"]) == (1, 1)
    abstention = next(check for check in web["checks"] if check["check"] == "abstention")
    assert (abstention["passed"], abstention["needs_review"]) == (1, 1)
    # The report says which verdicts it applied.
    assert with_verdict["verdicts_applied"] == [
        {"run_id": WARM, "session": f"{WEB}/A2/1", "verdict": "verified", "date": "2026-12-11"}
    ]


def test_judge_items_below_the_agreement_threshold_are_marked_uncalibrated(tmp_path):
    data = comparison(tmp_path)

    web, warm = arm(data, "web"), arm(data, "sec-rag-warm")
    assert web["uncalibrated"]["items"] == ["sourced"]
    assert warm["uncalibrated"] is None
    states = {check["check"]: (check["uncalibrated"], check["reported"]) for check in web["checks"]}
    assert states == {
        "completion": (False, False),
        "facts": (False, False),
        "abstention": (False, False),
        "sourced": (True, False),
        "answer_language": (False, False),
        "source_filing": (False, True),
    }
    sourced = next(check for check in web["checks"] if check["check"] == "sourced")
    # Reported on the abstention cases, required on the fact case.
    assert (sourced["passed"], sourced["failed"]) == (3, 1)
    assert data["runs"][0]["calibrated_judge_items"] == sorted(CALIBRATED)


def test_wall_time_is_the_median_and_95th_percentile_of_the_sessions(tmp_path):
    data = comparison(tmp_path)

    # sec-rag warm 20, 40, 30, 60 s; web 25, 10, 35, 45 s; cold 90, 30 s.
    assert arm(data, "sec-rag-warm")["wall_time_seconds"] == {"p50": 35.0, "p95": 57.0}
    assert arm(data, "web")["wall_time_seconds"] == {"p50": 30.0, "p95": 43.5}
    assert arm(data, "sec-rag-cold")["wall_time_seconds"] == {"p50": 60.0, "p95": 87.0}
    assert case_of(arm(data, "web"), "A2")["wall_time_seconds"] == {"p50": 40.0, "p95": 44.5}
    assert arm(data, "web")["turns"] == {"p50": 1.0, "p95": 1.0}


def test_tool_calls_web_searches_and_fetches_are_counted_per_arm(tmp_path):
    data = comparison(tmp_path)
    web = arm(data, "web")

    assert web["tool_calls"] == 5
    assert web["sessions_without_tool_call"] == 1
    assert (web["web_searches"], web["web_fetches"]) == (3, 1)
    # What the search model ran and the API bills, which a call of the tool need not equal.
    assert web["web_search_requests"] == 4
    assert web["sec_rag_commands"] == 0
    assert arm(data, "sec-rag-warm")["sec_rag_commands"] == 4


def test_tokens_are_summed_by_kind_and_by_model(tmp_path):
    tokens = arm(comparison(tmp_path), "web")["tokens"]

    assert tokens["by_model"]["model-a"] == {
        "uncached_input_tokens": 10 + 5 + 10 + 10,
        "cache_read_tokens": 40000 + 30000 + 30000,
        "cache_write_tokens": 1000 + 20000,
        "cache_write_5m_tokens": 0,
        "cache_write_1h_tokens": 21000,
        "output_tokens": 300 + 100 + 200 + 200,
    }
    assert tokens["total"]["uncached_input_tokens"] == 35 + 20000 + 10000 + 10000
    assert tokens["total"]["output_tokens"] == 800 + 500 + 200 + 200


def test_costs_are_the_usage_at_the_configured_prices(tmp_path):
    data = comparison(tmp_path)

    # model-a per million: input 2, 5-minute write 2.5, 1-hour write 4, read 0.1, output 10;
    # model-h: 0.1, 0.125, 0.2, 0.01, 0.5; a search 10 per 1,000. Pipeline per million:
    # embedding 0.02, rerank 0.05; an evidence search of 100 + 1,000 tokens is 0.000052.
    web = arm(data, "web")["cost_usd"]
    agent = (0.01102 + 0.00225) + 0.08101 + 2 * (0.00502 + 0.0011)
    assert web["agent"] == pytest.approx(agent)
    assert web["web_search"] == pytest.approx(0.04)
    assert web["pipeline"] == 0.0
    assert web["total"] == pytest.approx(agent + 0.04)
    assert web["per_answered_question"] == pytest.approx((agent + 0.04) / 4)

    warm = arm(data, "sec-rag-warm")["cost_usd"]
    assert warm["agent"] == pytest.approx(2 * 0.016 + 2 * 0.014)
    assert warm["web_search"] == 0.0
    assert warm["pipeline"] == pytest.approx(4 * 0.000052)
    assert warm["total"] == pytest.approx(0.060208)
    assert warm["per_session"] == pytest.approx(0.015052)
    assert case_of(arm(data, "sec-rag-warm"), "A2")["cost_usd"]["total"] == pytest.approx(
        0.014104 + 0.014
    )


def test_the_indexing_of_a_warm_index_is_the_runs_cost_and_not_a_sessions(tmp_path):
    data = comparison(tmp_path)

    # Two jobs of 50,000 embedding tokens at 0.02 per million.
    assert arm(data, "sec-rag-warm")["setup"] == {"index_jobs": 2, "pipeline_usd": 0.002}
    assert arm(data, "sec-rag-cold")["setup"] == {"index_jobs": 0, "pipeline_usd": 0.0}
    assert arm(data, "web")["setup"] is None
    # Cold: the agent's own indexing (one job) is in its session.
    first = case_of(arm(data, "sec-rag-cold"), "A1")
    assert first["sessions"] == 2


def test_a_cost_whose_usage_was_not_reported_is_unknown_and_says_why(tmp_path):
    cold = arm(comparison(tmp_path), "sec-rag-cold")

    # A1/2: an evidence search reported no embedding tokens.
    assert cold["cost_usd"]["agent"] == pytest.approx(0.0395 + 0.016)
    assert cold["cost_usd"]["pipeline"] is None
    assert cold["cost_usd"]["total"] is None
    assert cold["cost_usd"]["per_answered_question"] is None
    assert cold["unknown_costs"] == [
        "a stage event reported no tokens, or its model has no price"
    ]


def test_a_model_without_a_price_or_a_session_without_usage_per_model_has_no_agent_cost(
    tmp_path,
):
    settings, runs = recorded_runs(tmp_path)
    unpriced = settings.prices.model_copy(
        update={"models": {"model-a": settings.prices.models["model-a"]}}
    )

    web = arm(compare_runs(runs, unpriced, PIPELINE_PRICES), "web")

    assert web["cost_usd"]["agent"] is None and web["cost_usd"]["total"] is None
    assert web["unknown_costs"] == ["the model model-h has no price"]
    assert case_of(web, "A1")["cost_usd"]["agent"] is None


def test_unapproved_cases_are_not_counted_and_are_listed(tmp_path):
    data = comparison(tmp_path)

    assert {(item["arm"], item["case_id"]) for item in data["excluded_cases"]} == {
        ("sec-rag-warm", "A3"),
        ("web", "A3"),
        ("sec-rag-cold", "A3"),
    }
    assert "A3" not in [case["case_id"] for case in arm(data, "sec-rag-warm")["cases"]]


def test_two_runs_of_the_same_arm_are_not_mixed(tmp_path):
    settings, (warm, _) = recorded_runs(tmp_path)

    with pytest.raises(ComparisonError, match="the arm sec-rag-warm is in two runs"):
        compare_runs([warm, warm], settings.prices, PIPELINE_PRICES)


def test_the_prices_are_named_with_their_date(tmp_path):
    prices = comparison(tmp_path)["prices"]

    assert prices["agent"]["read_on"] == "2026-12-09"
    assert prices["pipeline"] == {"read_on": "2026-12-09", "models": ["openai/emb-s", "voyage/rr"]}
    assert prices["cost_basis"] == "api_equivalent"


def test_the_comparison_is_written_beside_the_first_runs_report(tmp_path):
    settings, runs = recorded_runs(tmp_path)

    directory = write_comparison(runs, settings.prices, PIPELINE_PRICES)

    assert directory == runs[0].directory
    data = json.loads((directory / "comparison.json").read_text(encoding="utf-8"))
    assert data == compare_runs(runs, settings.prices, PIPELINE_PRICES)
    text = (directory / "comparison.md").read_text(encoding="utf-8")
    assert "| sec-rag-warm | 4 | 3 | 0.75 | 0 | 35 / 57 |" in text
    assert "| web | 4 | 3 | 0.75 | 1 | 30 / 43.5 |" in text
    assert "| web | sourced | uncalibrated | 3 | 1 |" in text
    assert "| web | all | sourced | 2 | 0.5 |" in text
    assert "| web | A1 | sourced | 1 | 0.5 |" in text
    assert "| sec-rag-cold | first session per filing | 1 | 90 / 90 | 1 | 0.0395 | 0 | 0.001052 |" in text
    assert "| sec-rag-cold | later sessions | 1 | 30 / 30 | 0 | 0.016 | 0 | n/a |" in text
    assert f"`{WEB}/A2/1` of run `{WARM}`: verified on 2026-12-11" in text
    assert "- sec-rag-warm: 2 index jobs, pipeline 0.002 USD" in text


def test_compare_rebuilds_the_same_comparison_from_the_stored_runs(tmp_path):
    settings, runs = recorded_runs(tmp_path)
    directory = write_comparison(runs, settings.prices, PIPELINE_PRICES)
    written = {name: (directory / name).read_bytes() for name in ("comparison.json",
                                                                  "comparison.md")}

    reloaded = [load_run(settings.report_root, run_id) for run_id in (WARM, COLD)]
    write_comparison(reloaded, settings.prices, PIPELINE_PRICES)

    assert {name: (directory / name).read_bytes() for name in written} == written


# --------------------------------------------------------------------------- a cold index

F1, F2, F3 = ACCESSION, OTHER_ACCESSION, "0000000001-25-000003"


def test_a_cold_index_reports_the_first_session_of_each_filing_apart(tmp_path):
    settings, runs = recorded_runs(tmp_path)
    cold = arm(compare_runs(runs, settings.prices, PIPELINE_PRICES), "sec-rag-cold")

    # A1/1 started first and indexed the filing; A1/2 found it indexed.
    assert cold["cold_sessions"]["first_per_filing"] == {
        "sessions": 1,
        "session_keys": [f"{SEC_RAG}/A1/1"],
        "wall_time_seconds": {"p50": 90.0, "p95": 90.0},
        "index_jobs": 1,
        # Agent 0.0395; pipeline: the job's 50,000 embedding tokens 0.001 + a search 0.000052.
        "cost_usd": {"agent": 0.0395, "web_search": 0.0, "pipeline": 0.001052,
                     "total": 0.040552, "per_session": 0.040552},
        "unknown_costs": [],
    }
    later = cold["cold_sessions"]["later"]
    assert (later["session_keys"], later["index_jobs"]) == ([f"{SEC_RAG}/A1/2"], 0)
    assert later["cost_usd"] == {"agent": 0.016, "web_search": 0.0, "pipeline": None,
                                 "total": None, "per_session": None}
    # The arm's own figures still hold every cold session.
    assert cold["sessions"] == 2
    # Warm and web arms have no cold sessions.
    data = compare_runs(runs, settings.prices, PIPELINE_PRICES)
    assert arm(data, "sec-rag-warm")["cold_sessions"] is None
    assert arm(data, "web")["cold_sessions"] is None


def cold_run_of_three_filings(tmp_path):
    """A cold run whose sessions started in another order than their case ids: A3 (not
    approved, F2) at 0 s, A5 (F3) at 50 s, A4 (F2) at 100 s, A1 (F1 and F3) at 150 s and its
    second run at 400 s."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    plan = make_plan(
        tmp_path,
        answers=[
            answer_case(id="A1", filings=[filing(), filing(accession=F3, period="FY2024")]),
            answer_case(id="A3", filings=[filing(accession=F2)], facts=[fact(accession=F2)]),
            answer_case(id="A4", filings=[filing(accession=F2)], facts=[fact(accession=F2)]),
            answer_case(id="A5", filings=[filing(accession=F3)], facts=[fact(accession=F3)]),
        ],
        unapproved=("A3",),
        agents=(SEC_RAG,),
        runs=2,
    )
    cold = StoredRun(replace(plan, profile=replace(plan.profile, index="cold")), COLD)
    first = (usage(uncached=1000, output=1000),)  # 0.002 + 0.01
    later = (usage(uncached=1000),)  # 0.002
    cold.sec_rag("A3", 1, wall=60, started_after=0, models=first,
                 events=[index_job(), evidence_search()])
    cold.sec_rag("A5", 1, wall=70, started_after=50, models=first,
                 events=[index_job(), evidence_search()])
    cold.sec_rag("A4", 1, wall=20, started_after=100, models=later, events=[evidence_search()])
    cold.sec_rag("A1", 1, wall=90, started_after=150, models=first,
                 events=[index_job(), evidence_search()])
    cold.sec_rag("A1", 2, wall=30, started_after=400, models=later, events=[evidence_search()])
    cold.write()
    return plan.settings, [load_run(plan.settings.report_root, COLD)]


def test_the_first_session_of_a_filing_is_the_earliest_to_start_approved_or_not(tmp_path):
    settings, runs = cold_run_of_three_filings(tmp_path)

    split = arm(compare_runs(runs, settings.prices, PIPELINE_PRICES), "sec-rag-cold")[
        "cold_sessions"
    ]

    # A3 (not approved) was first for F2, so A4 found F2 indexed; A5 was first for F3 though
    # its id comes after A1's; A1/1 was first for F1; A1/2 found both indexed.
    first, later = split["first_per_filing"], split["later"]
    assert first["session_keys"] == [f"{SEC_RAG}/A1/1", f"{SEC_RAG}/A5/1"]
    assert later["session_keys"] == [f"{SEC_RAG}/A1/2", f"{SEC_RAG}/A4/1"]
    # Wall time 90 and 70 s; 30 and 20 s.
    assert first["wall_time_seconds"] == {"p50": 80.0, "p95": 89.0}
    assert later["wall_time_seconds"] == {"p50": 25.0, "p95": 29.5}
    assert (first["index_jobs"], later["index_jobs"]) == (2, 0)
    # Agent 2 x 0.012; pipeline 2 x (job 0.001 + search 0.000052).
    assert first["cost_usd"] == {"agent": 0.024, "web_search": 0.0, "pipeline": 0.002104,
                                 "total": 0.026104, "per_session": 0.013052}
    # Agent 2 x 0.002; pipeline 2 x 0.000052.
    assert later["cost_usd"] == {"agent": 0.004, "web_search": 0.0, "pipeline": 0.000104,
                                 "total": 0.004104, "per_session": 0.002052}


def test_a_cold_run_whose_report_names_no_filings_has_no_split(tmp_path):
    settings, runs = cold_run_of_three_filings(tmp_path)
    report = json.loads(json.dumps(runs[0].report))
    for configuration in report["configurations"]:
        for case in configuration["cases"]:
            del case["filings"]
    older = replace(runs[0], report=report)

    data = compare_runs([older], settings.prices, PIPELINE_PRICES)

    assert arm(data, "sec-rag-cold")["cold_sessions"] == {"first_per_filing": None, "later": None}
    assert "not known, the run's report names no filings" in write_and_read_markdown(
        [older], settings
    )


def write_and_read_markdown(runs, settings):
    directory = write_comparison(runs, settings.prices, PIPELINE_PRICES)
    return (directory / "comparison.md").read_text(encoding="utf-8")


def test_a_run_without_a_report_cannot_be_compared(tmp_path):
    settings, _ = recorded_runs(tmp_path)

    with pytest.raises(ComparisonError, match="no report"):
        load_run(settings.report_root, "no-such-run")


def test_the_stage_events_of_a_run_are_read_back_as_written(tmp_path):
    windows = {"claude-small/A1/1": EventWindow((evidence_search(),), True)}
    recorded = RunStageEvents(MODELS, EventWindow((index_job(),), False), windows)
    (tmp_path / STAGE_EVENTS_FILE).write_text(
        json.dumps(stage_events_document(recorded)), encoding="utf-8"
    )

    assert read_stage_events(tmp_path) == recorded
    assert read_stage_events(tmp_path / "elsewhere") is None
