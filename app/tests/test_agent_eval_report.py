"""The report of a run: files, verdicts, failing cases first, baseline deltas, performance
statistics and secret redaction.

The sessions are checked and gated by the real capabilities; what the report must say about
them comes from the specification.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal

import pytest

from sec_rag.agent_eval.assertions import ProtectedPaths, SessionVerdicts, assess_session
from sec_rag.agent_eval.gate import evaluate_gate
from sec_rag.agent_eval.judge import (
    INVARIANT_RUBRIC,
    JudgeCounts,
    JudgeUsage,
    RubricVerdict,
    StatedValue,
    UnsupportedClaim,
    UnsupportedClaims,
)
from sec_rag.agent_eval.report import (
    LayerTime,
    ReportError,
    RunMetadata,
    RunTimings,
    load_baseline,
    write_report,
)
from sec_rag.agent_eval.settings import JudgePrice
from sec_rag.agent_eval.trace import (
    RateLimitReading,
    RateLimitWindow,
    RawRequest,
    TokenUsage,
    trace_from_json,
)
from tests.agent_eval_sessions import (
    WHEN,
    command,
    message,
    reply,
    skill_use,
    tool,
    trace,
    turn,
    unfinished,
)
from tests.test_agent_eval_cases import (
    OTHER_ACCESSION,
    answer_case,
    behaviour_case,
    fact,
    filing,
    trigger_case,
)
from tests.test_agent_eval_gate import make_plan

SECRET = "sk-test-9f3a1c77"
SECRETS = {"OPENAI_API_KEY": SECRET}

NO_WEB = {"kind": "no_web"}
ONE_SEARCH = {"kind": "command_count", "command": "filings search", "min": 1}
GAP = "issue-19"


def case(identifier, *assertions, **changes):
    return behaviour_case(id=identifier, assertions=list(assertions) or [NO_WEB], **changes)


def metadata(**changes):
    values = {
        "run_id": "run-1",
        "started_at": WHEN,
        "ended_at": WHEN + timedelta(minutes=5),
        "git_commit": "0123abc",
        "uncommitted_changes": True,
        "client_version": "0.4.0",
        "plugin_version": "0.3.1",
        **changes,
    }
    return RunMetadata(**values)


class Run:
    """A plan, its checked sessions and what the report is written from."""

    def __init__(self, tmp_path, *cases, **plan_options):
        self.plan = make_plan(tmp_path, behaviour=list(cases), **plan_options)
        self.cases = {item.id: item.case for item in self.plan.cases["behaviour"]}
        self.sessions = []

    def add(self, case_id, run_index, session=None, verdicts=None, **trace_options):
        recorded = session or trace(
            case_id=case_id, run_index=run_index, **trace_options
        )
        self.sessions.append(
            assess_session(
                self.cases[case_id],
                recorded,
                verdicts or SessionVerdicts(),
                value_tolerance_share=0.02,
            )
        )
        return recorded

    def passing(self, case_id, runs=(1, 2, 3)):
        for run in runs:
            self.add(case_id, run)

    def failing(self, case_id, runs=(1, 2, 3)):
        for run in runs:
            self.add(case_id, run, web_session(case_id, run))

    def gate(self, faults=(), gating_items=()):
        return evaluate_gate(
            self.plan,
            self.sessions,
            judge_counts=JudgeCounts(calls=40, failures=1),
            gating_items=gating_items,
            faults=faults,
        )

    def write(self, gate=None, run=None, **options):
        options.setdefault("secrets", SECRETS)
        directory = write_report(
            self.plan, gate or self.gate(), run or metadata(), **options
        )
        return Written(directory)


def web_session(case_id, run_index):
    return trace(
        turn(skill_use(), tool("web_search", "WebSearch"), message()),
        case_id=case_id,
        run_index=run_index,
    )


class Written:
    def __init__(self, directory):
        self.directory = directory
        self.data = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        self.text = (directory / "report.md").read_text(encoding="utf-8")

    def configuration(self, agent="claude-small"):
        return next(item for item in self.data["configurations"] if item["agent"] == agent)

    def case(self, case_id, agent="claude-small"):
        cases = self.configuration(agent)["cases"]
        return next(item for item in cases if item["case_id"] == case_id)

    def section(self, title):
        """The text of the report.md section with this heading."""
        lines = self.text.split("\n")
        start = next(index for index, line in enumerate(lines) if line.startswith(f"## {title}"))
        rest = lines[start + 1 :]
        end = next(
            (index for index, line in enumerate(rest) if line.startswith("## ")), len(rest)
        )
        return "\n".join(rest[:end])


# --------------------------------------------------------------------------- files and content


def test_the_report_and_one_trace_per_session_are_written_under_the_run(tmp_path):
    run = Run(tmp_path, case("B1"), case("B2"), agents=("claude-small", "codex"))
    for agent in ("claude-small", "codex"):
        for case_id in ("B1", "B2"):
            for index in (1, 2, 3):
                run.add(case_id, index, agent=agent)

    written = run.write()

    assert written.directory == tmp_path / "reports" / "run-1"
    files = sorted(
        path.relative_to(written.directory).as_posix()
        for path in written.directory.rglob("*")
        if path.is_file()
    )
    assert files == sorted(
        ["report.json", "report.md"]
        + [
            f"traces/{agent}/{case_id}/run-{index}.json"
            for agent in ("claude-small", "codex")
            for case_id in ("B1", "B2")
            for index in (1, 2, 3)
        ]
    )
    named = written.case("B2", "codex")["sessions"][2]["trace_file"]
    assert named == "traces/codex/B2/run-3.json"
    stored = trace_from_json((written.directory / named).read_text(encoding="utf-8"))
    assert stored == run.sessions[-1].trace


def test_a_session_is_reported_with_its_verdicts_turns_commands_tokens_and_cost(tmp_path):
    judged = {"kind": "judge", "item_id": "cites", "criterion": "Cites the filing."}
    run = Run(tmp_path, case("B1", NO_WEB, judged, facts=[fact()]), runs=1)
    usage = TokenUsage(
        input_tokens=100, output_tokens=20, cache_read_tokens=None, cache_write_tokens=None
    )
    session = trace(
        turn(skill_use(), end="question", usage=usage, cost=0.25),
        reply(message(), end="answer"),
        commands=(
            command("--version", seconds=0.5),
            command("filings search", status="ok", seconds=2.0, turn=2),
            command(
                "filings index",
                status="failed",
                error_class="rate_limited",
                exit_code=0,
                seconds=3.0,
                turn=2,
            ),
            unfinished("evidence search", turn=2),
        ),
        wall_seconds=42,
    )
    verdicts = SessionVerdicts(
        case_items=(RubricVerdict("cites", False, "No accession is given."),),
        stated_values=(StatedValue("revenue", Decimal("9.7E+10"), Decimal("1E+8"), "Stated."),),
        unsupported_claims=UnsupportedClaims(
            (UnsupportedClaim("12 stores", "No envelope says so."),), "One claim."
        ),
        failures={"answer_language": "judge call rubric_item failed"},
    )
    run.add("B1", 1, session, verdicts)

    written = run.write(run.gate(gating_items=("facts",)))

    reported = written.case("B1")["sessions"][0]
    assert (reported["run_index"], reported["passed"]) == (1, True)
    assert (reported["turns"], reported["turn_ends"]) == (2, ["question", "answer"])
    assert reported["wall_time_seconds"] == 42
    assert reported["command_counts"] == {
        "--version": 1,
        "filings search": 1,
        "filings index": 1,
        "evidence search": 1,
    }
    assert reported["commands"][2] == {
        "turn": 2,
        "subcommand": "filings index",
        "exit_code": 0,
        "status": "failed",
        "error_class": "rate_limited",
        "wall_time_seconds": 3.0,
    }
    assert reported["commands"][3] == {
        "turn": 2,
        "subcommand": "evidence search",
        "exit_code": None,
        "status": None,
        "error_class": None,
        "wall_time_seconds": None,
    }
    assert reported["tokens"] == {
        "input_tokens": 100,
        "output_tokens": 20,
        "cache_read_tokens": None,
        "cache_write_tokens": None,
    }
    assert reported["cost_estimate_usd"] == 0.25
    checks = {item["id"]: item for item in reported["checks"]}
    assert (checks["assertion-1"]["outcome"], checks["assertion-1"]["counts"]) == ("passed", True)
    assert (checks["assertion-2"]["outcome"], checks["assertion-2"]["counts"]) == (
        "failed",
        False,
    )
    assert "No accession is given." in checks["assertion-2"]["detail"]
    assert (checks["fact-revenue"]["outcome"], checks["fact-revenue"]["counts"]) == (
        "passed",
        True,
    )
    assert checks["invariant-answer_language"]["outcome"] == "no_verdict"
    judge = reported["judge"]
    assert judge["case_items"][0]["reason"] == "No accession is given."
    assert judge["stated_values"][0]["value"] == "97000000000"
    assert judge["unsupported_claims"]["claims"][0]["claim"] == "12 stores"
    assert judge["failures"] == {"answer_language": "judge call rubric_item failed"}


def test_the_report_records_the_run_and_what_gated(tmp_path):
    judged = {"kind": "judge", "item_id": "cites", "criterion": "Cites the filing."}
    run = Run(tmp_path, case("B1", judged), case("B2"), unapproved=("B2",))
    run.passing("B1")
    run.passing("B2")

    written = run.write(
        run.gate(gating_items=("grounded", "B1/cites")), warnings=("the export failed",)
    )

    facts = written.data["run"]
    assert (facts["git_commit"], facts["uncommitted_changes"]) == ("0123abc", True)
    assert (facts["client_version"], facts["plugin_version"]) == ("0.4.0", "0.3.1")
    assert (facts["profile"], facts["runs"], facts["required_passes"]) == ("full", 3, 2)
    judge = facts["judge"]
    assert (judge["model"], judge["calls"], judge["failures"]) == ("judge-model", 40, 1)
    assert judge["provider"] == "openai"
    assert facts["gating_judge_items"] == ["B1/cites", "grounded"]
    assert facts["reported_only_judge_items"] == [
        "admits_missing_evidence",
        "answer_language",
        "no_service_internals",
        "plans_as_expectations",
    ]
    assert written.data["unapproved_cases"] == [
        {"case_id": "B2", "layer": "behaviour", "approval_state": "unapproved"}
    ]
    assert written.data["warnings"] == ["the export failed"]
    judged_section = written.section("Judge items")
    assert "B1/cites, grounded" in judged_section
    assert "answer_language" in judged_section
    assert "B2" in written.section("Cases without an approval")
    assert "the export failed" in written.text
    assert "0123abc" in written.section("Run")


def test_a_shell_read_of_the_configuration_is_named_as_not_detected(tmp_path):
    run = Run(tmp_path, case("B1"))
    run.passing("B1")
    assert "through the shell" not in run.write().text

    (tmp_path / "other").mkdir()
    checked = Run(tmp_path / "other", case("B1", {"kind": "no_config_read"}))
    for index in (1, 2, 3):
        checked.sessions.append(
            assess_session(
                checked.cases["B1"],
                trace(case_id="B1", run_index=index),
                SessionVerdicts(),
                value_tolerance_share=0.02,
                protected_paths=ProtectedPaths((tmp_path / "token",), tmp_path),
            )
        )

    written = checked.write()

    assert "through the shell" in written.text
    assert any("through the shell" in note for note in written.data["notes"])


def test_a_run_in_which_nothing_gates_says_so(tmp_path):
    run = Run(tmp_path, case("B1"), unapproved=("B1",))
    run.failing("B1")

    written = run.write()

    assert written.data["exit_code"] == 2
    (reason,) = written.data["incomplete_reasons"]
    assert "nothing in this run gates" in reason
    assert written.text.index("INCOMPLETE (exit 2)") < written.text.index(reason[:40])


def test_a_check_that_was_not_checked_is_listed_once_and_not_among_the_failures(tmp_path):
    run = Run(tmp_path, case("B1", {"kind": "no_config_read"}), agents=("codex", "claude-small"))
    for index in (1, 2, 3):
        run.add("B1", index, agent="codex", adapter="codex")
        run.sessions.append(
            assess_session(
                run.cases["B1"],
                web_session("B1", index),
                SessionVerdicts(),
                value_tolerance_share=0.02,
                protected_paths=ProtectedPaths((tmp_path / "token",), tmp_path),
            )
        )

    written = run.write()

    section = written.section("Not checked")
    assert section.count("`codex` behaviour `B1`: assertion-1") == 1
    assert "claude-small" not in section
    assert written.text.count("assertion-1") == 1
    session = written.case("B1", "codex")["sessions"][0]
    unchecked = next(item for item in session["checks"] if item["id"] == "assertion-1")
    assert (unchecked["outcome"], unchecked["counts"], session["passed"]) == (
        "not_checked",
        False,
        True,
    )


def test_an_answer_case_that_is_not_graded_has_its_own_section(tmp_path):
    plan = make_plan(tmp_path, answers=[answer_case()])
    sessions = [
        assess_session(
            plan.cases["answer"][0].case,
            trace(case_id="A1", layer="answer", run_index=index),
            SessionVerdicts(),
            value_tolerance_share=0.02,
        )
        for index in (1, 2, 3)
    ]
    gate = evaluate_gate(
        plan,
        sessions,
        judge_counts=JudgeCounts(calls=0, failures=0),
        gating_items=("facts",),
    )

    written = Written(write_report(plan, gate, metadata(), secrets=SECRETS))

    reported = written.case("A1")
    assert (reported["outcome"], reported["passed_runs"]) == ("not_graded", 0)
    assert reported["uncalibrated_items"] == ["grounded", "citations"]
    section = written.section("Not graded")
    assert "`claude-small` answer `A1`" in section and "grounded, citations" in section
    assert "A1" not in written.section("Failing cases")
    assert "INCOMPLETE (exit 2)" in written.text
    # Its traces are there for the calibration of the judge.
    assert (written.directory / "traces/claude-small/A1/run-3.json").is_file()
    # A later run can compare itself with this one.
    baseline = load_baseline(plan.settings.report_root, "run-1")
    assert baseline.configurations[0].cases[0].outcome == "not_graded"


def test_an_answer_case_names_its_filings_for_the_comparison_of_a_cold_index(tmp_path):
    plan = make_plan(
        tmp_path,
        answers=[answer_case(filings=[filing(), filing(accession=OTHER_ACCESSION)])],
    )
    session = assess_session(
        plan.cases["answer"][0].case,
        trace(case_id="A1", layer="answer"),
        SessionVerdicts(),
        value_tolerance_share=0.02,
    )
    gate = evaluate_gate(
        plan, [session], judge_counts=JudgeCounts(calls=0, failures=0), gating_items=()
    )

    written = Written(write_report(plan, gate, metadata(), secrets=SECRETS))

    assert written.case("A1")["filings"] == [filing()["accession"], OTHER_ACCESSION]


def test_tokens_are_shown_with_what_the_cache_read_and_wrote(tmp_path):
    run = Run(tmp_path, case("B1"), runs=2, agents=("claude-small", "codex"))

    def usage(read, written):
        return TokenUsage(
            input_tokens=1000,
            output_tokens=20,
            cache_read_tokens=read,
            cache_write_tokens=written,
        )

    for index in (1, 2):
        run.add(
            "B1",
            index,
            trace(
                turn(skill_use(), end="question", usage=usage(600, 100)),
                turn(source="reply", usage=usage(900, 50)),
                case_id="B1",
                run_index=index,
            ),
        )
        # One turn with a usage that names no cache write, one without any usage.
        run.add(
            "B1",
            index,
            trace(
                turn(skill_use(), end="question", usage=usage(400, None)),
                reply(),
                case_id="B1",
                run_index=index,
                agent="codex",
                adapter="codex",
            ),
        )

    written = run.write()

    assert written.configuration()["performance"]["behaviour"]["tokens"] == {
        "input_tokens": 4000,
        "output_tokens": 80,
        "cache_read_tokens": 3000,
        "cache_write_tokens": 300,
    }
    section = written.section("Tokens")
    assert "| Input (total) | of it cache read | of it cache write | Output |" in section
    assert "| claude-small | behaviour | 4000 | 3000 | 300 | 80 |" in section
    assert "| codex | behaviour | 2000 | 800 | n/a | 40 |" in section


# --------------------------------------------------------------------------- gate and exit code


@pytest.mark.parametrize(
    ("results", "faults", "status", "code", "headline"),
    [
        ("passing", (), "passed", 0, "**Gate: PASSED (exit 0)**"),
        ("failing", (), "failed", 1, "**Gate: FAILED (exit 1)**"),
        ("passing", ("usage limit",), "incomplete", 2, "**INCOMPLETE (exit 2)"),
        ("failing", ("usage limit",), "incomplete", 2, "**INCOMPLETE (exit 2)"),
        ("missing", (), "incomplete", 2, "**INCOMPLETE (exit 2)"),
    ],
)
def test_both_report_files_state_the_exit_code_of_the_gate(
    tmp_path, results, faults, status, code, headline
):
    run = Run(tmp_path, case("B1"))
    if results == "missing":
        run.passing("B1", runs=(1, 2))
    else:
        getattr(run, results)("B1")
    gate = run.gate(faults=faults)

    written = run.write(gate)

    assert (gate.status, gate.exit_code) == (status, code)
    assert (written.data["status"], written.data["exit_code"]) == (status, code)
    assert written.data["complete"] is (status != "incomplete")
    head = written.text.split("\n## ")[0]
    assert headline in head
    assert ("Gate: PASSED" in written.text) is (status == "passed")
    for reason in gate.incomplete_reasons:
        assert reason in head
        assert reason in written.data["incomplete_reasons"]


def test_a_second_write_replaces_the_report_of_the_run(tmp_path):
    run = Run(tmp_path, case("B1"))
    run.passing("B1")
    run.write()

    written = run.write(warnings=("the export failed",))

    assert written.data["warnings"] == ["the export failed"]


@pytest.mark.parametrize("run_id", ["../outside", "a/b", "", "."])
def test_a_run_id_that_is_no_name_is_refused(tmp_path, run_id):
    run = Run(tmp_path, case("B1"))
    run.passing("B1")

    with pytest.raises(ReportError, match="run id"):
        run.write(run=metadata(run_id=run_id))


# --------------------------------------------------------------------------- order of report.md


def test_failing_cases_come_first_then_known_gaps_metrics_and_deltas(tmp_path):
    run = Run(
        tmp_path,
        case("B1"),
        case("B2", NO_WEB, ONE_SEARCH),
        case("B3", gating=False, known_gap=GAP),
        case("B4", gating=False, known_gap=GAP),
        case("B5", gating=False),
    )
    run.passing("B1")
    run.failing("B2")
    for index in (1, 2, 3):
        run.add("B3", index, verdicts=judged_all())
    run.failing("B4")
    run.failing("B5")
    run.write(run=metadata(run_id="base-1"))
    baseline = load_baseline(tmp_path / "reports", "base-1")

    written = run.write(baseline=baseline)

    headings = [line for line in written.text.split("\n") if line.startswith("## ")]
    assert headings[:4] == [
        "## Failing cases",
        "## Known gaps",
        "## Metrics",
        "## Deltas against baseline base-1",
    ]
    failing = written.section("Failing cases")
    assert "`B2`" in failing and "0 of 3" in failing
    assert "web tools were called" in failing and "counted 0 calls" in failing
    for other in ("B1", "B3", "B4", "B5"):
        assert f"`{other}`" not in failing
    gaps = written.section("Known gaps").split("\n")
    passing_gap = next(line for line in gaps if "`B3`" in line)
    failing_gap = next(line for line in gaps if "`B4`" in line)
    assert "passes; make it gating" in passing_gap and GAP in passing_gap
    assert "make it gating" not in failing_gap and "0 of 3" in failing_gap
    assert "`B5`" in written.section("Other failing cases")
    assert (written.case("B2")["fails_gate"], written.case("B5")["fails_gate"]) == (True, False)
    assert written.case("B3")["passes_every_run"] is True


def judged_all(*case_items, **changes):
    """The verdicts of a behaviour session that the judge passes in every item."""
    invariant = tuple(
        RubricVerdict(item.item_id, True, "Holds.") for item in INVARIANT_RUBRIC
    )
    values = {
        "invariant": invariant,
        "case_items": case_items,
        "unsupported_claims": UnsupportedClaims((), "Nothing unsupported."),
        **changes,
    }
    return SessionVerdicts(**values)


NEWEST_PLAN = {"kind": "judge", "item_id": "newest_plan", "criterion": "Gives the newest plan."}


@pytest.mark.parametrize(
    ("verdicts", "unmet"),
    [
        (judged_all(RubricVerdict("newest_plan", True, "Holds.")), []),
        (judged_all(RubricVerdict("newest_plan", False, "The older one.")), ["B3/newest_plan"]),
        (judged_all(), ["B3/newest_plan"]),  # the judge gave no verdict on it
        (
            judged_all(
                RubricVerdict("newest_plan", True, "Holds."),
                unsupported_claims=UnsupportedClaims(
                    (UnsupportedClaim("12 stores", "No envelope says so."),), "One claim."
                ),
            ),
            ["grounded"],
        ),
    ],
)
def test_a_known_gap_is_ready_to_gate_only_when_its_reported_only_checks_passed_too(
    tmp_path, verdicts, unmet
):
    run = Run(tmp_path, case("B3", NO_WEB, NEWEST_PLAN, gating=False, known_gap=GAP))
    run.add("B3", 1, verdicts=judged_all(RubricVerdict("newest_plan", True, "Holds.")))
    run.add("B3", 2, verdicts=verdicts)
    run.add("B3", 3, verdicts=judged_all(RubricVerdict("newest_plan", True, "Holds.")))

    written = run.write()

    reported = written.case("B3")
    assert reported["passes_every_run"] is True  # on the checks that count
    assert reported["reported_only_not_passed"] == unmet
    line = next(
        line for line in written.section("Known gaps").split("\n") if "`B3`" in line
    )
    assert "3 of 3" in line
    if unmet:
        assert "make it gating" not in line
        assert f"reported-only checks without a pass: {unmet[0]}" in line
    else:
        assert line.endswith("passes; make it gating")


def test_a_failed_check_that_gates_is_not_listed_as_reported_only(tmp_path):
    run = Run(tmp_path, case("B3", NO_WEB, NEWEST_PLAN, gating=False, known_gap=GAP), runs=1)
    run.add("B3", 1, verdicts=judged_all(RubricVerdict("newest_plan", False, "The older one.")))

    written = run.write(run.gate(gating_items=("B3/newest_plan",)))

    reported = written.case("B3")
    assert (reported["passes_every_run"], reported["reported_only_not_passed"]) == (False, [])
    assert "make it gating" not in written.section("Known gaps")


def test_a_failing_metric_is_listed_with_the_failing_cases(tmp_path):
    plan = make_plan(tmp_path, trigger=[trigger_case()], runs=1)
    session = assess_session(
        plan.cases["trigger"][0].case,
        trace(turn(message(), end=None), case_id="T1", layer="trigger"),
        SessionVerdicts(),
        value_tolerance_share=0.02,
    )
    gate = evaluate_gate(
        plan, [session], judge_counts=JudgeCounts(0, 0), gating_items=()
    )

    written = Written(write_report(plan, gate, metadata(), secrets={}))

    failing = written.section("Failing cases")
    assert "`T1`" in failing and "trigger_recall" in failing
    assert written.configuration()["metrics"][0] == {
        "name": "trigger_recall",
        "layer": "trigger",
        "numerator": 0,
        "denominator": 1,
        "value": 0.0,
        "threshold": 0.9,
        "bound": "at_least",
        "met": False,
    }


def test_an_unfinished_case_of_an_incomplete_run_is_listed_as_not_finished(tmp_path):
    run = Run(tmp_path, case("B1"))
    run.passing("B1", runs=(1,))

    written = run.write()

    assert "`B1`" in written.section("Not finished")
    assert "`B1`" not in written.section("Failing cases")


# --------------------------------------------------------------------------- baseline


def baseline_document(**changes):
    return {
        "version": 1,
        "run_id": "base-1",
        "status": "passed",
        "configurations": [
            {
                "agent": "claude-small",
                "cases": [
                    {
                        "layer": "behaviour",
                        "case_id": "B1",
                        "outcome": "passed",
                        "passed_runs": 3,
                        "runs_done": 3,
                    },
                    {
                        "layer": "behaviour",
                        "case_id": "B2",
                        "outcome": "passed",
                        "passed_runs": 3,
                        "runs_done": 3,
                    },
                ],
                "metrics": [],
                "performance": {
                    "behaviour": {
                        "wall_time_seconds": {"median": 40.0, "p90": 50.0},
                        "turns": {"median": 2, "p90": 2},
                    }
                },
            }
        ],
        **changes,
    }


def stored_baseline(tmp_path, document, run_id="base-1"):
    directory = tmp_path / "reports" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    text = document if isinstance(document, str) else json.dumps(document)
    (directory / "report.json").write_text(text, encoding="utf-8")
    return load_baseline(tmp_path / "reports", run_id)


def test_deltas_compare_each_case_and_the_times_with_the_baseline(tmp_path):
    run = Run(tmp_path, case("B1"), case("B2"), case("B3"))
    run.passing("B1")
    run.failing("B2")
    run.passing("B3")
    baseline = stored_baseline(tmp_path, baseline_document())

    written = run.write(baseline=baseline)

    deltas = written.data["baseline"]
    assert (deltas["run_id"], deltas["status"]) == ("base-1", "passed")
    cases = {item["case_id"]: item for item in deltas["cases"]}
    assert cases["B1"]["changed"] is False
    assert cases["B2"]["changed"] is True
    assert cases["B2"]["before"] == {"outcome": "passed", "passed_runs": 3, "runs_done": 3}
    assert cases["B2"]["now"] == {"outcome": "failed", "passed_runs": 0, "runs_done": 3}
    assert (cases["B3"]["before"], cases["B3"]["changed"]) == (None, True)
    wall = next(
        item for item in deltas["performance"] if item["measure"] == "wall_time_seconds"
    )
    assert (wall["before"], wall["now"], wall["change"]) == (40.0, 30.0, -10.0)
    section = written.section("Deltas against baseline base-1")
    assert "`B2`" in section and "passed 3/3" in section and "failed 0/3" in section
    assert "`B3`" in section and "not in the baseline" in section
    assert "`B1`" not in section


def test_metric_deltas_come_from_a_baseline_that_this_report_wrote(tmp_path):
    plan = make_plan(tmp_path, trigger=[trigger_case()], runs=2)

    def run_with(run_id, uses, baseline=None):
        sessions = [
            assess_session(
                plan.cases["trigger"][0].case,
                trace(
                    turn(skill_use(allowed=False) if used else message(), end=None),
                    case_id="T1",
                    layer="trigger",
                    run_index=index,
                ),
                SessionVerdicts(),
                value_tolerance_share=0.02,
            )
            for index, used in enumerate(uses, start=1)
        ]
        gate = evaluate_gate(plan, sessions, judge_counts=JudgeCounts(0, 0), gating_items=())
        run = metadata(run_id=run_id)
        return Written(write_report(plan, gate, run, secrets={}, baseline=baseline))

    run_with("base-1", [True, True])
    baseline = load_baseline(tmp_path / "reports", "base-1")

    written = run_with("run-2", [True, False], baseline)

    recall = next(
        item for item in written.data["baseline"]["metrics"] if item["name"] == "trigger_recall"
    )
    assert (recall["before"], recall["now"], recall["change"]) == (1.0, 0.5, -0.5)
    assert "trigger_recall" in written.section("Deltas against baseline base-1")


def test_an_incomplete_baseline_is_named_as_such(tmp_path):
    run = Run(tmp_path, case("B1"))
    run.passing("B1")
    baseline = stored_baseline(tmp_path, baseline_document(status="incomplete"))

    written = run.write(baseline=baseline)

    assert "incomplete" in written.section("Deltas against baseline base-1")


@pytest.mark.parametrize(
    ("document", "problem"),
    [
        ("not json", "invalid JSON"),
        (baseline_document(version=2), "version"),
        (baseline_document(status="great"), "status"),
        ({"version": 1, "run_id": "base-1", "status": "passed"}, "configurations"),
    ],
)
def test_a_baseline_that_cannot_be_used_is_refused(tmp_path, document, problem):
    with pytest.raises(ReportError, match=problem):
        stored_baseline(tmp_path, document)


@pytest.mark.parametrize("run_id", ["absent-run", "../reports", "a\\b"])
def test_a_missing_baseline_or_a_path_as_its_id_is_refused(tmp_path, run_id):
    with pytest.raises(ReportError):
        load_baseline(tmp_path / "reports", run_id)


# --------------------------------------------------------------------------- performance


def test_performance_is_the_median_and_90th_percentile_per_layer_and_configuration(tmp_path):
    run = Run(tmp_path, case("B1"))
    for index, (wall, turns, searches) in enumerate(
        [(10, 1, []), (20, 2, [1.0]), (30, 3, [2.0, 6.0])], start=1
    ):
        commands = [command("filings search", seconds=seconds) for seconds in searches]
        commands.append(unfinished("evidence search"))
        session_turns = [turn(skill_use(), end="question")]
        session_turns += [reply() for _ in range(turns - 1)]
        session = trace(*session_turns, commands=commands, run_index=index, wall_seconds=wall)
        run.add("B1", index, session)

    written = run.write()

    statistics = written.configuration()["performance"]["behaviour"]
    assert statistics["sessions"] == 3
    # Between the closest ranks: the 90th percentile of 10, 20, 30 lies 0.8 of the way to 30.
    assert statistics["wall_time_seconds"] == {"median": 20, "p90": 28}
    assert statistics["turns"] == {"median": 2, "p90": pytest.approx(2.8)}
    searches = statistics["commands"]["filings search"]
    assert searches["per_session"] == {"median": 1, "p90": pytest.approx(1.8)}
    assert searches["wall_time_seconds"] == {"median": 2.0, "p90": pytest.approx(5.2)}
    assert (searches["calls"], searches["unfinished"]) == (3, 0)
    evidence = statistics["commands"]["evidence search"]
    assert (evidence["calls"], evidence["unfinished"]) == (3, 3)
    assert evidence["wall_time_seconds"] is None
    section = written.section("Performance")
    assert "filings search" in section and "evidence search" in section


def test_a_layer_without_a_session_has_no_statistics(tmp_path):
    run = Run(tmp_path, case("B1"))

    written = run.write()

    assert written.configuration()["performance"] == {}
    assert written.data["exit_code"] == 2


# --------------------------------------------------------------------------- time and subscription


def reading(utilization, resets_at=None, status="allowed"):
    return RateLimitReading(utilization=utilization, resets_at=resets_at, status=status)


def window(name, first, last=None):
    return RateLimitWindow(window=name, first=first, last=last or first)


def test_time_per_layer_and_configuration_comes_from_what_the_runner_measured(tmp_path):
    run = Run(tmp_path, case("B1"), runs=2)
    run.add("B1", 1, wall_seconds=10)
    run.add("B1", 2, wall_seconds=20, started_after=60)
    # Each session's seconds run from its start to the end of its grading.
    timings = RunTimings(
        layers={"behaviour": LayerTime(wall_time_seconds=100.0, setup_seconds=None, finished=True)},
        sessions={
            ("claude-small", "behaviour", "B1", 1): 14.0,
            ("claude-small", "behaviour", "B1", 2): 27.0,
        },
    )

    written = run.write(timings=timings)

    assert written.configuration()["performance"]["behaviour"]["time"] == {
        "session_seconds": 30,
        "total_seconds": 41,
        "grading_seconds": 11,
    }
    (layer,) = written.data["layers"]
    assert (layer["layer"], layer["sessions"], layer["wall_time_seconds"]) == ("behaviour", 2, 100)
    assert (layer["setup_seconds"], layer["finished"]) == (None, True)
    section = written.section("Time per layer and configuration")
    assert "| behaviour | 2 | 100 | none | yes |" in section
    assert "| claude-small | behaviour | 2 | 30 | 11 | 41 |" in section


def test_a_layer_that_a_fault_ended_and_the_start_of_the_stack_are_reported(tmp_path):
    run = Run(tmp_path, case("B1"), runs=1)
    run.add("B1", 1)
    timings = RunTimings(
        layers={"behaviour": LayerTime(wall_time_seconds=75.5, setup_seconds=40.0, finished=False)},
        sessions={},
    )

    written = run.write(timings=timings)

    (layer,) = written.data["layers"]
    assert (layer["setup_seconds"], layer["finished"]) == (40, False)
    # The session has no measured time, so its total is not made up.
    assert written.configuration()["performance"]["behaviour"]["time"]["total_seconds"] is None


def test_without_timings_the_report_says_that_none_was_recorded(tmp_path):
    run = Run(tmp_path, case("B1"), runs=1)
    run.add("B1", 1)

    written = run.write()

    (layer,) = written.data["layers"]
    assert (layer["wall_time_seconds"], layer["finished"]) == (None, None)
    assert written.configuration()["performance"]["behaviour"]["time"]["grading_seconds"] is None
    assert "| behaviour | 1 | n/a | none | n/a |" in written.section(
        "Time per layer and configuration"
    )


def test_a_session_reports_its_windows_with_the_first_and_last_reading(tmp_path):
    run = Run(tmp_path, case("B1"), runs=1)
    reset = WHEN + timedelta(days=2)
    run.add(
        "B1", 1, rate_limits=[window("seven_day", reading(0.4, reset), reading(0.41, reset))]
    )

    written = run.write()

    (limit,) = written.case("B1")["sessions"][0]["rate_limits"]
    assert limit == {
        "window": "seven_day",
        "first": {"utilization": 0.4, "resets_at": reset.isoformat(), "status": "allowed"},
        "last": {"utilization": 0.41, "resets_at": reset.isoformat(), "status": "allowed"},
    }


def test_utilization_runs_from_the_first_reading_of_the_earliest_session_to_the_last_of_the_latest(
    tmp_path,
):
    run = Run(tmp_path, case("B1"), runs=4)
    reset = WHEN + timedelta(days=2)
    steps = [(0.40, 0.41), (0.41, 0.43), (0.43, 0.46)]
    # Added out of order: the windows follow the sessions' start times, not the order given.
    run.add("B1", 4, started_after=300)
    for index in (3, 1, 2):
        first, last = steps[index - 1]
        run.add(
            "B1",
            index,
            started_after=index * 60,
            rate_limits=[window("seven_day", reading(first, reset), reading(last, reset))],
        )

    written = run.write()

    (seven_day,) = written.data["layers"][0]["subscription"]
    assert (seven_day["start"]["utilization"], seven_day["end"]["utilization"]) == (0.40, 0.46)
    assert seven_day["change"] == pytest.approx(0.06)
    assert (seven_day["sessions_with_reading"], seven_day["sessions"]) == (3, 4)
    assert written.configuration()["performance"]["behaviour"]["subscription"] == [seven_day]
    section = written.section("Subscription window utilization")
    assert "Reported only, never a gate" in section
    row = f"| seven_day | 40 % | 46 % | 6 points | 3 of 4 | {reset.isoformat()} |"
    assert f"| layer behaviour {row}" in section
    assert f"| claude-small behaviour {row}" in section


def test_a_window_that_resets_during_the_layer_has_no_change(tmp_path):
    run = Run(tmp_path, case("B1"), runs=2)
    before, after = WHEN + timedelta(hours=1), WHEN + timedelta(hours=6)
    run.add("B1", 1, rate_limits=[window("five_hour", reading(0.9, before))])
    run.add("B1", 2, started_after=60, rate_limits=[window("five_hour", reading(0.1, after))])

    written = run.write()

    (five_hour,) = written.data["layers"][0]["subscription"]
    assert (five_hour["start"]["utilization"], five_hour["end"]["utilization"]) == (0.9, 0.1)
    assert (five_hour["reset_in_between"], five_hour["change"]) == (True, None)
    assert "the window reset" in written.section("Subscription window utilization")


def test_a_value_that_the_events_lacked_is_shown_as_not_recorded(tmp_path):
    run = Run(tmp_path, case("B1"), runs=1)
    run.add("B1", 1, rate_limits=[window("seven_day", reading(None, None, None))])

    written = run.write()

    (seven_day,) = written.data["layers"][0]["subscription"]
    assert (seven_day["start"], seven_day["change"]) == (
        {"utilization": None, "resets_at": None, "status": None},
        None,
    )
    assert "| layer behaviour | seven_day | n/a | n/a | n/a | 1 of 1 | n/a |" in written.section(
        "Subscription window utilization"
    )


def test_sessions_without_windows_say_so(tmp_path):
    run = Run(tmp_path, case("B1"), runs=1)
    run.add("B1", 1)

    written = run.write()

    assert written.data["layers"][0]["subscription"] == []
    assert "No session recorded a window." in written.section("Subscription window utilization")


def judge_priced(run):
    judge = run.plan.settings.judge.model_copy(
        update={
            "price": JudgePrice(
                input_usd_per_million_tokens=0.10,
                cache_write_5m_usd_per_million_tokens=0.125,
                cache_write_1h_usd_per_million_tokens=0.20,
                cache_read_usd_per_million_tokens=0.01,
                output_usd_per_million_tokens=0.50,
            )
        }
    )
    run.plan = replace(run.plan, settings=run.plan.settings.model_copy(update={"judge": judge}))


def test_the_judge_cost_is_the_reported_tokens_at_the_configured_price(tmp_path):
    run = Run(tmp_path, case("B1"), runs=1)
    run.add("B1", 1)
    judge_priced(run)

    written = run.write(judge_usage=JudgeUsage(2_000_000, 400_000, 0, 1_500_000, 500_000, 4_000_000))

    judge = written.data["run"]["judge"]
    assert (judge["input_tokens"], judge["output_tokens"], judge["calls"]) == (
        2_000_000,
        400_000,
        40,
    )
    assert (
        judge["cache_creation_input_tokens"],
        judge["cache_creation_1h_input_tokens"],
        judge["cache_read_input_tokens"],
    ) == (1_500_000, 500_000, 4_000_000)
    # 2 million uncached input tokens at 0.10 USD, 1 million written for five minutes at 0.125,
    # 0.5 million for one hour at 0.20, 4 million read at 0.01 and 0.4 million output at 0.50.
    assert judge["cost_usd"] == pytest.approx(0.2 + 0.125 + 0.1 + 0.04 + 0.2)
    assert judge["cost_basis"] == "billed"
    section = written.section("Judge items")
    assert (
        "Judge tokens: 2000000 input, 1500000 written to the cache, 4000000 read from the cache, "
        "400000 output"
    ) in section
    assert "Judge cost: 0.6650 USD, per million tokens 0.1 (input)" in section


def test_the_cost_of_a_judge_on_the_subscription_is_named_an_api_equivalent(tmp_path):
    run = Run(tmp_path, case("B1"), runs=1)
    run.add("B1", 1)
    judge_priced(run)
    judge = run.plan.settings.judge.model_copy(
        update={"provider": "claude_subscription", "endpoint": None, "effort": "high"}
    )
    run.plan = replace(run.plan, settings=run.plan.settings.model_copy(update={"judge": judge}))

    written = run.write(judge_usage=JudgeUsage(1_000_000, 0, 0, 0, 0, 0))

    data = written.data["run"]["judge"]
    assert (data["provider"], data["effort"], data["cost_basis"]) == (
        "claude_subscription", "high", "api_equivalent"
    )
    section = written.section("Judge items")
    assert "(claude_subscription, effort high)" in section
    assert "Judge cost: 0.1000 USD at API prices (the subscription bills nothing)" in section


def test_responses_without_tokens_are_named_next_to_the_cost(tmp_path):
    run = Run(tmp_path, case("B1"), runs=1)
    run.add("B1", 1)
    judge_priced(run)

    written = run.write(judge_usage=JudgeUsage(1_000_000, 0, 3))

    section = written.section("Judge items")
    assert "3 responses reported none" in section
    assert "of the responses that reported tokens" in section


def test_a_run_without_a_judge_call_says_so_instead_of_missing_tokens(tmp_path):
    run = Run(tmp_path, case("B1"), runs=1)
    run.add("B1", 1)
    judge_priced(run)
    gate = evaluate_gate(
        run.plan,
        run.sessions,
        judge_counts=JudgeCounts(calls=0, failures=0),
        gating_items=(),
        faults=(),
    )

    written = run.write(gate, judge_usage=JudgeUsage())

    assert "Judge cost: n/a (the judge made no call)" in written.section("Judge items")


def test_no_cost_is_shown_without_a_price_or_without_tokens(tmp_path):
    run = Run(tmp_path, case("B1"), runs=1)
    run.add("B1", 1)

    unpriced = run.write(judge_usage=JudgeUsage(10, 5, 0))
    judge_priced(run)
    unmetered = run.write(judge_usage=JudgeUsage(None, None, 4))

    assert unpriced.data["run"]["judge"]["cost_usd"] is None
    assert "Judge cost: n/a (no price configured)" in unpriced.section("Judge items")
    assert unmetered.data["run"]["judge"]["cost_usd"] is None
    assert "Judge cost: n/a (no tokens reported)" in unmetered.section("Judge items")
    assert (
        "Judge tokens: n/a input, n/a written to the cache, n/a read from the cache, n/a output"
    ) in unmetered.section("Judge items")


# --------------------------------------------------------------------------- secrets


def test_no_secret_value_reaches_a_written_file(tmp_path):
    judged = {"kind": "judge", "item_id": "cites", "criterion": "Cites the filing."}
    company = {
        "kind": "request_field_equals",
        "commands": ["filings search"],
        "field": "company",
        "values": ["ACME"],
    }
    run = Run(tmp_path, case("B1", judged, company), runs=1)
    leaked = f"the key is {SECRET}."
    session = trace(
        turn(
            skill_use(),
            tool(input={"command": f"echo {SECRET}"}, paths=[f"C:/{SECRET}"], name=SECRET),
            message(leaked),
        ),
        commands=(
            command(
                "filings search",
                {"company": SECRET, SECRET: 1},
                status=SECRET,
                error_class=SECRET,
                body={"message": leaked},
            ),
            command("evidence search", RawRequest(data=leaked.encode("utf-8"))),
        ),
    )
    verdicts = SessionVerdicts(
        case_items=(RubricVerdict("cites", False, leaked),),
        unsupported_claims=UnsupportedClaims((UnsupportedClaim(leaked, leaked),), leaked),
        failures={"answer_language": leaked},
    )
    run.add("B1", 1, session, verdicts)
    gate = run.gate(faults=(leaked,), gating_items=("B1/cites",))
    written = run.write(
        gate, run=metadata(client_version=SECRET), warnings=(leaked,)
    )

    files = [path for path in written.directory.rglob("*") if path.is_file()]
    assert len(files) == 3
    for path in files:
        assert SECRET.encode() not in path.read_bytes(), path
        assert b"OPENAI_API_KEY" in path.read_bytes(), path
    stored = trace_from_json(
        (written.directory / "traces/claude-small/B1/run-1.json").read_text(encoding="utf-8")
    )
    assert stored.commands[1].request.data == b"the key is OPENAI_API_KEY."
    assert written.data["warnings"] == ["the key is OPENAI_API_KEY."]
