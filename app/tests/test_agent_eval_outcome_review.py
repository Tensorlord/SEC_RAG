"""The user's verdict on an answer that waits for review.

A run of the web arm on an abstention case, answered with a sourced value, leaves a session that
is ``needs_review``; ``review-outcomes`` shows it and records the verdict.
"""

from __future__ import annotations

import datetime
import json

import pytest

from sec_rag.agent_eval.__main__ import main
from sec_rag.agent_eval.outcome_review import (
    REVIEWS_FILE,
    OutcomeReview,
    OutcomeReviewError,
    pending_sessions,
    read_outcome_reviews,
    record_outcome_reviews,
)
from tests.agent_eval_sessions import message, tool
from tests.test_agent_eval_runner import (
    Harness,
    abstention_answer,
    variables_of_a_windows_harness,  # noqa: F401  (an autouse fixture of the run's tests)
)

KEY = "claude-web/A2/1"
VALUE = "Revenue was 5 billion, according to the press release on example.com."
TODAY = datetime.date(2026, 12, 9)


@pytest.fixture
def harness(tmp_path):
    return Harness(tmp_path)


@pytest.fixture
def waiting_run(harness):
    """The directory of a run with one session that waits for a verdict, and the command line
    that reads its configuration and cases."""
    harness.calibrate("abstention", "sourced", "answer_language")
    harness.judge.refuse = {"abstention"}
    harness.agent.scripts["A2"] = [
        (tool("web_search", "WebSearch", input={"query": "acme revenue"}), message(VALUE))
    ]
    plan = harness.plan(answers=[abstention_answer()], agents=("claude-web",), runs=1)
    written = harness.run(plan)
    return written.directory, CommandLine(harness.root)


class CommandLine:
    """The command line over the configuration and the cases that the run was planned from."""

    def __init__(self, root):
        self.root = root

    def main(self, *arguments):
        return main(
            list(arguments),
            settings_path=self.root / "agent_eval.json",
            cases_directory=self.root / "cases",
        )


def review(command_line, run_directory, *arguments):
    return command_line.main("review-outcomes", run_directory.name, *arguments)


def test_the_sessions_that_wait_are_found_in_the_report_of_the_run(waiting_run):
    directory, _ = waiting_run

    (waiting,) = pending_sessions(directory)

    assert (waiting.key, waiting.agent, waiting.case_id, waiting.run_index) == (
        KEY, "claude-web", "A2", 1,
    )
    assert waiting.check_id == "abstention"
    assert waiting.trace_file == "traces/claude-web/A2/run-1.json"


def test_review_outcomes_writes_what_the_user_needs_to_judge_the_answer(waiting_run, capsys):
    directory, command_line = waiting_run

    assert review(command_line, directory) == 0

    output = capsys.readouterr().out
    assert f"{KEY}: no verdict yet" in output
    document = (directory / "outcome-review.md").read_text(encoding="utf-8")
    assert f"## {KEY}" in document
    assert VALUE in document
    assert "WebSearch" in document and "acme revenue" in document
    assert not (directory / REVIEWS_FILE).exists()


@pytest.mark.parametrize(
    ("option", "verdict"), [("--verified", "verified"), ("--rejected", "rejected")]
)
def test_a_verdict_is_recorded_with_its_date_for_that_session(waiting_run, capsys, option, verdict):
    directory, command_line = waiting_run

    assert review(command_line, directory, option, KEY) == 0

    recorded = read_outcome_reviews(directory)
    assert recorded == {KEY: OutcomeReview(verdict=verdict, date=datetime.date.today())}
    document = json.loads((directory / REVIEWS_FILE).read_text(encoding="utf-8"))
    assert document["version"] == 1 and document["reviews"][KEY]["verdict"] == verdict
    assert f"{KEY} {verdict}" in capsys.readouterr().out


def test_the_review_document_shows_a_recorded_verdict(waiting_run):
    directory, command_line = waiting_run
    review(command_line, directory, "--rejected", KEY)

    review(command_line, directory)

    document = (directory / "outcome-review.md").read_text(encoding="utf-8")
    assert f"rejected on {datetime.date.today()}" in document


def test_a_later_verdict_replaces_the_earlier_one(waiting_run):
    directory, _ = waiting_run
    record_outcome_reviews(directory, {KEY: "rejected"}, TODAY)

    record_outcome_reviews(directory, {KEY: "verified"}, datetime.date(2026, 12, 10))

    assert read_outcome_reviews(directory) == {
        KEY: OutcomeReview(verdict="verified", date=datetime.date(2026, 12, 10))
    }


@pytest.mark.parametrize(
    "arguments",
    [
        ("--verified", "claude-web/A2/2"),
        ("--verified", "claude-web/A1/1"),
        ("--verified", KEY, "--rejected", KEY),
        ("--verified", "not a key"),
    ],
    ids=["another-run", "another-case", "named-twice", "not-a-session"],
)
def test_a_verdict_for_a_session_that_does_not_wait_is_refused_and_nothing_is_written(
    waiting_run, capsys, arguments
):
    directory, command_line = waiting_run

    assert review(command_line, directory, *arguments) == 2

    assert "error:" in capsys.readouterr().err
    assert not (directory / REVIEWS_FILE).exists()


def test_a_run_that_does_not_exist_is_refused(waiting_run, capsys):
    _, command_line = waiting_run

    code = command_line.main("review-outcomes", "20200101-000000-aaaaaa")

    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_a_run_with_nothing_to_review_says_so(harness, capsys):
    plan = harness.plan(answers=[abstention_answer()], agents=("claude-web",), runs=1)
    written = harness.run(plan)

    code = review(CommandLine(harness.root), written.directory)

    assert code == 0
    assert "No session of the run waits for a verdict." in capsys.readouterr().out
    assert not (written.directory / "outcome-review.md").exists()


def test_the_verdicts_are_read_back_strictly(waiting_run):
    directory, _ = waiting_run
    (directory / REVIEWS_FILE).write_text(
        json.dumps({"version": 1, "reviews": {KEY: {"verdict": "maybe", "date": "2026-12-09"}}}),
        encoding="utf-8",
    )

    with pytest.raises(OutcomeReviewError, match="outcome-reviews.json"):
        read_outcome_reviews(directory)
