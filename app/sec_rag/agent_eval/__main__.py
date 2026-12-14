"""Command line of the agent evaluation: ``python -m sec_rag.agent_eval <command>``.

Exit codes of ``run``: 0 the gate passed, 1 the gate failed, 2 the evaluation could not run,
could not finish or could not decide. A profile with several states of the index runs once per
state; its exit code is the highest of those runs. A comparison profile writes the comparison
of its arms after its runs (``compare`` writes it again, with the user's verdicts recorded since).
An interrupt or a usage limit that stops a run also ends the profile: the runs after it do not
start, and then no comparison is written.
``calibrate-judge`` exits 0 when it stored a measurement of every judge model it was asked for.
Every command exits 2 when it cannot do its work, never 1.
"""

from __future__ import annotations

import argparse
import datetime
import sys
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import get_args

from sec_rag.agent_eval.case_review import record_approvals, write_review
from sec_rag.agent_eval.cases import CASES_DIRECTORY, CaseSet, load_cases
from sec_rag.agent_eval.comparison import write_run_comparison
from sec_rag.agent_eval.judge_agreement import CALIBRATION_SUBDIRECTORY
from sec_rag.agent_eval.judge_calibration import calibrate_judge
from sec_rag.agent_eval.outcome_review import (
    OutcomeReviewError,
    OutcomeVerdict,
    pending_sessions,
    read_outcome_reviews,
    record_outcome_reviews,
    run_directory,
    write_review_document,
)
from sec_rag.agent_eval.runner import RunStopped, run_evaluation
from sec_rag.agent_eval.scripted_service.data import validate_service
from sec_rag.agent_eval.session_plan import RunPlan, plan_runs
from sec_rag.agent_eval.settings import (
    LAYERS,
    SETTINGS_PATH,
    IndexState,
    Settings,
    load_settings,
)
from sec_rag.errors import ConfigurationError
from sec_rag.run_lock import run_lock

CANNOT_RUN = 2
# Under the report root.
REVIEW_DOCUMENT = Path("case-review") / "review.md"

SessionRunner = Callable[[RunPlan], int]
Calibration = Callable[..., int]
Comparison = Callable[[Settings, Sequence[str]], Path]


def main(
    argv: Sequence[str] | None = None,
    *,
    settings_path: Path = SETTINGS_PATH,
    cases_directory: Path = CASES_DIRECTORY,
    run_sessions: SessionRunner = run_evaluation,
    calibrate: Calibration = calibrate_judge,
    compare: Comparison = write_run_comparison,
) -> int:
    arguments = _parser().parse_args(argv)
    try:
        settings = load_settings(settings_path)
        case_set = load_cases(cases_directory, service_validator=validate_service)
        if arguments.command == "calibrate-judge":
            return calibrate(
                settings,
                case_set,
                cases_directory / CALIBRATION_SUBDIRECTORY,
                candidates=arguments.candidates or (),
            )
        if arguments.command == "review-cases":
            return _review(arguments, case_set, settings.report_root / REVIEW_DOCUMENT)
        if arguments.command == "approve-cases":
            record_approvals(cases_directory, case_set, arguments.ids, datetime.date.today())
            print(f"Approved: {', '.join(arguments.ids)}")
            return 0
        if arguments.command == "review-outcomes":
            return _review_outcomes(arguments, run_directory(settings.report_root, arguments.run_id))
        if arguments.command == "compare":
            _print_comparison(compare(settings, arguments.run_ids))
            return 0
        plans = plan_runs(
            settings,
            case_set,
            arguments.profile,
            agents=arguments.agents,
            layers=arguments.layers,
            case_ids=arguments.cases,
            runs=arguments.runs,
            index=arguments.index,
            plugin_directory=arguments.plugin_dir,
            baseline_run_id=arguments.baseline,
            no_langfuse=arguments.no_langfuse,
            now=datetime.datetime.now(datetime.UTC),
        )
        with run_lock(settings.report_root):
            # A run that ends incomplete does not stop the next: while an item of the judge is
            # not calibrated, every run with a gating agent is incomplete. A stopped run does.
            codes = []
            for number, plan in enumerate(plans, start=1):
                _print_plan(plan)
                try:
                    codes.append(run_sessions(plan))
                except RunStopped as stop:
                    codes.append(stop.exit_code)
                    if number < len(plans):
                        print(
                            f"error: run {plan.run_id} was stopped: the further runs of the "
                            "profile and the comparison are left out",
                            file=sys.stderr,
                        )
                        return max(codes)
            if settings.profiles[arguments.profile].comparison:
                _print_comparison(compare(settings, [plan.run_id for plan in plans]))
            return max(codes)
    except ConfigurationError as failure:
        print(f"error: {failure}", file=sys.stderr)
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
    except Exception as failure:
        # The message of an unforeseen error could quote a secret: only its type and the
        # source lines it passed through are printed.
        print(f"error: unexpected {type(failure).__name__}", file=sys.stderr)
        print("".join(traceback.format_tb(failure.__traceback__)), end="", file=sys.stderr)
    return CANNOT_RUN


def _print_plan(plan: RunPlan) -> None:
    profile = plan.profile
    print(
        f"Profile {profile.name}: runs per case: {profile.runs}, "
        f"passing runs required: {profile.required_passes}."
    )
    if "answer" in profile.layers:
        print(f"Index at the start of the answer layer: {profile.index}.")
    print("Planned sessions:")
    counts = plan.session_counts()
    for count in counts:
        print(f"  {count.agent} {count.layer}: {count.sessions}")
    print(f"Total: {sum(count.sessions for count in counts)} sessions.")
    waiting = [
        item.id
        for cases in plan.cases.values()
        for item in cases
        if item.approval_state != "approved"
    ]
    if waiting:
        print(f"Not approved in their current content, so not gating: {', '.join(waiting)}")
    sys.stdout.flush()


def _print_comparison(directory: Path) -> None:
    print(f"Comparison: {directory / 'comparison.md'}", flush=True)


def _review(arguments: argparse.Namespace, case_set: CaseSet, document: Path) -> int:
    selected = case_set.select(arguments.layers or LAYERS, arguments.ids or None)
    cases = [item for layer in LAYERS for item in selected.get(layer, ())]
    if not cases:
        print("error: there are no cases to review", file=sys.stderr)
        return CANNOT_RUN
    write_review(cases, document)
    print(f"Review of {len(cases)} cases written to {document}")
    return 0


def _review_outcomes(arguments: argparse.Namespace, directory: Path) -> int:
    """List the answers of a run that wait for the user's verdict and write what the user needs
    to judge them; with ``--verified`` or ``--rejected``, record the verdicts instead."""
    verdicts: dict[str, OutcomeVerdict] = {}
    for verdict, keys in (("verified", arguments.verified), ("rejected", arguments.rejected)):
        for key in keys or ():
            if key in verdicts:
                raise OutcomeReviewError(f"the session {key} is named twice")
            verdicts[key] = verdict
    if verdicts:
        record_outcome_reviews(directory, verdicts, datetime.date.today())
        print(f"Recorded: {', '.join(f'{key} {verdict}' for key, verdict in verdicts.items())}")
        return 0
    waiting = pending_sessions(directory)
    if not waiting:
        print("No session of the run waits for a verdict.")
        return 0
    reviews = read_outcome_reviews(directory)
    document = write_review_document(directory)
    for session in waiting:
        review = reviews.get(session.key)
        print(f"{session.key}: {'no verdict yet' if review is None else review.verdict}")
    print(f"Review of {len(waiting)} sessions written to {document}")
    return 0


def _names(text: str) -> tuple[str, ...]:
    names = tuple(part.strip() for part in text.split(","))
    if not all(names):
        raise argparse.ArgumentTypeError("expected names separated by commas")
    return names


def _layers(text: str) -> tuple[str, ...]:
    names = _names(text)
    if not set(names) <= set(LAYERS):
        raise argparse.ArgumentTypeError(f"expected layers out of: {', '.join(LAYERS)}")
    return names


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sec_rag.agent_eval",
        description="Evaluate agents that use the sec-rag skill and client.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run the sessions of a profile and apply the gate")
    run.add_argument("--profile", required=True, help="profile of the configuration")
    run.add_argument(
        "--agents",
        type=_names,
        help="agent configurations to run instead of the profile's, separated by commas",
    )
    run.add_argument("--layers", type=_names, help="layers of the profile, separated by commas")
    run.add_argument("--cases", type=_names, help="case ids, separated by commas")
    run.add_argument("--runs", type=int, help="number of runs of every case")
    run.add_argument(
        "--index",
        choices=get_args(IndexState),
        help="state of the index at the start of the answer layer, instead of the profile's: "
        "warm indexes the filings of the cases before the first session, cold leaves the "
        "index empty",
    )
    run.add_argument(
        "--plugin-dir",
        type=Path,
        help="plugin to evaluate (default: plugins/sec-rag of the checkout)",
    )
    run.add_argument("--baseline", help="run id to compare the report with")
    run.add_argument("--no-langfuse", action="store_true", help="skip the Langfuse export")

    calibration = commands.add_parser(
        "calibrate-judge",
        help="measure the judge on the calibration set",
        description="Grade the calibration set with the configured judge model and store its "
        "agreement with the labels per rubric item. The judge reads the tool's instructions "
        "that each answer's source run recorded. It calls the judge model.",
    )
    calibration.add_argument(
        "--candidates",
        type=_names,
        help="further judge models to measure, separated by commas",
    )

    review = commands.add_parser(
        "review-cases", help="write the cases and their approval state into one document"
    )
    review.add_argument("ids", nargs="*", help="case ids (default: every case)")
    review.add_argument("--layers", type=_layers, help="layers, separated by commas")

    outcomes = commands.add_parser(
        "review-outcomes",
        help="write the answers of a run that wait for the user's verdict, or record it",
        description="On a case that expects an abstention, an answer that states a value from "
        "another source waits for the user to say whether the value is true. Without options "
        "this writes the answers into one document and lists the sessions; record a verdict "
        "only after the user gave it in the session.",
    )
    outcomes.add_argument("run_id", help="the run, as named in the report root")
    outcomes.add_argument(
        "--verified", type=_names, help="sessions (agent/case/run) whose value the user verified"
    )
    outcomes.add_argument(
        "--rejected", type=_names, help="sessions (agent/case/run) whose value the user rejected"
    )

    comparison = commands.add_parser(
        "compare",
        help="write the comparison of the arms of stored runs",
        description="Compare the arms of the answer layer of the named runs, with the verdicts "
        "the user recorded for them (review-outcomes), and write comparison.json and "
        "comparison.md into the first run's directory. Two runs may not hold the same arm.",
    )
    comparison.add_argument("run_ids", nargs="+", help="the runs, as named in the report root")

    approve = commands.add_parser(
        "approve-cases",
        help="record the user's approval of cases",
        description="Record the approval of the current content of the named cases. Run it only "
        "after the user approved those cases in the session.",
    )
    approve.add_argument("ids", nargs="+", help="ids of the cases the user approved")
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
