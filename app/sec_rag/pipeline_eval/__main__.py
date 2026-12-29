"""Command line of the pipeline evaluation: ``python -m sec_rag.pipeline_eval <command>``.

Commands: ``run --profile gate|sweep|service|deployed``, ``corpus fetch``, ``corpus verify``,
``reanchor``, ``review-cases``, ``approve-cases``.

Exit codes: 0 the command did its work; 1 the command found what the user must act on (``run
--profile gate``: a threshold failed; ``corpus verify`` found a difference from the pin,
``reanchor`` could not place a quote); 2 the command could not do its work: a configuration, case,
corpus, secret, stack, provider or network failure, an unforeseen error, a run that could not be
graded or could not decide. A case file that does not validate is a failure of the second kind
and names the field.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import sys
import traceback
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from pathlib import Path

from sec_rag.errors import ConfigurationError
from sec_rag.evaluation_secrets import resolve_secrets
from sec_rag.pipeline_eval.case_review import record_approvals, write_review
from sec_rag.pipeline_eval.cases import (
    CASES_DIRECTORY,
    KINDS,
    CaseSet,
    load_cases,
    load_facts_companies,
)
from sec_rag.pipeline_eval.corpus import (
    MANIFEST_FILE,
    CorpusParser,
    DocumentFetcher,
    FrozenCorpus,
    fetch_corpus,
    production_fetcher,
    production_parser,
    reanchor,
    verify_corpus,
)
from sec_rag.pipeline_eval.profiles import PROFILES, Dependencies, RunRequest, run_profile
from sec_rag.pipeline_eval.settings import (
    SETTINGS_PATH,
    Settings,
    load_deployment,
    load_settings,
)
from sec_rag.run_lock import run_lock

OK = 0
NEEDS_ACTION = 1
CANNOT_RUN = 2
# Under the report root.
REVIEW_DOCUMENT = Path("case-review") / "review.md"
USER_AGENT_SECRET = "SEC_USER_AGENT"

FetcherFactory = Callable[[str], AbstractAsyncContextManager[DocumentFetcher]]
SecretResolver = Callable[[Sequence[str]], dict[str, str]]


def resolve_evaluation_secrets(names: Sequence[str]) -> dict[str, str]:
    """The secrets from the environment, else from the store that ``secrets.json`` names."""
    return resolve_secrets(names, config_directory=SETTINGS_PATH.parent)


def main(
    argv: Sequence[str] | None = None,
    *,
    settings_path: Path = SETTINGS_PATH,
    cases_directory: Path = CASES_DIRECTORY,
    parser: CorpusParser | None = None,
    fetcher_factory: FetcherFactory = production_fetcher,
    resolve_secret_values: SecretResolver = resolve_evaluation_secrets,
    today: Callable[[], datetime.date] = datetime.date.today,
    dependencies: Dependencies | None = None,
) -> int:
    arguments = _parser().parse_args(argv)
    try:
        if arguments.command == "run" and arguments.config is not None:
            settings_path = arguments.config
        settings = load_settings(settings_path)
        manifest = cases_directory / MANIFEST_FILE
        corpus_parser = parser or production_parser()
        if arguments.command == "corpus" and arguments.action == "fetch":
            return _fetch(
                settings, manifest, corpus_parser, fetcher_factory, resolve_secret_values
            )
        if arguments.command == "corpus":
            return _verify(settings, manifest, corpus_parser)
        if arguments.command == "reanchor":
            return _reanchor(settings, cases_directory, manifest, corpus_parser)
        corpus = FrozenCorpus(manifest, settings.corpus_root, corpus_parser)
        case_set = load_cases(cases_directory, corpus)
        if arguments.command == "run":
            return _run(arguments, settings, settings_path, cases_directory, manifest, corpus,
                        case_set, dependencies or Dependencies(resolve_secret_values))
        if arguments.command == "review-cases":
            return _review(arguments, case_set, corpus, settings.report_root / REVIEW_DOCUMENT)
        record_approvals(cases_directory, case_set, arguments.ids, today())
        print(f"Approved: {', '.join(arguments.ids)}")
        return OK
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


def _fetch(
    settings: Settings,
    manifest: Path,
    parser: CorpusParser,
    fetcher_factory: FetcherFactory,
    resolve_secret_values: SecretResolver,
) -> int:
    user_agent = resolve_secret_values([USER_AGENT_SECRET])[USER_AGENT_SECRET]

    async def freeze():
        async with fetcher_factory(user_agent) as fetcher:
            return await fetch_corpus(manifest, settings.corpus_root, fetcher, parser)

    result = asyncio.run(freeze())
    print(
        f"Downloaded {len(result.fetched)}, pinned {len(result.pinned)}, "
        f"already frozen {len(result.unchanged)} filings."
    )
    return OK


def _verify(settings: Settings, manifest: Path, parser: CorpusParser) -> int:
    findings = verify_corpus(manifest, settings.corpus_root, parser)
    for finding in findings:
        print(finding.message)
    if findings:
        return NEEDS_ACTION
    print("The corpus matches its manifest.")
    return OK


def _reanchor(settings: Settings, cases: Path, manifest: Path, parser: CorpusParser) -> int:
    result = reanchor(cases, manifest, settings.corpus_root, parser)
    for moved in result.moved:
        print(f"moved {moved.case_id} {moved.location}: {moved.old} to {moved.new}")
    for lost in result.unplaced:
        print(f"not placed: {lost.case_id} {lost.location} ({lost.reason})")
    print(
        f"Moved {len(result.moved)} spans, could not place {len(result.unplaced)}, "
        f"pinned the new parse of {len(result.repinned)} filings. "
        "Changed cases have no approval of their new content: review and approve them again."
    )
    return NEEDS_ACTION if result.unplaced else OK


def _run(
    arguments: argparse.Namespace,
    settings: Settings,
    settings_path: Path,
    cases_directory: Path,
    manifest: Path,
    corpus: FrozenCorpus,
    case_set: CaseSet,
    dependencies: Dependencies,
) -> int:
    cases = case_set.select(KINDS, arguments.cases)
    if not cases:
        print("error: there are no cases to run", file=sys.stderr)
        return CANNOT_RUN
    waiting = [case.id for case in cases if not case.approved]
    if waiting:
        print(f"Not approved in their current content, so not counted: {', '.join(waiting)}")
    request = RunRequest(
        profile=arguments.profile,
        cases=cases,
        facts_ciks=load_facts_companies(cases_directory),
        baseline_run_id=arguments.baseline,
        langfuse=settings.langfuse.enabled and not arguments.no_langfuse,
        settings_path=settings_path,
        manifest_path=manifest,
        selected=arguments.cases is not None,
        resume_run_id=arguments.resume,
        deployment=(None if arguments.deployment is None
                    else load_deployment(arguments.deployment)),
    )
    with run_lock(settings.report_root):
        return run_profile(request, settings, corpus, dependencies)


def _review(
    arguments: argparse.Namespace, case_set: CaseSet, corpus: FrozenCorpus, document: Path
) -> int:
    cases = case_set.select(arguments.kinds or KINDS, arguments.ids or None)
    if not cases:
        print("error: there are no cases to review", file=sys.stderr)
        return CANNOT_RUN
    write_review(cases, corpus, document)
    print(f"Review of {len(cases)} cases written to {document}")
    return OK


def _names(text: str) -> tuple[str, ...]:
    names = tuple(part.strip() for part in text.split(","))
    if not all(names):
        raise argparse.ArgumentTypeError("expected names separated by commas")
    return names


def _kinds(text: str) -> tuple[str, ...]:
    names = _names(text)
    if not set(names) <= set(KINDS):
        raise argparse.ArgumentTypeError(f"expected kinds out of: {', '.join(KINDS)}")
    return names


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sec_rag.pipeline_eval",
        description="Evaluate the retrieval pipeline on a frozen corpus and approved cases.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser(
        "run",
        help="run a profile and write its report",
        description="gate: the production variant and the search checks against the "
        "thresholds (exit 0 passed, 1 failed, 2 cannot be graded); sweep: stages A, B and C on "
        "the tuning split and the decision on the confirmation split; service: indexing and "
        "search timings on a disposable local stack; deployed: the same against a deployed "
        "service, as the sec-rag client configuration names it, within the request caps of the "
        "file of --deployment. Every profile but deployed starts a local stack and calls "
        "the providers; every profile but sweep may send requests to the SEC. The sweep stores "
        "each finished stage in its run's directory; after a failure, --resume <run id> with the "
        "other options of the first command goes on with the next stage.",
    )
    run.add_argument("--profile", required=True, choices=PROFILES)
    run.add_argument("--cases", type=_names, help="case ids of any kind, separated by commas")
    run.add_argument("--baseline", help="run id of an earlier report to compare with")
    run.add_argument("--resume", metavar="RUN_ID",
                     help="sweep only: go on with a failed run, taking its finished stages from "
                     "storage; refused when the commit, code, configuration, case set or corpus "
                     "differ from its own")
    run.add_argument("--deployment", type=Path, metavar="FILE",
                     help="deployed only, required: the operator's file with the request caps, "
                     "the gateway retries and the journal of the service's host; it must lie "
                     "outside every git repository")
    run.add_argument("--no-langfuse", action="store_true", help="skip the Langfuse export")
    run.add_argument("--config", type=Path,
                     help="a settings file to use instead of config/pipeline_eval.json")

    corpus = commands.add_parser("corpus", help="the frozen corpus of the evaluation")
    actions = corpus.add_subparsers(dest="action", required=True)
    actions.add_parser(
        "fetch",
        help="fetch the manifest's filings once and record their hashes",
        description="Fetch each filing of the manifest that is not frozen through the "
        "production fetcher into the corpus root and record the SHA-256 of its raw bytes and of "
        "its parsed text with the parser version. It sends requests to the SEC.",
    )
    actions.add_parser(
        "verify",
        help="check raw bytes and parsed text against the manifest",
        description="Exit 0 when every filing matches its pin, 1 when one does not.",
    )

    commands.add_parser(
        "reanchor",
        help="move the quotes of the cases to a new parse of the corpus",
        description="After a parser change: move each quote to the one place where it occurs in "
        "the new parsed text, write the moved offsets and the new pins, and list the quotes it "
        "could not place (exit 1). It never approves a case.",
    )

    review = commands.add_parser(
        "review-cases", help="write the cases and their approval state into one document"
    )
    review.add_argument("ids", nargs="*", help="case ids (default: every case)")
    review.add_argument("--kinds", type=_kinds, help="kinds, separated by commas")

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
