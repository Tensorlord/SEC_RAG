"""The profiles of ``run``: gate, sweep, service and deployed.

Each profile composes the runners and writes one report:

- ``gate``: a disposable local stack; the production variant over the retrieval cases in process
  against the stack's Qdrant, the search checks through the stack's HTTP service; the
  gate decides the exit code (0, 1, 2).
- ``sweep``: a disposable local stack for its Qdrant; stages A, B and C on the tuning split, the
  decision on the confirmation split; exit 0 when the rule decided, 2 when it could not. Each
  finished stage is stored in the run's directory; a resumed run takes the stored stages and
  writes the report of the same run id (see :mod:`~sec_rag.pipeline_eval.stage_store`).
- ``service``: a disposable local stack; cold indexing of the corpus filings and search latencies
  through its HTTP service with the stage events of its logs; exit 0, or 2 when incomplete.
- ``deployed``: the same measurements against a deployed service through its public address,
  within the caps of the operator's deployment file, with the stage events of the journal of the
  service's host.

A run that started writes its report however it ends: a failure of the stack, the corpus or a
provider is a fault of the report and makes the exit code 2. The Langfuse export (gate and sweep,
the profiles that produce per-case results) follows the report and never changes the exit code.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import os
import secrets as random_tokens
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from sec_rag.case_approval import content_sha256
from sec_rag.config import Settings as ApplicationSettings
from sec_rag.errors import ConfigurationError
from sec_rag.evaluation_secrets import SecretsUnavailable
from sec_rag.langfuse_client import SECRET_NAMES as LANGFUSE_SECRET_NAMES
from sec_rag.langfuse_client import ExportResult
from sec_rag.local_stack import (
    LOOPBACK,
    STACK_SECRET_NAMES,
    LocalStack,
    StackError,
    running_local_stack,
)
from sec_rag.pipeline.embedder import VOYAGE_PROVIDER, build_embedder
from sec_rag.pipeline.reranker import VoyageReranker
from sec_rag.pipeline_eval.cases import KINDS, LoadedCase, RetrievalCase
from sec_rag.pipeline_eval.corpus import CorpusError, FrozenCorpus
from sec_rag.pipeline_eval.cost import service_priced_models, summarize_costs
from sec_rag.pipeline_eval.decision import DecisionRule
from sec_rag.pipeline_eval.gate import evaluate_gate
from sec_rag.pipeline_eval.journal import journal_source
from sec_rag.pipeline_eval.langfuse_export import RunInfo, VariantRun, export_run
from sec_rag.pipeline_eval.report import (
    RunMetadata,
    build_report,
    checks_section,
    file_digest,
    gate_fields,
    load_baseline,
    retrieval_section,
    run_directory,
    service_section,
    sweep_section,
    write_report,
)
from sec_rag.pipeline_eval.retrieval_run import (
    Components,
    RetryPolicy,
    RunError,
    Scoring,
    run_retrieval,
)
from sec_rag.pipeline_eval.retrieval_summary import summarize_run
from sec_rag.pipeline_eval.search_checks import ChecksRun, run_search_checks
from sec_rag.pipeline_eval.service_client import (
    Connection,
    HttpTransport,
    ServiceClient,
    ServiceRunStop,
    deployed_client,
    parse_endpoint,
)
from sec_rag.pipeline_eval.service_run import Timing, run_service_measurements
from sec_rag.pipeline_eval.settings import Deployment, Settings
from sec_rag.pipeline_eval.stage_event_records import EventSource, LogFileSource
from sec_rag.pipeline_eval.stage_store import (
    StageStore,
    SweepInputs,
    check_inputs,
    has_stored_stages,
    write_inputs,
)
from sec_rag.pipeline_eval.sweep import CONFIRMATION, SweepResult, run_sweep
from sec_rag.pipeline_eval.variants import (
    CHUNKING_CONFIGURATION,
    PRODUCTION,
    SERVICE_CONFIGURATION,
    IndexVariant,
    RerankerVariant,
    Variant,
    production_variant,
)

PROFILES = ("gate", "sweep", "service", "deployed")
STACK_COMPOSE_PROJECT = "secrag-pipeval"
STACK_CALLER_NAME = "pipeline-eval"
# Under the report root: the records of the index builds, shared by the runs.
BUILD_RECORDS_DIRECTORY = "index_builds"
# Under a run's directory: the work directory of its local stack (its logs remain). A resumed
# run takes the next free name, since a failed attempt may have left its stack's files.
STACK_DIRECTORY = "stack"
# The sources of the ``sec_rag`` package.
_PACKAGE_DIRECTORY = Path(__file__).resolve().parents[1]
STACK_LOGS = ("service.log", "worker.log")
SERVICE_REQUEST_TIMEOUT_SECONDS = 120.0
_GIT_TIMEOUT_SECONDS = 10
_OPENAI_KEY = "OPENAI_API_KEY"
_VOYAGE_KEY = "VOYAGE_API_KEY"
# The failures whose message is written for the report and holds no secret.
_DESCRIBED_FAILURES = (StackError, ConfigurationError, CorpusError, RunError, ServiceRunStop)

SecretResolver = Callable[[Sequence[str]], dict[str, str]]


# --------------------------------------------------------------------------- dependencies


def provider_components(qdrant_url: str, secrets: Mapping[str, str]) -> Components:
    """The hosted providers with the evaluation's keys, and the Qdrant of ``qdrant_url``.

    The keys are passed to the adapters; nothing is put into the process environment.
    """
    # The OpenAI adapter reads its key from the application settings; it reads nothing else.
    openai_settings = ApplicationSettings.model_construct(OPENAI_API_KEY=secrets[_OPENAI_KEY])

    def embedder(variant: IndexVariant):
        config = variant.embedding_config()
        if config.provider == VOYAGE_PROVIDER:
            from sec_rag.pipeline.voyage_embedder import VoyageEmbedder

            return VoyageEmbedder(
                endpoint=config.endpoint, model=config.model, dimensions=config.dimensions,
                output_dimension_supported=config.output_dimension_supported,
                api_key=secrets[_VOYAGE_KEY])
        return build_embedder(config, openai_settings)

    def reranker(variant: RerankerVariant):
        return VoyageReranker(endpoint=variant.endpoint, model=variant.model,
                              api_key=secrets[_VOYAGE_KEY])

    def index(collection: str):
        from sec_rag.pipeline.qdrant_chunk_index import QdrantChunkIndex

        return QdrantChunkIndex(qdrant_url, collection)

    return Components(embedder, reranker, index)


def local_service_client(stack: LocalStack, corpus_accessions: Sequence[str]) -> ServiceClient:
    connection = Connection(parse_endpoint(stack.base_url), stack.token_file,
                            SERVICE_REQUEST_TIMEOUT_SECONDS)
    return ServiceClient(connection, HttpTransport(connection), indexable=corpus_accessions)


def stack_events(stack: LocalStack) -> EventSource:
    return LogFileSource([stack.log_dir / name for name in STACK_LOGS])


def checkout_state(checkout: Path) -> tuple[str | None, bool | None]:
    """The commit of the checkout and whether it has uncommitted changes; None where git
    cannot say."""

    def git(*arguments: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", "-C", str(checkout), *arguments], stdin=subprocess.DEVNULL,
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=_GIT_TIMEOUT_SECONDS)
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    changes = git("status", "--porcelain")
    return commit, None if changes is None else bool(changes)


@dataclass(frozen=True)
class Dependencies:
    """What a run reaches outside the process; tests replace each part."""

    resolve_secrets: SecretResolver
    local_stack: Callable[..., AbstractContextManager[LocalStack]] = partial(
        running_local_stack, compose_project=STACK_COMPOSE_PROJECT,
        caller_name=STACK_CALLER_NAME)
    components: Callable[[str, Mapping[str, str]], Components] = provider_components
    service_client: Callable[[LocalStack, Sequence[str]], ServiceClient] = local_service_client
    stack_events: Callable[[LocalStack], EventSource] = stack_events
    deployed_client: Callable[[Deployment, Sequence[str]], ServiceClient] = (
        lambda deployment, accessions: deployed_client(
            deployment, accessions, environ=os.environ, home=Path.home()))
    journal: Callable[[Deployment], EventSource] = (
        lambda deployment: journal_source(deployment.journal))
    export: Callable[..., ExportResult] = export_run
    checkout: Callable[[], tuple[str | None, bool | None]] = field(
        default=lambda: checkout_state(SERVICE_CONFIGURATION.parents[2]))
    # What a resumed sweep compares to know that the code is unchanged.
    code_digest: Callable[[], str] = lambda: file_digest(
        sorted(_PACKAGE_DIRECTORY.rglob("*.py")))
    clock: Callable[[], datetime.datetime] = lambda: datetime.datetime.now(datetime.UTC)
    run_suffix: Callable[[], str] = lambda: random_tokens.token_hex(3)
    service_configuration: Path = SERVICE_CONFIGURATION
    chunking_configuration: Path = CHUNKING_CONFIGURATION
    # The clock and the waits of the service measurements.
    monotonic: Callable[[], float] = time.perf_counter
    sleep: Callable[[float], None] = time.sleep


@dataclass(frozen=True)
class RunRequest:
    profile: str
    cases: tuple[LoadedCase, ...]  # the cases of the run, every kind
    facts_ciks: tuple[str, ...]  # whose facts a stack loads for the facts cases
    baseline_run_id: str | None
    langfuse: bool
    settings_path: Path
    manifest_path: Path
    # Whether ``--cases`` chose the cases: the service profiles then index only the filings of
    # the chosen retrieval cases.
    selected: bool
    # The sweep run to go on with.
    resume_run_id: str | None = None
    # The operator's deployment file, for the profile deployed and only for it.
    deployment: Deployment | None = None


# --------------------------------------------------------------------------- the run


@dataclass
class _Outcome:
    """What a profile leaves for its report."""

    status: str = "incomplete"
    exit_code: int = 2
    incomplete_reasons: list[str] = field(default_factory=list)
    thresholds: dict[str, Any] | None = None
    retrieval: dict[str, Any] | None = None
    search_checks: dict[str, Any] | None = None
    sweep: dict[str, Any] | None = None
    service: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    variant_runs: list[VariantRun] = field(default_factory=list)
    checks: tuple = ()


def describe_failure(failure: BaseException) -> str:
    """A failure in words for the report; an unforeseen one only by its type, since its message
    could quote a secret."""
    if isinstance(failure, KeyboardInterrupt):
        return "interrupted"
    if isinstance(failure, _DESCRIBED_FAILURES):
        return f"{type(failure).__name__}: {failure}"
    return f"unexpected {type(failure).__name__}"


def run_profile(
    request: RunRequest, settings: Settings, corpus: FrozenCorpus, dependencies: Dependencies
) -> int:
    """Run ``request.profile``, write its report and return the exit code.

    Raises ``ConfigurationError`` before anything starts when the baseline cannot be read, the
    run to resume holds no sweep of the same inputs, a secret the profile needs is missing or a
    deployment file is missing for the profile deployed (or given for another one).
    """
    if (request.profile == "deployed") != (request.deployment is not None):
        raise ConfigurationError(
            "the profile deployed needs --deployment, and no other profile takes it")
    baseline = (None if request.baseline_run_id is None
                else load_baseline(settings.report_root, request.baseline_run_id))
    resumed = request.resume_run_id
    if resumed is not None:
        if request.profile != "sweep":
            raise ConfigurationError("--resume applies to the profile sweep only")
        check_inputs(run_directory(settings.report_root, resumed),
                     _sweep_inputs(request, corpus, dependencies))
    needed = () if request.profile == "deployed" else STACK_SECRET_NAMES
    secrets = dependencies.resolve_secrets(needed) if needed else {}
    export_secrets: dict[str, str] = {}
    if request.langfuse and request.profile in ("gate", "sweep"):
        try:
            export_secrets = dependencies.resolve_secrets(LANGFUSE_SECRET_NAMES)
        except SecretsUnavailable:
            export_secrets = {}  # the export reports the missing keys as a warning
    all_secrets = {**secrets, **export_secrets}

    started = dependencies.clock()
    run_id = resumed or f"{started:%Y%m%d-%H%M%S}-{dependencies.run_suffix()}"
    directory = run_directory(settings.report_root, run_id)
    print(f"Run {run_id}, profile {request.profile}: {len(request.cases)} cases.", flush=True)
    outcome = _Outcome()
    profile = {"gate": _gate, "sweep": _sweep, "service": _service, "deployed": _deployed}
    try:
        profile[request.profile](request, settings, corpus, dependencies, secrets, directory,
                                 outcome)
    except BaseException as failure:  # every way a run ends still ends in a report
        outcome.status, outcome.exit_code = "incomplete", 2
        outcome.incomplete_reasons.append(describe_failure(failure))
        if request.profile == "gate":
            gate = evaluate_gate(retrieval=None, checks=(), checks_stopped=None,
                                 thresholds=settings.thresholds,
                                 faults=outcome.incomplete_reasons)
            outcome.thresholds = gate_fields(gate)["thresholds"]
        if not isinstance(failure, Exception | KeyboardInterrupt):
            raise
    commit, uncommitted = dependencies.checkout()
    metadata = RunMetadata(
        run_id=run_id,
        profile=request.profile,
        started_at=started,
        ended_at=dependencies.clock(),
        git_commit=commit,
        uncommitted_changes=uncommitted,
        configuration_digest=_configuration_digest(request, dependencies),
        corpus_digest=_corpus_digest(request.manifest_path),
        parser_version=corpus.parser_version,
        prices_read_on=settings.prices.read_on,
        cases=_case_counts(request.cases),
    )

    def write() -> Path:
        data = build_report(
            metadata, status=outcome.status, exit_code=outcome.exit_code,
            incomplete_reasons=outcome.incomplete_reasons, thresholds=outcome.thresholds,
            retrieval=outcome.retrieval, search_checks=outcome.search_checks,
            sweep=outcome.sweep, service=outcome.service, warnings=outcome.warnings,
            baseline=baseline)
        return write_report(directory, data, all_secrets)

    document = write()  # before the export, which may take long or be interrupted
    if request.langfuse and request.profile in ("gate", "sweep") and (
            outcome.variant_runs or outcome.checks):
        info = RunInfo(run_id, request.profile, commit, metadata.configuration_digest,
                       metadata.corpus_digest, metadata.ended_at)
        result = dependencies.export(
            info, host=settings.langfuse.host, cases=request.cases,
            variant_runs=outcome.variant_runs, checks=outcome.checks, secrets=export_secrets)
        if result.warnings:
            outcome.warnings.extend(result.warnings)
            document = write()
    print(f"Status: {outcome.status} (exit {outcome.exit_code})")
    for reason in outcome.incomplete_reasons:
        print(f"  {reason}")
    if request.profile == "sweep" and outcome.exit_code != 0 and has_stored_stages(directory):
        print("The finished stages are stored. To go on, repeat the command with its other "
              f"options: run --profile sweep --resume {run_id}")
    print(f"Report: {document}", flush=True)
    return outcome.exit_code


def _sweep_inputs(request: RunRequest, corpus: FrozenCorpus,
                  dependencies: Dependencies) -> SweepInputs:
    cases = sorted(_of_kinds(request.cases, "retrieval"), key=lambda case: case.id)
    return SweepInputs(
        version=1,
        git_commit=dependencies.checkout()[0],
        code_digest=dependencies.code_digest(),
        configuration_digest=_configuration_digest(request, dependencies),
        case_set_digest=content_sha256({"cases": [
            [case.id, case.content_sha256, case.approved] for case in cases]}),
        corpus_digest=_corpus_digest(request.manifest_path),
        parser_version=corpus.parser_version,
    )


def _configuration_digest(request: RunRequest, dependencies: Dependencies) -> str:
    return file_digest([request.settings_path, dependencies.service_configuration,
                        dependencies.chunking_configuration])


def _corpus_digest(manifest: Path) -> str:
    return file_digest([manifest])


def _case_counts(cases: Sequence[LoadedCase]) -> dict[str, dict[str, int]]:
    return {
        kind: {"cases": sum(case.kind == kind for case in cases),
               "approved": sum(case.kind == kind and case.approved for case in cases),
               "gating": sum(case.kind == kind and case.gates for case in cases)}
        for kind in KINDS
    }


def _of_kinds(cases: Sequence[LoadedCase], *kinds: str) -> tuple[LoadedCase, ...]:
    return tuple(case for case in cases if case.kind in kinds)


def _qdrant_url(settings: Settings) -> str:
    return f"http://{LOOPBACK}:{settings.local_stack.qdrant_http_port}"


def _scoring(settings: Settings) -> Scoring:
    values = settings.retrieval
    return Scoring(values.budget_characters, values.k, values.coverage_threshold)


def _retry(settings: Settings) -> RetryPolicy:
    return RetryPolicy(settings.providers.attempts, settings.providers.backoff_seconds)


def _production(dependencies: Dependencies) -> Variant:
    return production_variant(dependencies.service_configuration,
                              dependencies.chunking_configuration)


def _free_stack_directory(directory: Path) -> Path:
    work, attempt = directory / STACK_DIRECTORY, 1
    while work.exists():
        attempt += 1
        work = directory / f"{STACK_DIRECTORY}-{attempt}"
    return work


def _stack(request: RunRequest, settings: Settings, dependencies: Dependencies,
           secrets: Mapping[str, str], directory: Path, *, facts: bool):
    loads_facts = facts and any(case.kind == "facts" for case in request.cases)
    return dependencies.local_stack(
        settings.local_stack, secret_values=dict(secrets), filings=(),
        work_dir=_free_stack_directory(directory),
        facts_companies=request.facts_ciks if loads_facts else ())


def _run_variants(settings: Settings, corpus: FrozenCorpus, components: Components):
    async def run(cases: Sequence[LoadedCase], variants: Sequence[Variant]):
        return await run_retrieval(
            corpus=corpus, cases=cases, variants=variants, components=components,
            scoring=_scoring(settings), retry=_retry(settings),
            build_records=settings.report_root / BUILD_RECORDS_DIRECTORY)

    return run


# --------------------------------------------------------------------------- gate


def _gate(request, settings, corpus, dependencies, secrets, directory, outcome: _Outcome) -> None:
    retrieval_cases = _of_kinds(request.cases, "retrieval")
    search_cases = _of_kinds(request.cases, "facts", "filings", "companies")
    production = _production(dependencies)
    summary = None
    checks = ChecksRun(())
    with _stack(request, settings, dependencies, secrets, directory, facts=True) as stack:
        if retrieval_cases:
            components = dependencies.components(_qdrant_url(settings), secrets)
            run = asyncio.run(_run_variants(settings, corpus, components)(
                retrieval_cases, [production]))
            (summary,) = summarize_run(run, [production], retrieval_cases, settings.prices)
            outcome.retrieval = retrieval_section(run, [summary], [production])
            outcome.variant_runs.append(VariantRun(
                "gate", production, run.variants[0],
                {} if summary.metrics is None else
                {"mean_evidence_recall_at_budget": summary.metrics.evidence_recall_at_budget}))
        if search_cases:
            client = dependencies.service_client(stack, sorted(corpus.accessions))
            checks = run_search_checks(client, search_cases)
            outcome.search_checks = checks_section(checks)
            outcome.checks = checks.results
    gate = evaluate_gate(retrieval=summary, checks=checks.results,
                         checks_stopped=checks.stopped, thresholds=settings.thresholds)
    fields = gate_fields(gate)
    outcome.status, outcome.exit_code = fields["status"], fields["exit_code"]
    outcome.incomplete_reasons = fields["incomplete_reasons"]
    outcome.thresholds = fields["thresholds"]


# --------------------------------------------------------------------------- sweep


def _sweep(request, settings, corpus, dependencies, secrets, directory, outcome: _Outcome) -> None:
    retrieval_cases = _of_kinds(request.cases, "retrieval")
    production = _production(dependencies)
    rule = DecisionRule(**settings.decision_rule.model_dump())
    resume = request.resume_run_id is not None
    if not resume:
        write_inputs(directory, _sweep_inputs(request, corpus, dependencies))
    store = StageStore(directory, secrets, resume=resume)
    try:
        with _stack(request, settings, dependencies, secrets, directory, facts=False):
            components = dependencies.components(_qdrant_url(settings), secrets)
            result = asyncio.run(run_sweep(
                production=production, cases=retrieval_cases, grid=settings.sweep,
                boundary_window_characters=settings.retrieval.boundary_window_characters,
                run_variants=_run_variants(settings, corpus, components), rule=rule,
                statistics_settings=settings.statistics, prices=settings.prices, store=store))
    finally:
        if store.reused:
            outcome.warnings.append(
                f"Resumed run: {', '.join(store.reused)} taken from the stored results of an "
                "earlier attempt.")
    outcome.sweep = sweep_section(result)
    outcome.variant_runs.extend(_sweep_variant_runs(result))
    outcome.exit_code = result.exit_code
    outcome.status = "decided" if result.exit_code == 0 else "incomplete"
    outcome.incomplete_reasons = list(result.incomplete)


def _sweep_variant_runs(result: SweepResult) -> list[VariantRun]:
    runs = []
    stages = [*result.stages, *([result.confirmation] if result.confirmation else [])]
    for stage in stages:
        variants = {variant.name: variant for variant in stage.variants}
        summaries = {summary.name: summary for summary in stage.summaries}
        for variant_result in stage.run.variants:
            summary = summaries[variant_result.name]
            scores: dict[str, float | str] = {}
            if summary.metrics is not None:
                scores["mean_evidence_recall_at_budget"] = summary.metrics.evidence_recall_at_budget
            selected = result.selected is not None and variant_result.name == result.selected.name
            if (stage.name == CONFIRMATION and selected and result.comparison is not None
                    and variant_result.name != PRODUCTION):
                scores["paired_mean_improvement"] = result.comparison["mean_difference"]
                scores["interval_lower"] = result.comparison["lower"]
                scores["interval_upper"] = result.comparison["upper"]
            if stage.name == CONFIRMATION and selected and result.decision is not None:
                scores["decision"] = result.decision.outcome
            runs.append(VariantRun(stage.name, variants[variant_result.name], variant_result,
                                   scores))
    return runs


# --------------------------------------------------------------------------- service


def _service_filings(request: RunRequest, corpus: FrozenCorpus, selected: bool):
    """The corpus filings to index: those of the chosen retrieval cases when ``--cases`` chose
    the cases, else every corpus filing."""
    accessions = sorted(corpus.accessions)
    if selected:
        accessions = sorted({accession for case in request.cases
                             if isinstance(case.case, RetrievalCase)
                             for accession in case.case.filings})
    return [corpus.filing(accession) for accession in accessions]


def _measure(request, settings, corpus, client, events, outcome: _Outcome, dependencies,
             *, target: str, selected: bool, timing: Timing | None = None) -> None:
    filings = _service_filings(request, corpus, selected)
    result = run_service_measurements(
        client, events, filings, request.cases, repetitions=settings.service.repetitions,
        concurrency_levels=settings.service.concurrency_levels, timing=timing,
        monotonic=dependencies.monotonic, sleep=dependencies.sleep)
    index_events = [event for sample in result.indexing for event in sample.events]
    evidence_events = [event for block in result.blocks if block.command == "evidence search"
                       for event in block.events]
    configuration = json.loads(dependencies.service_configuration.read_text(encoding="utf-8"))
    costs = summarize_costs(index_events, evidence_events, settings.prices,
                            service_priced_models(configuration))
    outcome.service = service_section(result, costs, target=target)
    outcome.warnings.extend(result.warnings)
    outcome.exit_code = result.exit_code
    outcome.status = "complete" if result.exit_code == 0 else "incomplete"
    if result.stopped:
        outcome.incomplete_reasons.append(f"the run stopped sending: {result.stopped}")
    unfinished = [", ".join(sample.accessions) for sample in result.indexing
                  if sample.outcome not in ("ready", "already_indexed")]
    if unfinished:
        outcome.incomplete_reasons.append(f"not indexed: {'; '.join(unfinished)}")


def _service(request, settings, corpus, dependencies, secrets, directory,
             outcome: _Outcome) -> None:
    with _stack(request, settings, dependencies, secrets, directory, facts=True) as stack:
        client = dependencies.service_client(stack, sorted(corpus.accessions))
        _measure(request, settings, corpus, client, dependencies.stack_events(stack), outcome,
                 dependencies, target="local stack", selected=request.selected)


def _deployed(request, settings, corpus, dependencies, secrets, directory,
              outcome: _Outcome) -> None:
    client = dependencies.deployed_client(request.deployment, sorted(corpus.accessions))
    journal = request.deployment.journal
    _measure(request, settings, corpus, client, dependencies.journal(request.deployment), outcome,
             dependencies, target="deployed service", selected=request.selected,
             timing=Timing(event_read_attempts=journal.read_attempts,
                           event_read_delay_seconds=journal.read_delay_seconds))
