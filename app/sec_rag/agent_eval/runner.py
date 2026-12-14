"""Run the sessions of a planned run, score them and write the report.

:func:`run_evaluation` goes through the layers of the plan, and in each through its cases, agent
configurations and repetitions, one session at a time, and scores each session as soon as it has
ended. A trigger session stops at its first decisive event. A behaviour session runs against a
scripted service of its own, an answer session against the local stack, which is started once,
with the filings of every answer case indexed, before the first of them. In both, the judge says
how each turn ended and the case's next reply answers a question; afterwards the judge grades the
session.

Any fault of the harness, the usage limit of a subscription (an agent's or the judge's) and a
judge that asks for a longer wait than the configured limit stop the run. Whatever is running is
torn down first, by leaving the blocks that started it; then the report of the sessions done so
far is written, and the run ends as incomplete. The session during which it stopped has no
result: none of its checks is reported as graded. The export to Langfuse, when it is on, follows
the report; what fails in it becomes a warning there and changes nothing else. After an interrupt
or a usage limit, :func:`run_evaluation` raises :class:`RunStopped` instead of returning, so that
the caller starts no further run.

An agent configuration without the skill (the web arm) gets a session without the plugin and the
client; when no configuration of the run has the skill, the run installs neither and, for the answer
layer, starts no local stack. The answer layer's index starts warm (the filings of the selected
cases are indexed before the first session) or cold (empty, so that the agent indexes the filings
itself), as the profile or ``--index`` says. Either way the stack holds the XBRL facts of the
companies of those cases.

Every session loads one copy of the evaluated plugin, made at the start of the run; the judge reads
the tool's instructions in that copy. The report directory holds, beside the report and the traces,
those instructions (``instructions.json``), the requests that each scripted service received and the
logs of the local stack. Everything written there, and everything sent to
the judge, has passed the exact-value redaction with the secrets of the run.
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import json
import secrets
import shutil
import subprocess
import sys
import tempfile
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

from sec_rag.agent_eval.agents.claude.loaded_content import TOKEN_NAME
from sec_rag.agent_eval.agents.claude.session import run_session as run_claude_session
from sec_rag.agent_eval.agents.codex.login import CodexLogin
from sec_rag.agent_eval.agents.codex.session import run_session as run_codex_session
from sec_rag.agent_eval.agents.session_types import (
    FollowUp,
    HarnessFault,
    SessionOutcome,
    SessionRequest,
    UsageLimitReached,
)
from sec_rag.agent_eval.assertions import (
    ProtectedPaths,
    SessionAssessment,
    SessionVerdicts,
    assess_session,
)
from sec_rag.agent_eval.cases import AnswerCase, BehaviourCase, LoadedCase, TriggerCase
from sec_rag.agent_eval.gate import GateResult, evaluate_gate
from sec_rag.agent_eval.judge import (
    Judge,
    JudgeCounts,
    JudgeFailure,
    JudgeUnavailable,
    JudgeUsage,
    JudgeUsageLimitReached,
)
from sec_rag.agent_eval.judge_agreement import (
    JUDGE_AGREEMENT_PATH,
    gating_judge_items,
    outdated_judge_items,
    read_judge_agreement,
)
from sec_rag.agent_eval.langfuse_export import export_run
from sec_rag.agent_eval.outcome_review import session_key
from sec_rag.agent_eval.report import (
    LayerTime,
    RunMetadata,
    RunTimings,
    load_baseline,
    write_report,
)
from sec_rag.agent_eval.scripted_service.server import (
    LoggedRequest,
    ScriptedServiceError,
    running_scripted_service,
)
from sec_rag.agent_eval.session_environment import (
    ClaudeCredential,
    CodexCredential,
    Credential,
    InstalledClient,
    ServiceAccess,
    SessionEnvironment,
    install_client,
    session_environment,
)
from sec_rag.agent_eval.session_grading import (
    agent_record,
    conversation_of,
    envelopes_of,
    judge_prompts,
    judge_session,
    tool_instructions,
)
from sec_rag.agent_eval.session_plan import RunPlan, new_run_id
from sec_rag.agent_eval.session_stage_events import (
    STAGE_EVENTS_FILE,
    StageEventRecorder,
    stage_events_document,
)
from sec_rag.agent_eval.settings import (
    APP_DIRECTORY,
    JUDGE_KEY_NAMES,
    LAYERS,
    AgentConfiguration,
    Layer,
    resolve_agent_secrets,
)
from sec_rag.agent_eval.trace import Turn, redact
from sec_rag.errors import ConfigurationError
from sec_rag.langfuse_client import SECRET_NAMES as EXPORT_SECRET_NAMES
from sec_rag.langfuse_client import ExportResult
from sec_rag.local_stack import (
    STACK_SECRET_NAMES,
    FilingToIndex,
    LocalStack,
    StackError,
    running_local_stack,
)

# Under the run's directory of the report root.
SERVICE_REQUESTS_DIRECTORY = "service-requests"
STACK_DIRECTORY = "stack"
# The compose project and the caller of the agent evaluation's local stack.
STACK_COMPOSE_PROJECT = "secrag-eval"
STACK_CALLER_NAME = "agent-eval"
# The names under which the tokens made for a run are redacted.
_STACK_TOKEN_NAME = "CALLER_TOKEN"
_SERVICE_TOKEN_NAME = "SCRIPTED_SERVICE_TOKEN"
_PLUGIN_MANIFEST = Path(".claude-plugin") / "plugin.json"
_GIT_TIMEOUT_SECONDS = 30
# What stops a run that no further run should follow: the user's interrupt, and a usage limit,
# which the next run would meet again after starting its stack.
_STOPS_FURTHER_RUNS = (KeyboardInterrupt, UsageLimitReached, JudgeUsageLimitReached)


class RunStopped(Exception):
    """An interrupt or a usage limit stopped the run, whose report is written."""

    def __init__(self, exit_code: int) -> None:
        super().__init__(exit_code)
        self.exit_code = exit_code


@dataclass(frozen=True)
class Dependencies:
    """What a run uses beside its plan: the agents, the services and the machine."""

    claude_session: Callable[..., SessionOutcome] = run_claude_session
    codex_session: Callable[..., SessionOutcome] = run_codex_session
    codex_login: Callable[[Path], CodexLogin] = CodexLogin
    judge: Callable[..., Judge] = Judge
    install_client: Callable[[Path], InstalledClient] = install_client
    scripted_service: Callable[..., AbstractContextManager[Any]] = running_scripted_service
    local_stack: Callable[..., AbstractContextManager[LocalStack]] = partial(
        running_local_stack, compose_project=STACK_COMPOSE_PROJECT, caller_name=STACK_CALLER_NAME
    )
    secrets: Callable[[Sequence[str]], dict[str, str]] = resolve_agent_secrets
    export: Callable[..., ExportResult] = export_run
    # Reads the stage events from the logs of the running local stack.
    stage_events: Callable[[Path], StageEventRecorder] = StageEventRecorder
    judge_agreement_path: Path = JUDGE_AGREEMENT_PATH
    # Holds the installed client and the session directories; None: the system's temporary
    # directory. It lies outside every repository, and nothing in the names that the runner
    # makes there says what they are for: the agent sees these paths.
    work_directory: Path | None = None
    checkout: Path = APP_DIRECTORY.parent
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)


def run_evaluation(plan: RunPlan, dependencies: Dependencies | None = None) -> int:
    """Run ``plan``, write its report and return the exit code of the gate.

    Raises ``ConfigurationError``, before any session and without a report, when the baseline
    or the stored judge agreement cannot be read, and :class:`RunStopped`, after the report,
    when an interrupt or a usage limit stopped the sessions.
    """
    dependencies = dependencies or Dependencies()
    settings = plan.settings
    # Read before the sessions: a wrong baseline id or agreement file ends the run early.
    baseline = (
        None
        if plan.baseline_run_id is None
        else load_baseline(settings.report_root, plan.baseline_run_id)
    )
    agreement = read_judge_agreement(dependencies.judge_agreement_path)
    prompts = judge_prompts(item.case for cases in plan.cases.values() for item in cases)
    gating_items = gating_judge_items(
        agreement,
        provider=settings.judge.provider,
        model=settings.judge.model,
        threshold=settings.thresholds.judge_agreement,
        prompts=prompts,
    )
    started_at = dependencies.clock()
    run = _Run(plan, dependencies, plan.run_id or new_run_id(started_at))
    outdated = outdated_judge_items(
        agreement, provider=settings.judge.provider, model=settings.judge.model, prompts=prompts
    )
    if outdated:
        run.warnings.append(
            f"the stored agreement of the judge model {settings.judge.model} was measured with "
            f"other instructions for these items, which do not gate until calibrate-judge has "
            f"measured them again: {', '.join(outdated)}"
        )
    commit, uncommitted = _checkout_state(dependencies.checkout)
    faults, stopped = [], False
    try:
        run.run_sessions()
    # Every way the sessions can end early still ends in a report. The blocks that started
    # something have been left by now, so it is already torn down.
    except BaseException as failure:
        faults.append(run.describe_fault(failure))
        stopped = isinstance(failure, _STOPS_FURTHER_RUNS)
    run_secrets = run.secrets()
    faults = redact(faults, run_secrets)
    for fault in faults:
        print(f"error: {fault}", file=sys.stderr)
    metadata = RunMetadata(
        run_id=run.run_id,
        started_at=started_at,
        ended_at=dependencies.clock(),
        git_commit=commit,
        uncommitted_changes=uncommitted,
        client_version=None if run.client is None else run.client.version,
        plugin_version=_plugin_version(plan.plugin_directory),
    )
    gate = evaluate_gate(
        plan,
        run.assessments,
        judge_counts=run.judge_counts(),
        gating_items=gating_items,
        faults=faults,
    )

    if run.stage_events is not None:
        _write_json(
            run.directory / STAGE_EVENTS_FILE,
            redact(stage_events_document(run.stage_events.recorded()), run_secrets),
        )

    def write() -> Path:
        return write_report(
            plan,
            gate,
            metadata,
            secrets=run_secrets,
            warnings=run.warnings,
            baseline=baseline,
            timings=run.timings(),
            judge_usage=run.judge_usage(),
            instructions=run.instructions,
        )

    # Written before the export, which may take long or be interrupted.
    directory = write()
    if plan.langfuse_export:
        # The export raises nothing and cannot change the gate; what failed is a warning.
        warnings = dependencies.export(plan, gate, metadata, secrets=run_secrets).warnings
        if warnings:
            run.warnings.extend(warnings)
            write()
    _print_result(gate, directory)
    if stopped:
        raise RunStopped(gate.exit_code)
    return gate.exit_code


class _Run:
    """The sessions of one run, and what they leave for its report."""

    def __init__(self, plan: RunPlan, dependencies: Dependencies, run_id: str) -> None:
        self.plan = plan
        self.dependencies = dependencies
        self.run_id = run_id
        self.directory = plan.settings.report_root / run_id
        self.assessments: list[SessionAssessment] = []
        self.warnings: list[str] = []
        self.client: InstalledClient | None = None
        self.judge: Judge | None = None
        self.login: CodexLogin | None = None
        self.stack_access: ServiceAccess | None = None
        # What the local stack wrote as stage events, during its setup and each session.
        self.stage_events: StageEventRecorder | None = None
        self.current: str | None = None  # the session that is running
        self._layer_times: dict[Layer, LayerTime] = {}
        # Seconds from the start of a session to the end of its grading, by agent, layer, case
        # and run index.
        self._session_seconds: dict[tuple[str, str, str, int], float] = {}
        self._setup_seconds: float | None = None
        self._secrets: dict[str, str] = {}
        self._service_tokens = 0
        self._planned = sum(count.sessions for count in plan.session_counts())
        # The copy of the evaluated plugin that every session loads, and the tool's instructions
        # in it, which the judge reads and the report records; set once the copy is made.
        self.plugin_directory: Path | None = None
        self.instructions: dict[str, str] | None = None

    def secrets(self) -> dict[str, str]:
        """Name and value of every secret in play so far."""
        if self.login is not None:
            # When the login became unreadable, the values read before stay.
            with contextlib.suppress(HarnessFault):
                self._secrets.update(self.login.secrets())
        return dict(self._secrets)

    def timings(self) -> RunTimings:
        return RunTimings(dict(self._layer_times), dict(self._session_seconds))

    def judge_usage(self) -> JudgeUsage:
        return JudgeUsage() if self.judge is None else self.judge.usage

    def judge_counts(self) -> JudgeCounts:
        return JudgeCounts(calls=0, failures=0) if self.judge is None else self.judge.counts

    def describe_fault(self, failure: BaseException) -> str:
        if isinstance(failure, KeyboardInterrupt):
            text = "the run was interrupted"
        elif isinstance(
            failure, (ConfigurationError, JudgeUnavailable, ScriptedServiceError, StackError)
        ):
            text = str(failure)
        else:
            # The message of an unforeseen error could quote a secret: only its type and the
            # source lines it passed through are shown.
            text = f"unexpected {type(failure).__name__}"
            print("".join(traceback.format_tb(failure.__traceback__)), end="", file=sys.stderr)
        if self.current is not None:
            text = f"session {self.current}: {text}"
        # A teardown that failed after the fault added its own note.
        return "; ".join([text, *getattr(failure, "__notes__", ())])

    # ------------------------------------------------------------------ the sessions

    def run_sessions(self) -> None:
        layers = [layer for layer in LAYERS if self.plan.cases.get(layer)]
        self._sign_in(layers)
        if not self._uses_skill:
            for layer in layers:
                self._run_layer(layer)
            return
        with self._plugin_copy(), self._installed_client():
            for layer in layers:
                self._run_layer(layer)

    @property
    def _uses_skill(self) -> bool:
        """Whether any agent configuration of the run gets the skill and its client."""
        return any(agent.skill for agent in self.plan.profile.agents)

    def _run_layer(self, layer: Layer) -> None:
        """Run the cases of a layer and note how long it took, also when it ends early."""
        cases = self.plan.cases[layer]
        clock = self.dependencies.clock
        started, finished, self._setup_seconds = clock(), False, None
        try:
            if layer == "answer" and self._uses_skill:
                with self._running_stack(cases):
                    self._run_cases(cases)
            else:
                self._run_cases(cases)
            finished = True
        finally:
            self._layer_times[layer] = LayerTime(
                wall_time_seconds=(clock() - started).total_seconds(),
                setup_seconds=self._setup_seconds,
                finished=finished,
            )

    def _sign_in(self, layers: Sequence[str]) -> None:
        """Read every credential the run needs, before anything is installed or started."""
        agents = self.plan.profile.agents
        judge = self.plan.settings.judge
        judge_key = JUDGE_KEY_NAMES[judge.provider]
        needed = []
        if "behaviour" in layers or "answer" in layers:
            needed.append(judge_key)
        # The judge on the subscription takes the token of the Claude agents.
        if any(agent.adapter == "claude" for agent in agents) and TOKEN_NAME not in needed:
            needed.append(TOKEN_NAME)
        if "answer" in layers and self._uses_skill:
            needed += [name for name in STACK_SECRET_NAMES if name not in needed]
        self._secrets.update(self.dependencies.secrets(needed))
        if self.plan.langfuse_export:
            # Without its keys the export fails and says so; the run goes on.
            for name in EXPORT_SECRET_NAMES:
                with contextlib.suppress(ConfigurationError):
                    self._secrets.update(self.dependencies.secrets([name]))
        if any(agent.adapter == "codex" for agent in agents):
            self.login = self.dependencies.codex_login(
                self.plan.settings.codex.login_directory
            )
        if "behaviour" in layers or "answer" in layers:
            self.judge = self.dependencies.judge(
                provider=judge.provider,
                endpoint=judge.endpoint,
                model=judge.model,
                api_key=self._secrets[judge_key],
                effort=judge.effort,
                secrets=self.secrets,
                max_retry_wait_seconds=judge.max_retry_wait_seconds,
            )

    @contextmanager
    def _plugin_copy(self) -> Iterator[None]:
        """Copy the evaluated plugin once for the run and remove the copy afterwards.

        Every session loads this copy and the judge reads the tool's instructions in it, so a
        change of the plugin while the run lasts reaches neither, and the instructions that
        the report records are those the sessions ran under.
        """
        directory = self._work_directory() / f"p-{secrets.token_hex(8)}"
        try:
            shutil.copytree(self.plan.plugin_directory, directory)
            self.instructions = tool_instructions(directory)
            self.plugin_directory = directory
            yield
        finally:
            self._remove(directory, "the copy of the plugin")

    @contextmanager
    def _installed_client(self) -> Iterator[None]:
        """Install the client for this run and remove it afterwards."""
        directory = self._work_directory() / f"c-{secrets.token_hex(8)}"
        # A failed installation keeps the directory: its log says what went wrong.
        self.client = self.dependencies.install_client(directory)
        try:
            yield
        finally:
            self._remove(directory, "the installed client")

    def _work_directory(self) -> Path:
        return self.dependencies.work_directory or Path(tempfile.gettempdir())

    def _remove(self, directory: Path, what: str) -> None:
        try:
            if directory.exists():
                shutil.rmtree(directory)
        except OSError as failure:
            self.warnings.append(
                f"{what} could not be removed from {directory}: {type(failure).__name__}"
            )

    @contextmanager
    def _running_stack(self, cases: Sequence[LoadedCase]) -> Iterator[None]:
        filings = tuple(dict.fromkeys(
            FilingToIndex(filing.company, filing.period, filing.form, filing.accession)
            for item in cases
            for filing in item.case.filings
        ))
        # Cold: the index stays empty, and an agent that needs a filing indexes it itself. The
        # facts of the companies, which indexing brings to a warm stack, are loaded all the same.
        facts_companies: tuple[str, ...] = ()
        if self.plan.profile.index == "cold":
            facts_companies = tuple(dict.fromkeys(filing.company for filing in filings))
            filings = ()
            print(
                "Starting the local stack with an empty index and loading the XBRL facts of "
                f"{len(facts_companies)} companies.",
                flush=True,
            )
        else:
            print(f"Starting the local stack and indexing {len(filings)} filings.", flush=True)
        values = {name: self._secrets[name] for name in STACK_SECRET_NAMES}
        clock, started = self.dependencies.clock, self.dependencies.clock()
        with self.dependencies.local_stack(
            self.plan.settings.local_stack,
            secret_values=values,
            filings=filings,
            work_dir=self.directory / STACK_DIRECTORY,
            facts_companies=facts_companies,
        ) as stack:
            token = stack.token_file.read_text(encoding="utf-8").strip()
            self._secrets[_STACK_TOKEN_NAME] = token
            self.stack_access = ServiceAccess(stack.base_url, token)
            self._setup_seconds = (clock() - started).total_seconds()
            self.stage_events = self.dependencies.stage_events(stack.log_dir)
            yield

    def _run_cases(self, cases: Sequence[LoadedCase]) -> None:
        profile = self.plan.profile
        for item in cases:
            for agent in profile.agents:
                for run_index in range(1, profile.runs + 1):
                    self.current = f"{agent.name} {item.layer} {item.id} run {run_index}"
                    number = len(self.assessments) + 1
                    print(f"[{number}/{self._planned}] {self.current}", flush=True)
                    started = self.dependencies.clock()
                    # The stack's events during the session and its grading are the session's.
                    recorder = self.stage_events if item.layer == "answer" else None
                    mark = None if recorder is None else recorder.mark()
                    self.assessments.append(self._run_session(item, agent, run_index))
                    self._session_seconds[agent.name, item.layer, item.id, run_index] = (
                        self.dependencies.clock() - started
                    ).total_seconds()
                    if recorder is not None and agent.skill:
                        recorder.record(session_key(agent.name, item.id, run_index), mark)
                    self.current = None

    def _run_session(
        self, item: LoadedCase, agent: AgentConfiguration, run_index: int
    ) -> SessionAssessment:
        case = item.case
        limits = self.plan.settings.session
        request = SessionRequest(
            run_id=self.run_id,
            case_id=item.id,
            layer=item.layer,
            agent=agent,
            run_index=run_index,
            prompt=case.question if isinstance(case, AnswerCase) else case.prompt,
            limits=limits,
        )
        user = (
            None
            if isinstance(case, TriggerCase)
            else _CaseUser(self.judge, case.replies, limits.max_replies)
        )
        prepare = self._preparation(item, agent, run_index)
        if agent.adapter == "claude":
            outcome = self.dependencies.claude_session(request, prepare=prepare, user=user)
        else:
            outcome = self.dependencies.codex_session(
                request, prepare=prepare, user=user, login=self.login
            )
        verdicts = (
            SessionVerdicts()
            if isinstance(case, TriggerCase)
            else judge_session(
                self.judge,
                case,
                conversation_of(outcome.trace.turns),
                envelopes_of(outcome.trace.commands),
                # A session without the skill was given no instructions of the tool.
                agent_record(outcome.trace, self.instructions if agent.skill else {}),
                skill=agent.skill,
            )
        )
        return assess_session(
            case,
            outcome.trace,
            verdicts,
            value_tolerance_share=self.plan.settings.thresholds.value_tolerance_share,
            protected_paths=ProtectedPaths(outcome.config_paths, outcome.working_directory),
            skill=agent.skill,
        )

    # ------------------------------------------------------------------ one session

    def _preparation(
        self, item: LoadedCase, agent: AgentConfiguration, run_index: int
    ) -> Callable[[], AbstractContextManager[SessionEnvironment]]:
        """What gives each attempt of a session a new environment and, for a behaviour case,
        a new scripted service."""
        credential: Credential = (
            ClaudeCredential(self._secrets[TOKEN_NAME])
            if agent.adapter == "claude"
            else CodexCredential(self.login.directory)
        )
        distractors = (
            self.plan.settings.trigger.distractor_skill_directories
            if item.layer == "trigger"
            else ()
        )

        def environment(service: ServiceAccess | None):
            return session_environment(
                credential,
                client=self.client,
                plugin_directory=self.plugin_directory,
                service=service,
                skill=agent.skill,
                distractor_skills=distractors,
                parent_directory=self.dependencies.work_directory,
            )

        case = item.case
        if not isinstance(case, BehaviourCase):
            # The stack's access for an answer case; a trigger session has no service.
            service = self.stack_access if item.layer == "answer" else None
            return lambda: environment(service)

        log = self.directory / SERVICE_REQUESTS_DIRECTORY / agent.name / item.id
        attempts: list[tuple[LoggedRequest, ...]] = []

        @contextmanager
        def with_scripted_service() -> Iterator[SessionEnvironment]:
            with self.dependencies.scripted_service(case.service) as service:
                self._service_tokens += 1
                self._secrets[f"{_SERVICE_TOKEN_NAME}_{self._service_tokens}"] = service.token
                try:
                    with environment(ServiceAccess(service.base_url, service.token)) as made:
                        yield made
                finally:
                    # After the environment is gone, so after the agent's last request.
                    attempts.append(service.requests())
                    _write_request_log(
                        log / f"run-{run_index}.json", attempts, self.secrets()
                    )

        return with_scripted_service


class _CaseUser:
    """The user of a full session: asks the judge how a turn ended and answers a question with
    the case's next reply. It keeps no state: the replies already sent are the turns after the
    first one."""

    def __init__(self, judge: Judge, replies: Sequence[str], max_replies: int) -> None:
        self.judge = judge
        self.replies = tuple(replies[:max_replies])

    def follow_up(self, turns: tuple[Turn, ...]) -> FollowUp:
        try:
            end = self.judge.classify_turn_end(conversation_of(turns)).end
        except JudgeFailure:
            return FollowUp(None, None)
        return FollowUp(end, self._next_reply(turns) if end == "question" else None)

    def answer_questions(
        self, turns: tuple[Turn, ...], questions: tuple[str, ...]
    ) -> str | None:
        # A call of the question tool is a question; no judge is needed to say so.
        return self._next_reply(turns)

    def _next_reply(self, turns: tuple[Turn, ...]) -> str | None:
        sent = len(turns) - 1
        return self.replies[sent] if sent < len(self.replies) else None


# --------------------------------------------------------------------------- what is written


def _write_request_log(
    path: Path,
    attempts: Sequence[Sequence[LoggedRequest]],
    run_secrets: Mapping[str, str],
) -> None:
    """The requests that the scripted service of each attempt of a session received."""

    def entry(request: LoggedRequest) -> dict[str, Any]:
        # Redacted as bytes, before the bytes are turned into text.
        data = redact(
            {
                field.name: getattr(request, field.name)
                for field in dataclasses.fields(request)
            },
            run_secrets,
        )
        data["received"] = data["received"].isoformat()
        for name in ("body", "rejected_request_line"):
            if data[name] is not None:
                data[name] = _readable(data[name])
        return data

    document = {"attempts": [[entry(request) for request in made] for made in attempts]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_json(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(document, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _readable(data: bytes) -> dict[str, str]:
    try:
        return {"text": data.decode("utf-8")}
    except UnicodeDecodeError:
        return {"base64": base64.b64encode(data).decode("ascii")}


def _print_result(gate: GateResult, directory: Path) -> None:
    print(f"Result: {gate.status} (exit {gate.exit_code}).")
    for reason in gate.incomplete_reasons:
        print(f"  {reason}")
    print(f"Report: {directory / 'report.md'}", flush=True)


# --------------------------------------------------------------------------- what is evaluated


def _checkout_state(checkout: Path) -> tuple[str | None, bool | None]:
    """The commit of the checkout and whether it has uncommitted changes; None where git
    cannot say."""

    def git(*arguments: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", "-C", str(checkout), *arguments],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=_GIT_TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    changes = git("status", "--porcelain")
    return commit, None if changes is None else bool(changes)


def _plugin_version(plugin_directory: Path) -> str | None:
    try:
        manifest = json.loads(
            (plugin_directory / _PLUGIN_MANIFEST).read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None
    version = manifest.get("version") if isinstance(manifest, dict) else None
    return version if isinstance(version, str) else None
