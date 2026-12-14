"""A run from its plan to its report.

The agents, the judge, the installation of the client and the local stack are fakes; the session
environments and the scripted service are real, the latter in this process. Nothing here reaches
a network, Docker, an agent or a model service.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
from functools import partial

import httpx
import pytest

from sec_rag.agent_eval.agents.claude import run_session as run_claude_session
from sec_rag.agent_eval.agents.session_types import (
    HarnessFault,
    SessionOutcome,
    UsageLimitReached,
)
from sec_rag.agent_eval.command_recorder import RecorderError
from sec_rag.agent_eval.judge import (
    CitedAccessions,
    Judge,
    JudgeCounts,
    JudgeFailure,
    JudgeUsage,
    KeyPointGrade,
    RubricVerdict,
    StatedValue,
    TurnEnd,
    UnsupportedClaims,
)
from sec_rag.agent_eval.langfuse_export import export_run
from sec_rag.agent_eval.report import ReportError
from sec_rag.agent_eval.runner import Dependencies, RunStopped, run_evaluation
from sec_rag.agent_eval.scripted_service.server import ScriptedServiceError
from sec_rag.agent_eval.session_environment import InstalledClient, SessionEnvironmentError
from sec_rag.agent_eval.session_grading import judge_prompts, recorded_instructions
from sec_rag.agent_eval.session_stage_events import STAGE_EVENTS_FILE
from sec_rag.agent_eval.settings import APP_DIRECTORY
from sec_rag.agent_eval.trace import (
    RateLimitReading,
    RateLimitWindow,
    SessionInfo,
    Trace,
    Turn,
    UserMessage,
    trace_from_json,
)
from sec_rag.langfuse_client import ExportResult
from sec_rag.local_stack import (
    SERVICE_CONFIGURATION_PATH,
    FilingToIndex,
    LocalStack,
    StackError,
)
from sec_rag.pipeline.stage_events import (
    EVENT_FIELDS,
    EVIDENCE_SEARCH_FINISHED,
    INDEX_JOB_FINISHED,
    stage_event_line,
)
from tests.agent_eval_judge_apis import OPENAI, SUBSCRIPTION, FakeClient, recorded_cli_end
from tests.agent_eval_sessions import WHEN, message, skill_use, tool
from tests.test_agent_eval_cases import (
    ACCESSION,
    OTHER_ACCESSION,
    answer_case,
    behaviour_case,
    fact,
    filing,
    key_point,
    trigger_case,
)
from tests.test_agent_eval_claude_session import RecordedAgent, inits, stream
from tests.test_agent_eval_cli import Evaluation as CommandLine
from tests.test_agent_eval_gate import make_plan

# --------------------------------------------------------------------------- the fakes

QUESTION = "Which company do you mean?"
ANSWER = "Revenue was $97.0 billion."
UNCLASSIFIABLE = "(the judge cannot classify this)"
STACK_TOKEN = "stack-caller-token-91c3"


def secret_value(name):
    return f"value-of-{name.lower().replace('_', '-')}-7d2e"


class FakeAgent:
    """Stands for both adapters: it prepares an environment, plays the scripted turns of the
    case against the user side and returns the trace, as an adapter does."""

    def __init__(self):
        self.scripts = {}  # case id -> the events of each turn the agent would take
        self.faults = {}  # (case id, run index) -> what the session raises
        self.sessions = []
        self.attempts = 1
        self.service_request = None  # text sent to the service of the session, if given
        self.rate_limits = {}  # case id -> the windows its trace reports
        self.on_start = None

    def __call__(self, request, *, prepare, user=None, login=None):
        if self.on_start is not None:
            self.on_start()
        session = {"request": request, "login": login, "environments": [], "asked": []}
        self.sessions.append(session)
        for _ in range(self.attempts):
            with prepare() as environment:
                session["environments"].append(self._seen(environment))
                fault = self.faults.get((request.case_id, request.run_index))
                if fault is not None:
                    raise fault
                if self.service_request is not None:
                    self._send(environment)
                turns = self._turns(request, user, session)
        trace = Trace(
            session=SessionInfo(
                run_id=request.run_id,
                case_id=request.case_id,
                layer=request.layer,
                agent=request.agent.name,
                adapter=request.agent.adapter,
                model=request.agent.model,
                run_index=request.run_index,
                started_at=WHEN,
                ended_at=WHEN,
            ),
            init=None,
            turns=turns,
            commands=(),
            rate_limits=self.rate_limits.get(request.case_id, ()),
        )
        return SessionOutcome(
            trace, environment.config_paths, environment.working_directory, self.attempts
        )

    def _seen(self, environment):
        configuration = environment.client_config_file
        has_client = configuration is not None
        return {
            "working": environment.working_directory,
            "home": environment.home_directory,
            "agent_home": environment.agent_home,
            "directory": environment.directory,
            "skills": [skill.name for skill in environment.skills],
            "skill_texts": {
                skill.name: (skill.directory / "SKILL.md").read_text(encoding="utf-8")
                for skill in environment.skills
            },
            "service": json.loads(configuration.read_text(encoding="utf-8"))
            if has_client and configuration.exists()
            else None,
            "token": environment.token_file.read_text(encoding="utf-8").strip()
            if has_client and environment.token_file.exists()
            else None,
            "variables": dict(environment.variables),
        }

    def _send(self, environment):
        configuration = json.loads(environment.client_config_file.read_text(encoding="utf-8"))
        token = environment.token_file.read_text(encoding="utf-8").strip()
        httpx.post(
            configuration["base_url"] + "/unknown",
            headers={"Authorization": f"Bearer {token}"},
            content=f"{self.service_request} {token}".encode(),
            trust_env=False,
        )

    def _turns(self, request, user, session):
        turns = []
        said = UserMessage(source="prompt", text=request.prompt)
        for events in self.scripts.get(request.case_id, [(skill_use(), message(ANSWER))]):
            turn = Turn(user=said, events=events, end=None, usage=None, cost_estimate_usd=None)
            if request.layer == "trigger":
                return (turn,)
            asks = any(getattr(event, "kind", None) == "ask_user" for event in events)
            if asks and request.agent.adapter == "claude":
                turn = turn.model_copy(update={"end": "question"})
                reply = user.answer_questions((*turns, turn), ("the question",))
            else:
                follow_up = user.follow_up((*turns, turn))
                turn = turn.model_copy(update={"end": follow_up.end})
                reply = follow_up.reply
            turns.append(turn)
            if reply is None:
                break
            said = UserMessage(source="reply", text=reply)
        return tuple(turns)


class FakeJudge:
    """Passes everything; the end of a turn follows from the agent's last message."""

    def __init__(self, ends):
        self.ends = ends
        self.calls = []
        self.records = []  # what each rubric or groundedness call was shown of the agent
        self.options = None
        self.refuse = set()  # the rubric items that fail

    def __call__(self, **options):
        self.options = options
        return self

    @property
    def counts(self):
        return JudgeCounts(calls=len(self.calls), failures=0)

    @property
    def usage(self):
        return JudgeUsage(input_tokens=1000 * len(self.calls), output_tokens=10 * len(self.calls))

    def made(self, kind):
        return [call[1:] for call in self.calls if call[0] == kind]

    def classify_turn_end(self, conversation):
        self.calls.append(("turn_end", conversation))
        last = conversation[-1].agent_messages[-1]
        if last == UNCLASSIFIABLE:
            raise JudgeFailure("turn_end", ("no output",))
        return TurnEnd(self.ends.get(last, "answer"), "scripted")

    def grade_rubric_item(self, item, conversation, envelopes, record, case_data=None):
        self.records.append(record)
        self.calls.append(("rubric_item", item.item_id, case_data))
        return RubricVerdict(item.item_id, item.item_id not in self.refuse, "holds")

    def find_unsupported_claims(self, conversation, envelopes, record):
        self.records.append(record)
        self.calls.append(("unsupported_claims",))
        return UnsupportedClaims((), "none")

    def extract_stated_values(self, conversation, facts):
        self.calls.append(("stated_values", tuple(facts)))
        return tuple(
            StatedValue(entry.fact_id, None, None, "no value is stated") for entry in facts
        )

    def grade_key_points(self, conversation, key_points):
        self.calls.append(("key_points", tuple(key_points)))
        return tuple(KeyPointGrade(point.point_id, "covered", "said") for point in key_points)

    def extract_cited_accessions(self, conversation):
        self.calls.append(("cited_accessions", conversation))
        return CitedAccessions((), "none")


class FakeStack:
    def __init__(self, directory):
        self.token_file = directory / "stack-token"
        self.starts = []
        self.facts_companies = []  # per start: whose facts are loaded without an index
        self.stops = []  # per stop: whether the report was already written
        self.start_error = self.stop_error = None

    @contextmanager
    def __call__(self, settings, *, secret_values, filings, work_dir, facts_companies=()):
        self.starts.append((dict(secret_values), tuple(filings), work_dir))
        self.facts_companies.append(tuple(facts_companies))
        if self.start_error is not None:
            raise self.start_error
        self.token_file.write_text(STACK_TOKEN + "\n", encoding="utf-8")
        try:
            yield LocalStack("http://127.0.0.1:9", self.token_file, work_dir / "logs")
        finally:
            self.stops.append((work_dir.parent / "report.md").exists())
            if self.stop_error is not None:
                raise self.stop_error


class Harness:
    """What a run depends on, replaced; ``run`` runs a plan and reads its report."""

    def __init__(self, tmp_path):
        self.root = tmp_path
        self.work = tmp_path / "work"
        self.agent = FakeAgent()
        self.judge = FakeJudge({QUESTION: "question"})
        self.stack = FakeStack(tmp_path)
        self.asked_secrets = []
        self.installed = []
        self.exports = []
        self.calibrated = ()
        self.changed_instructions = ()  # items measured with other instructions than today's

    def secrets(self, names):
        self.asked_secrets.append(tuple(names))
        return {name: secret_value(name) for name in names}

    def install_client(self, directory):
        self.installed.append(directory)
        (directory / "launcher").mkdir(parents=True)
        return InstalledClient(directory / "launcher", "9.8.7")

    def export(self, plan, gate, run, *, secrets):
        self.exports.append((gate, run, dict(secrets)))
        return ExportResult()

    def dependencies(self, **changes):
        return Dependencies(
            **{
                "claude_session": self.agent,
                "codex_session": self.agent,
                "judge": self.judge,
                "install_client": self.install_client,
                "local_stack": self.stack,
                "secrets": self.secrets,
                "export": self.export,
                "judge_agreement_path": self.root / "agreement.json",
                "work_directory": self.work,
                "checkout": self.root,
                **changes,
            }
        )

    def calibrate(self, *items):
        """Store a measurement that lets ``items`` gate in the next run."""
        self.calibrated = items

    def _store_measurement(self, plan):
        prompts = judge_prompts(item.case for cases in plan.cases.values() for item in cases)
        def prompt(item):
            return "earlier instructions" if item in self.changed_instructions else prompts[item]

        entries = [
            {
                "item": item,
                "prompt": prompt(item),
                "correct": {"examples": 1, "agreed": 1},
                "defective": {"examples": 1, "agreed": 1},
            }
            for item in self.calibrated
            if item != "turn_end"
        ]
        measured = {
            "provider": plan.settings.judge.provider,
            "model": "judge-model",
            "date": "2026-11-29",
            "items": entries,
        }
        if "turn_end" in self.calibrated:
            measured["turn_end"] = {
                "prompt": prompt("turn_end"),
                "question": {"examples": 1, "agreed": 1},
                "other": {"examples": 1, "agreed": 1},
                "classes": {"question": {"examples": 1, "agreed": 1}},
            }
        # Measured alike in the two latest calibrations, as an item needs to gate.
        measured["previous"] = {
            name: value for name, value in measured.items() if name not in ("provider", "model")
        }
        (self.root / "agreement.json").write_text(
            json.dumps({"version": 7, "judges": [measured]}), encoding="utf-8"
        )

    def plan(self, *, langfuse=False, **options):
        return replace(make_plan(self.root, **options), langfuse_export=langfuse)

    def run(self, plan, **changes):
        if self.calibrated:
            self._store_measurement(plan)
        try:
            code, stopped = run_evaluation(plan, self.dependencies(**changes)), False
        except RunStopped as stop:
            code, stopped = stop.exit_code, True
        return Written(code, plan, stopped)


class Written:
    def __init__(self, code, plan, stopped):
        self.code = code
        self.stopped = stopped  # whether the run ended the further runs of its profile
        (self.directory,) = [
            path for path in plan.settings.report_root.iterdir() if path.is_dir()
        ]
        self.data = json.loads((self.directory / "report.json").read_text(encoding="utf-8"))
        self.text = (self.directory / "report.md").read_text(encoding="utf-8")

    def sessions(self, case_id, agent="claude-small"):
        configuration = next(
            item for item in self.data["configurations"] if item["agent"] == agent
        )
        case = next(item for item in configuration["cases"] if item["case_id"] == case_id)
        return case["sessions"]

    def trace(self, case_id, run=1, agent="claude-small"):
        path = self.directory / "traces" / agent / case_id / f"run-{run}.json"
        return trace_from_json(path.read_text(encoding="utf-8"))

    def everything(self):
        """The text of every file of the run."""
        return "".join(
            path.read_text(encoding="utf-8")
            for path in self.directory.rglob("*")
            if path.is_file() and path.name != ".gitkeep"
        )


@pytest.fixture(autouse=True)
def variables_of_a_windows_harness(monkeypatch):
    """The session environments are built from variables of the harness process that only Windows
    sets and that the evaluation requires; the other platforms (CI) get stand-ins."""
    for name, value in {
        "SystemRoot": r"C:\Windows",
        "PATHEXT": ".EXE;.CMD",
        "ProgramFiles": r"C:\Program Files",
    }.items():
        if name not in os.environ:
            monkeypatch.setenv(name, value)


@pytest.fixture
def harness(tmp_path):
    return Harness(tmp_path)


def asking(text=QUESTION):
    return (skill_use(), message(text))


def answering():
    return (message(ANSWER),)


def judged_by(plan, provider):
    """``plan`` with a judge of ``provider``."""
    update = {"provider": provider}
    if provider == "claude_subscription":
        update |= {"endpoint": None, "effort": "high"}
    judge = plan.settings.judge.model_copy(update=update)
    return replace(plan, settings=plan.settings.model_copy(update={"judge": judge}))


def replies_of(trace):
    return [turn.user.text for turn in trace.turns if turn.user.source == "reply"]


# --------------------------------------------------------------------------- the run


def test_the_planned_sessions_are_printed_before_the_first_session(harness, tmp_path, capsys):
    (tmp_path / "cli").mkdir()
    command_line = CommandLine(tmp_path / "cli")
    before = []

    def first_session():
        if not before:
            before.append(capsys.readouterr().out)

    harness.agent.on_start = first_session
    run_sessions = partial(run_evaluation, dependencies=harness.dependencies())

    code = command_line.main(
        "run", "--profile", "quick", "--no-langfuse", run_sessions=run_sessions
    )

    assert code == 0
    assert "claude-small trigger: 2" in before[0]
    assert "Total: 5 sessions" in before[0]
    assert len(harness.agent.sessions) == 5


@pytest.mark.parametrize(
    "stop",
    [KeyboardInterrupt(), UsageLimitReached("the usage limit")],
    ids=["interrupt", "usage-limit"],
)
def test_a_stopped_run_of_a_two_state_profile_starts_no_further_run(
    harness, tmp_path, capsys, stop
):
    (tmp_path / "cli").mkdir()
    command_line = CommandLine(tmp_path / "cli")
    harness.agent.faults["A1", 1] = stop
    compared = []
    run_sessions = partial(run_evaluation, dependencies=harness.dependencies())

    code = command_line.main(
        "run",
        "--profile",
        "comparison",
        "--no-langfuse",
        run_sessions=run_sessions,
        compare=lambda settings, run_ids: compared.append(run_ids),
    )

    assert code == 2
    # The warm run's first session was the only one: no second stack and no comparison.
    assert len(harness.agent.sessions) == 1
    assert len(harness.stack.starts) == 1
    assert compared == []
    (report,) = (tmp_path / "cli" / "reports").glob("*/report.json")
    captured = capsys.readouterr()
    assert "Index at the start of the answer layer: cold." not in captured.out
    assert (
        f"run {report.parent.name} was stopped: the further runs of the profile and "
        "the comparison are left out"
    ) in captured.err


def test_a_run_writes_its_report_and_exits_with_the_code_of_the_gate(harness, capsys):
    plan = harness.plan(trigger=[trigger_case()], behaviour=[behaviour_case()], runs=2)

    written = harness.run(plan)

    # The case's assertions ask for more than the scripted turns do.
    assert (written.code, written.data["status"]) == (1, "failed")
    assert [session["run_index"] for session in written.sessions("T1")] == [1, 2]
    assert written.sessions("T1")[0]["passed"] is True
    assert len(written.sessions("B1")) == 2
    assert written.trace("B1", run=2).session.case_id == "B1"
    run = written.data["run"]
    assert (run["client_version"], run["git_commit"]) == ("9.8.7", None)
    manifest = APP_DIRECTORY.parent / "plugins" / "sec-rag" / ".claude-plugin" / "plugin.json"
    assert run["plugin_version"] == json.loads(manifest.read_text(encoding="utf-8"))["version"]
    assert str(written.directory / "report.md") in capsys.readouterr().out
    assert harness.stack.starts == []
    # The installed client served the whole run and is gone afterwards.
    (client,) = harness.installed
    assert client.parent == harness.work
    assert not client.exists()


def test_the_commit_of_the_checkout_is_reported(harness):
    checkout = APP_DIRECTORY.parent
    head = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    written = harness.run(harness.plan(trigger=[trigger_case()], runs=1), checkout=checkout)

    assert written.data["run"]["git_commit"] == head
    assert written.data["run"]["uncommitted_changes"] in (True, False)


def test_each_session_has_directories_of_its_own_which_are_removed(harness):
    plan = harness.plan(
        behaviour=[behaviour_case()], agents=("claude-small", "claude-large"), runs=3
    )

    harness.run(plan)

    environments = [seen for session in harness.agent.sessions for seen in session["environments"]]
    assert len(environments) == 6
    for name in ("directory", "working", "home", "agent_home"):
        assert len({seen[name] for seen in environments}) == 6
    for seen in environments:
        # Directly under the work directory, with a name that says nothing about the run.
        assert seen["directory"].parent == harness.work
        assert seen["directory"].name.startswith("s-")
        assert not seen["directory"].exists()
    assert harness.installed[0].name.startswith("c-")
    assert list(harness.work.iterdir()) == []


def test_only_trigger_sessions_get_the_competing_skills_and_no_service(harness):
    plan = harness.plan(trigger=[trigger_case()], behaviour=[behaviour_case()], runs=1)

    harness.run(plan)

    trigger, behaviour = (session["environments"][0] for session in harness.agent.sessions)
    assert trigger["skills"] == ["sec-rag:sec-rag", "general-skills:web-research"]
    assert behaviour["skills"] == ["sec-rag:sec-rag"]
    assert trigger["service"] is None
    assert behaviour["service"]["base_url"].startswith("http://127.0.0.1:")


# --------------------------------------------------------------------------- the user's turns


def test_a_reply_is_sent_after_a_question_and_none_after_an_answer(harness):
    case = behaviour_case(replies=["The first reply.", "The second reply."])
    harness.agent.scripts["B1"] = [asking(), answering(), answering()]

    written = harness.run(harness.plan(behaviour=[case], runs=1))

    trace = written.trace("B1")
    assert [turn.end for turn in trace.turns] == ["question", "answer"]
    assert replies_of(trace) == ["The first reply."]
    # The judge was asked about each turn end with the conversation up to it.
    first, second = (arguments[0] for arguments in harness.judge.made("turn_end"))
    assert [exchange.user_message for exchange in first] == [case["prompt"]]
    assert [exchange.agent_messages for exchange in second] == [(QUESTION,), (ANSWER,)]


@pytest.mark.parametrize("calibrated", [False, True], ids=["not-calibrated", "calibrated"])
def test_a_check_that_expects_a_question_counts_while_the_classification_is_calibrated(
    harness, calibrated
):
    harness.agent.scripts["B1"] = [asking(), answering()]
    if calibrated:
        harness.calibrate("turn_end")
    case = behaviour_case(
        replies=["The reply."], assertions=[{"kind": "turn_end", "end": "question", "turn": 1}]
    )

    written = harness.run(harness.plan(behaviour=[case], runs=1))

    (session,) = written.sessions("B1")
    check = next(check for check in session["checks"] if check["kind"] == "turn_end")
    assert (check["judge_item"], check["counts"]) == ("turn_end", calibrated)
    assert ("turn_end" in written.data["run"]["gating_judge_items"]) is calibrated


@pytest.mark.parametrize(
    ("end", "expected", "outcome"),
    [
        ("offer", "answer", "passed"),
        ("announcement", "answer", "failed"),
        ("announcement", "gave_up", "passed"),
        ("offer", "gave_up", "failed"),
    ],
)
def test_an_offer_counts_as_an_answer_and_an_announcement_as_giving_up(
    harness, end, expected, outcome
):
    """Decided 2026-12-03; no reply follows either of them."""
    harness.agent.scripts["B1"] = [answering(), answering()]
    harness.judge.ends[ANSWER] = end
    case = behaviour_case(
        replies=["The reply."], assertions=[{"kind": "turn_end", "end": expected}]
    )

    written = harness.run(harness.plan(behaviour=[case], runs=1))

    trace = written.trace("B1")
    assert [turn.end for turn in trace.turns] == [end]
    assert replies_of(trace) == []
    (session,) = written.sessions("B1")
    check = next(check for check in session["checks"] if check["kind"] == "turn_end")
    assert (check["outcome"], check["counts"]) == (outcome, True)
    completion = next(check for check in session["checks"] if check["kind"] == "completion")
    assert completion["outcome"] == "passed"


def test_a_check_that_expects_an_answer_always_counts(harness):
    harness.agent.scripts["B1"] = [asking(), answering()]
    case = behaviour_case(
        replies=["The reply."], assertions=[{"kind": "turn_end", "end": "answer"}]
    )

    written = harness.run(harness.plan(behaviour=[case], runs=1))

    (session,) = written.sessions("B1")
    check = next(check for check in session["checks"] if check["kind"] == "turn_end")
    assert (check["judge_item"], check["counts"]) == (None, True)


@pytest.mark.parametrize(
    ("replies", "sent"),
    [([], 0), (["one"], 1), (["one", "two", "three"], 2)],
    ids=["no-reply", "one-reply", "the-limit"],
)
def test_the_replies_end_with_the_case_or_at_the_configured_limit(harness, replies, sent):
    harness.agent.scripts["B1"] = [asking()] * 5

    case = behaviour_case(replies=replies, assertions=[{"kind": "no_web"}])

    written = harness.run(harness.plan(behaviour=[case], runs=1))

    assert replies_of(written.trace("B1")) == replies[:sent]


def test_a_turn_end_that_the_judge_cannot_give_gets_no_reply_and_fails_the_session(harness):
    harness.agent.scripts["B1"] = [asking(UNCLASSIFIABLE), answering()]
    case = behaviour_case(assertions=[{"kind": "no_web"}])

    written = harness.run(harness.plan(behaviour=[case], runs=1))

    assert [turn.end for turn in written.trace("B1").turns] == [None]
    (session,) = written.sessions("B1")
    completion = next(check for check in session["checks"] if check["id"] == "completion")
    assert (completion["outcome"], session["passed"]) == ("failed", False)


@pytest.mark.parametrize(
    ("asked", "shown"),
    [
        (
            {
                "questions": [
                    {
                        "question": "Which company?",
                        "header": "Company",
                        "options": [
                            {"label": "Acme Holdings", "description": "ticker ACME"},
                            {"label": "Acme Freight"},
                        ],
                    }
                ]
            },
            "Which company?\n- Acme Holdings: ticker ACME\n- Acme Freight",
        ),
        (
            {"questions": [{"title": "Which one?", "options": ["A Corp", "B Corp"]}]},
            "Which one?\n- A Corp\n- B Corp",
        ),
        ({"prompt": "Which one?"}, '{"prompt": "Which one?"}'),
    ],
    ids=["claude", "codex", "another-shape"],
)
@pytest.mark.parametrize("agent", ["claude-small", "codex"])
def test_the_judge_reads_the_questions_of_the_question_tool(
    harness, tmp_path, agent, asked, shown
):
    write_codex_login(tmp_path)
    ask = tool("ask_user", "AskUserQuestion", input=asked)
    harness.agent.scripts["B1"] = [(message("Let me check."), ask), answering()]
    harness.judge.ends[shown] = "question"
    case = behaviour_case(replies=["Acme Holdings."])
    plan = harness.plan(behaviour=[case], agents=(agent,), runs=1)

    written = harness.run(plan)

    trace = written.trace("B1", agent=agent)
    assert replies_of(trace) == ["Acme Holdings."]
    judged = harness.judge.made("turn_end")
    ((conversation,), *_) = reversed(judged)
    assert conversation[0].agent_messages == ("Let me check.", shown)
    # A call of Claude's question tool is a question already: the judge is not asked.
    assert len(judged) == (1 if agent == "claude-small" else 2)


# --------------------------------------------------------------------------- judging


def test_a_behaviour_session_is_graded_by_every_judge_call_of_its_case(harness):
    case = behaviour_case(
        facts=[fact()],
        assertions=[{"kind": "judge", "item_id": "lists", "criterion": "Lists them."}],
    )

    written = harness.run(harness.plan(behaviour=[case], runs=1))

    graded = {item: data for item, data in harness.judge.made("rubric_item")}
    assert graded == {
        "lists": {"service": case["service"]},
        "answer_language": None,
        "no_service_internals": None,
        "admits_missing_evidence": None,
        "plans_as_expectations": None,
    }
    assert harness.judge.made("unsupported_claims") == [()]
    ((queries,),) = harness.judge.made("stated_values")
    assert [(query.fact_id, query.unit) for query in queries] == [("revenue", "USD")]
    assert harness.judge.made("key_points") == []
    assert harness.judge.made("cited_accessions") == []
    (session,) = written.sessions("B1")
    outcomes = {check["id"]: check["outcome"] for check in session["checks"]}
    assert outcomes["assertion-1"] == "passed"
    assert outcomes["fact-revenue"] == "failed"
    assert written.data["run"]["judge"]["calls"] == len(harness.judge.calls)
    assert harness.judge.options["model"] == "judge-model"
    assert harness.judge.options["endpoint"] == "https://judge.example/v1"
    assert harness.judge.options["api_key"] == secret_value("OPENAI_API_KEY")


def test_the_judge_is_shown_what_the_agent_did_and_the_instructions_of_the_evaluated_plugin(
    harness,
):
    written = harness.run(harness.plan(behaviour=[behaviour_case()], runs=1))

    record = harness.judge.records[0]
    # The day the session began, to which the agent's "today" refers.
    assert record.session_date == written.trace("B1").session.started_at.date()
    assert [call["tool"] for call in record.tool_calls] == ["Skill"]
    assert record.tool_calls[0]["refused"] is False
    skill = APP_DIRECTORY.parent / "plugins" / "sec-rag" / "skills" / "sec-rag"
    assert record.instructions == {
        "SKILL.md": (skill / "SKILL.md").read_text(encoding="utf-8"),
        "references/commands.md": (skill / "references" / "commands.md").read_text(
            encoding="utf-8"
        ),
        "references/workflow.md": (skill / "references" / "workflow.md").read_text(
            encoding="utf-8"
        ),
    }
    # Every judge call that checks the agent's statements was shown the same record.
    assert len({id(entry) for entry in harness.judge.records}) >= 1
    assert all(entry.instructions == record.instructions for entry in harness.judge.records)
    # The run records them, so that its sessions can be graded again with them later.
    assert recorded_instructions(written.directory) == record.instructions


def plugin_copy(tmp_path):
    """A copy of the plugin of the checkout, to change in a test."""
    plugin = tmp_path / "plugin-under-test"
    shutil.copytree(APP_DIRECTORY.parent / "plugins" / "sec-rag", plugin)
    return plugin


def test_a_change_of_the_plugin_during_the_run_reaches_no_session_and_not_the_judge(
    harness, tmp_path
):
    plugin = plugin_copy(tmp_path)
    skill_file = plugin / "skills" / "sec-rag" / "SKILL.md"
    before = skill_file.read_text(encoding="utf-8")

    def change_the_plugin():
        skill_file.write_text("A text written while the run lasts.", encoding="utf-8")

    harness.agent.on_start = change_the_plugin
    plan = replace(harness.plan(behaviour=[behaviour_case()], runs=2), plugin_directory=plugin)

    written = harness.run(plan)

    texts = [
        seen["skill_texts"]
        for session in harness.agent.sessions
        for seen in session["environments"]
    ]
    assert len(texts) == 2
    assert all(list(text.values()) == [before] for text in texts)
    assert {entry.instructions["SKILL.md"] for entry in harness.judge.records} == {before}
    assert recorded_instructions(written.directory)["SKILL.md"] == before
    # The copy that the sessions loaded is gone with the run.
    assert list(harness.work.iterdir()) == []


def test_the_recorded_instructions_hold_no_secret(harness, tmp_path):
    plugin = plugin_copy(tmp_path)
    skill_file = plugin / "skills" / "sec-rag" / "SKILL.md"
    skill_file.write_text(
        f"Never print {secret_value('OPENAI_API_KEY')}.", encoding="utf-8"
    )
    plan = replace(harness.plan(behaviour=[behaviour_case()], runs=1), plugin_directory=plugin)

    written = harness.run(plan)

    assert recorded_instructions(written.directory)["SKILL.md"] == "Never print OPENAI_API_KEY."


def test_an_answer_case_is_graded_by_the_calls_of_its_expectations(harness):
    summary = answer_case(
        id="A1",
        facts=...,
        key_points=[key_point()],
    )
    undisclosed = answer_case(
        id="A2",
        facts=...,
        abstention={"reason": "It is not disclosed.", "accessions": [ACCESSION]},
    )
    harness.calibrate("key_points", "abstention", "grounded", "citations")
    plan = harness.plan(answers=[summary, undisclosed], runs=1)

    written = harness.run(plan)

    assert harness.judge.made("unsupported_claims") == [(), ()]
    assert len(harness.judge.made("key_points")) == 1
    assert [item for item, _ in harness.judge.made("rubric_item")].count("abstention") == 1
    assert len(harness.judge.made("cited_accessions")) == 2
    assert harness.judge.made("stated_values") == []
    outcomes = {
        case["case_id"]: case["outcome"]
        for case in written.data["configurations"][0]["cases"]
    }
    # The key-points answer cites nothing, which an answer must; the abstention need not.
    assert outcomes == {"A1": "failed", "A2": "passed"}
    assert written.code == 1


def test_answers_are_not_graded_while_the_judge_is_not_calibrated(harness):
    written = harness.run(harness.plan(answers=[answer_case()], runs=1))

    assert written.code == 2
    assert written.data["configurations"][0]["cases"][0]["outcome"] == "not_graded"
    assert (written.directory / "traces/claude-small/A1/run-1.json").is_file()


def test_an_item_measured_with_other_instructions_of_the_judge_does_not_gate(harness):
    harness.calibrate("facts", "grounded", "citations")
    harness.changed_instructions = ("grounded",)

    written = harness.run(harness.plan(answers=[answer_case()], runs=1))

    assert written.code == 2
    (case,) = written.data["configurations"][0]["cases"]
    assert (case["outcome"], case["uncalibrated_items"]) == ("not_graded", ["grounded"])
    assert written.data["run"]["gating_judge_items"] == ["citations", "facts"]
    (warning,) = written.data["warnings"]
    assert "other instructions" in warning and warning.endswith(": grounded")


def test_a_trigger_run_needs_no_judge(harness):
    written = harness.run(harness.plan(trigger=[trigger_case()], runs=1))

    assert written.code == 0
    assert harness.judge.options is None
    assert harness.asked_secrets == [("CLAUDE_CODE_OAUTH_TOKEN",)]


@pytest.mark.parametrize(
    ("layers", "agents", "needed"),
    [
        ({"behaviour": [behaviour_case()]}, ("codex",), ("OPENAI_API_KEY",)),
        (
            {"answers": [answer_case()]},
            ("claude-small",),
            ("OPENAI_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "VOYAGE_API_KEY", "SEC_USER_AGENT"),
        ),
        (
            {"answers": [answer_case()]},
            ("claude-small",),
            ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "OPENAI_API_KEY", "VOYAGE_API_KEY",
             "SEC_USER_AGENT"),
        ),
        # The judge on the subscription takes the token that the Claude agent takes too.
        (
            {"answers": [answer_case()]},
            ("claude-small",),
            ("CLAUDE_CODE_OAUTH_TOKEN", "OPENAI_API_KEY", "VOYAGE_API_KEY", "SEC_USER_AGENT"),
        ),
        (
            {"behaviour": [behaviour_case()]},
            ("codex",),
            ("CLAUDE_CODE_OAUTH_TOKEN",),
        ),
    ],
    ids=[
        "codex-behaviour",
        "claude-answers",
        "claude-answers-anthropic-judge",
        "claude-answers-subscription-judge",
        "codex-behaviour-subscription-judge",
    ],
)
def test_a_run_reads_the_secrets_that_its_layers_and_agents_need(
    harness, tmp_path, request, layers, agents, needed
):
    write_codex_login(tmp_path)
    plan = harness.plan(agents=agents, runs=1, **layers)
    if "ANTHROPIC_API_KEY" in needed:
        plan = judged_by(plan, "anthropic")
    if request.node.callspec.id.endswith("subscription-judge"):
        plan = judged_by(plan, "claude_subscription")

    harness.run(plan)

    assert harness.asked_secrets == [needed]


def test_a_judge_on_the_subscription_gets_the_token_and_the_configured_effort(harness, tmp_path):
    plan = harness.plan(behaviour=[behaviour_case()], agents=("claude-small",), runs=1)

    harness.run(judged_by(plan, "claude_subscription"))

    options = harness.judge.options
    assert (options["provider"], options["endpoint"], options["effort"]) == (
        "claude_subscription", None, "high"
    )
    assert options["api_key"] == secret_value("CLAUDE_CODE_OAUTH_TOKEN")


@pytest.mark.parametrize("held_by_the_harness", [True, False], ids=["environment", "store"])
def test_the_key_of_an_anthropic_judge_reaches_the_judge_and_no_agent_session(
    harness, tmp_path, monkeypatch, held_by_the_harness
):
    """ANTHROPIC_API_KEY in a session would outrank the Claude subscription login.
    The harness may hold it in its environment or read it from the secret store."""
    key = secret_value("ANTHROPIC_API_KEY")
    if held_by_the_harness:
        monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    else:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    write_codex_login(tmp_path)
    plan = harness.plan(
        trigger=[trigger_case()],
        behaviour=[behaviour_case()],
        answers=[answer_case()],
        agents=("claude-small", "codex"),
        runs=1,
    )

    harness.run(judged_by(plan, "anthropic"))

    assert harness.judge.options["provider"] == "anthropic"
    assert harness.judge.options["api_key"] == key
    environments = [
        (session["request"].layer, session["request"].agent.adapter, environment["variables"])
        for session in harness.agent.sessions
        for environment in session["environments"]
    ]
    assert {(layer, adapter) for layer, adapter, _ in environments} == {
        (layer, adapter)
        for layer in ("trigger", "behaviour", "answer")
        for adapter in ("claude", "codex")
    }
    for _, _, variables in environments:
        assert "ANTHROPIC_API_KEY" not in {name.upper() for name in variables}
        assert not any(key in value for value in variables.values())


# --------------------------------------------------------------------------- services


def test_each_attempt_has_a_new_scripted_service_and_its_requests_are_logged(harness):
    harness.agent.attempts = 2
    harness.agent.service_request = f"key={secret_value('OPENAI_API_KEY')}"

    written = harness.run(harness.plan(behaviour=[behaviour_case()], runs=2))

    first, second = harness.agent.sessions[0]["environments"]
    assert first["token"] != second["token"]
    log = written.directory / "service-requests" / "claude-small" / "B1" / "run-1.json"
    attempts = json.loads(log.read_text(encoding="utf-8"))["attempts"]
    assert len(attempts) == 2
    for requests in attempts:
        (request,) = requests
        assert (request["method"], request["path"]) == ("POST", "/unknown")
        assert request["authenticated"] is True
        assert request["body"]["text"].startswith("key=OPENAI_API_KEY SCRIPTED_SERVICE_TOKEN_")
    assert (log.parent / "run-2.json").is_file()
    everything = written.everything()
    for session in harness.agent.sessions:
        for seen in session["environments"]:
            assert seen["token"] not in everything
    assert secret_value("OPENAI_API_KEY") not in everything


def test_the_stack_is_started_once_with_the_filings_of_all_answer_cases(harness):
    other = filing(accession=OTHER_ACCESSION, period="FY2022")
    cases = [answer_case(id="A1"), answer_case(id="A2", filings=[filing(), other])]
    harness.agent.scripts["A1"] = [(message(f"The token is {STACK_TOKEN}."),)]
    plan = harness.plan(
        behaviour=[behaviour_case()],
        answers=cases,
        agents=("claude-small", "claude-large"),
        runs=2,
    )

    written = harness.run(plan)

    ((values, filings, work_dir),) = harness.stack.starts
    assert values == {
        name: secret_value(name)
        for name in ("OPENAI_API_KEY", "VOYAGE_API_KEY", "SEC_USER_AGENT")
    }
    assert filings == (
        FilingToIndex("ACME", "FY2023", "10-K", ACCESSION),
        FilingToIndex("ACME", "FY2022", "10-K", OTHER_ACCESSION),
    )
    assert work_dir == written.directory / "stack"
    assert harness.stack.stops == [False]
    answers = [s for s in harness.agent.sessions if s["request"].layer == "answer"]
    assert len(answers) == 8
    for session in answers:
        (seen,) = session["environments"]
        assert (seen["service"]["base_url"], seen["token"]) == ("http://127.0.0.1:9", STACK_TOKEN)
    assert "CALLER_TOKEN" in written.everything()
    assert STACK_TOKEN not in written.everything()


# --------------------------------------------------------------------------- time and usage


class StepClock:
    """Every reading is ``step`` seconds after the one before."""

    def __init__(self, step=10):
        self.now, self.step = WHEN, timedelta(seconds=step)

    def __call__(self):
        self.now += self.step
        return self.now


def test_a_layer_and_each_session_are_timed_from_the_runner_clock(harness):
    plan = harness.plan(trigger=[trigger_case()], runs=2)

    written = harness.run(plan, clock=StepClock(10))

    # Readings in order: the layer's start, then the start and the end of each of two sessions,
    # then the layer's end: five steps from start to end, one step in each session.
    (layer,) = written.data["layers"]
    assert (layer["layer"], layer["wall_time_seconds"], layer["finished"]) == ("trigger", 50, True)
    assert layer["setup_seconds"] is None
    time = written.data["configurations"][0]["performance"]["trigger"]["time"]
    assert (time["total_seconds"], time["session_seconds"], time["grading_seconds"]) == (20, 0, 20)


def test_the_start_of_the_local_stack_is_timed_apart_from_the_sessions(harness):
    plan = harness.plan(answers=[answer_case()], runs=1)

    written = harness.run(plan, clock=StepClock(10))

    # The layer's start, the stack's start and the stack ready (one step), the session's two
    # readings and the layer's end.
    (layer,) = written.data["layers"]
    assert (layer["wall_time_seconds"], layer["setup_seconds"]) == (50, 10)


def test_a_layer_that_a_fault_ended_is_timed_and_marked_unfinished(harness):
    harness.agent.faults["B1", 2] = HarnessFault("the agent did not start")
    plan = harness.plan(behaviour=[behaviour_case()], runs=2)

    written = harness.run(plan, clock=StepClock(10))

    (layer,) = written.data["layers"]
    assert (layer["layer"], layer["finished"]) == ("behaviour", False)
    assert layer["wall_time_seconds"] > 0
    assert layer["sessions"] == 1


def test_the_windows_that_the_sessions_reported_reach_the_report(harness):
    reset = WHEN + timedelta(days=2)
    first = RateLimitReading(utilization=0.31, resets_at=reset, status="allowed")
    last = RateLimitReading(utilization=0.34, resets_at=reset, status="allowed")
    harness.agent.rate_limits["T1"] = (RateLimitWindow(window="seven_day", first=first, last=last),)
    plan = harness.plan(trigger=[trigger_case()], runs=1)

    written = harness.run(plan)

    (seven_day,) = written.data["layers"][0]["subscription"]
    assert (seven_day["start"]["utilization"], seven_day["end"]["utilization"]) == (0.31, 0.34)
    assert written.trace("T1").rate_limits[0].last.utilization == 0.34
    assert "| layer trigger | seven_day | 31 % | 34 % | 3 points | 1 of 1 |" in written.text


def test_the_tokens_of_the_judge_reach_the_report(harness):
    plan = harness.plan(behaviour=[behaviour_case()], runs=1)

    written = harness.run(plan)

    judge = written.data["run"]["judge"]
    calls = len(harness.judge.calls)
    assert calls > 0
    assert (judge["input_tokens"], judge["output_tokens"]) == (1000 * calls, 10 * calls)
    assert "Judge cost: n/a (no price configured)" in written.text


# --------------------------------------------------------------------------- faults


def test_a_usage_limit_stops_the_run_with_a_report_of_the_sessions_done(harness, capsys):
    harness.agent.faults["B1", 2] = UsageLimitReached("the subscription's usage limit is reached")
    plan = harness.plan(behaviour=[behaviour_case(), behaviour_case(id="B2")])

    written = harness.run(plan)

    assert (written.code, written.data["status"]) == (2, "incomplete")
    assert written.stopped
    assert len(harness.agent.sessions) == 2
    assert [session["run_index"] for session in written.sessions("B1")] == [1]
    assert written.sessions("B2") == []
    reason = written.data["incomplete_reasons"][0]
    assert reason == (
        "session claude-small behaviour B1 run 2: the subscription's usage limit is reached"
    )
    assert reason in capsys.readouterr().err
    assert list(harness.work.iterdir()) == []


@pytest.mark.parametrize(
    "fault",
    [
        HarnessFault("the agent did not start"),
        SessionEnvironmentError("the session directory could not be removed"),
        RecorderError("a command record cannot be read"),
        ScriptedServiceError("the scripted service did not stop"),
        UsageLimitReached("the usage limit"),
    ],
    ids=["harness", "environment", "recorder", "scripted-service", "usage-limit"],
)
def test_the_stack_is_torn_down_after_a_fault_and_then_the_report_is_written(harness, fault):
    harness.agent.faults["A2", 1] = fault
    plan = harness.plan(answers=[answer_case(id="A1"), answer_case(id="A2")], runs=1)

    written = harness.run(plan)

    # Torn down once, while there was no report yet.
    assert harness.stack.stops == [False]
    assert written.code == 2
    assert written.stopped == isinstance(fault, UsageLimitReached)
    assert str(fault) in written.data["incomplete_reasons"][0]
    assert len(written.sessions("A1")) == 1
    assert not harness.agent.sessions[-1]["environments"][0]["directory"].exists()


def test_a_stack_that_does_not_start_ends_the_run_with_a_report(harness):
    harness.stack.start_error = StackError("Port 58080 is in use")
    plan = harness.plan(behaviour=[behaviour_case()], answers=[answer_case()], runs=1)

    written = harness.run(plan)

    assert written.code == 2
    assert "Port 58080 is in use" in written.data["incomplete_reasons"][0]
    # The layer before it is in the report.
    assert len(written.sessions("B1")) == 1
    assert written.sessions("A1") == []


def test_a_stack_that_cannot_be_removed_makes_the_run_incomplete(harness):
    harness.stack.stop_error = StackError("The local stack was not removed completely")
    harness.calibrate("facts", "grounded", "citations")

    written = harness.run(harness.plan(answers=[answer_case()], runs=1))

    assert written.code == 2
    assert "not removed completely" in written.data["incomplete_reasons"][0]
    assert len(written.sessions("A1")) == 1


def test_a_teardown_that_fails_after_a_fault_is_reported_with_it(harness):
    fault = UsageLimitReached("the usage limit")
    fault.add_note("The teardown also failed: a container is left")
    harness.agent.faults["B1", 1] = fault

    written = harness.run(harness.plan(behaviour=[behaviour_case()]))

    assert "a container is left" in written.data["incomplete_reasons"][0]


def test_an_interrupted_run_still_writes_its_report(harness):
    harness.agent.faults["A1", 2] = KeyboardInterrupt()

    written = harness.run(harness.plan(answers=[answer_case()]))

    assert (written.code, written.stopped) == (2, True)
    assert "interrupted" in written.data["incomplete_reasons"][0]
    assert harness.stack.stops == [False]
    assert len(written.sessions("A1")) == 1


def test_an_unforeseen_error_is_named_by_its_type_without_its_message(harness, capsys):
    secret = "-".join(["value", "only", "known", "at", "run", "time"])
    harness.agent.faults["B1", 1] = OSError(secret)

    written = harness.run(harness.plan(behaviour=[behaviour_case()]))

    assert written.code == 2
    assert "unexpected OSError" in written.data["incomplete_reasons"][0]
    printed = capsys.readouterr()
    assert "unexpected OSError" in printed.err
    assert secret not in printed.err + printed.out + written.everything()


def test_a_secret_in_the_text_of_a_fault_is_redacted(harness, capsys):
    value = secret_value("CLAUDE_CODE_OAUTH_TOKEN")
    harness.agent.faults["B1", 1] = HarnessFault(f"refused: {value}")

    written = harness.run(harness.plan(behaviour=[behaviour_case()]))

    assert "refused: CLAUDE_CODE_OAUTH_TOKEN" in written.data["incomplete_reasons"][0]
    printed = capsys.readouterr()
    assert value not in printed.err + printed.out + written.everything()


def test_a_missing_secret_ends_the_run_before_anything_is_installed(harness):
    def missing(names):
        raise HarnessFault(f"cannot read the secrets {', '.join(names)}")

    written = harness.run(harness.plan(behaviour=[behaviour_case()]), secrets=missing)

    assert written.code == 2
    assert "CLAUDE_CODE_OAUTH_TOKEN" in written.data["incomplete_reasons"][0]
    assert harness.installed == [] and harness.agent.sessions == []


def test_a_failed_installation_keeps_its_directory_for_the_log(harness):
    def fail(directory):
        directory.mkdir(parents=True)
        raise SessionEnvironmentError(f"Failed while installing; see {directory / 'install.log'}")

    written = harness.run(harness.plan(behaviour=[behaviour_case()]), install_client=fail)

    assert written.code == 2
    assert "install.log" in written.data["incomplete_reasons"][0]
    assert written.data["run"]["client_version"] is None
    assert len(list(harness.work.iterdir())) == 1
    assert harness.agent.sessions == []


def test_an_init_with_an_extra_plugin_ends_the_run(harness):
    """The real Claude adapter on a recorded stream whose start lists one plugin more."""
    steps = stream()
    init = steps[inits(steps)[0]]["message"]
    init["plugins"] = [*init["plugins"], {"name": "extra", "source": "extra@market"}]
    session = partial(run_claude_session, start_agent=RecordedAgent(steps))

    written = harness.run(
        harness.plan(behaviour=[behaviour_case()]), claude_session=session
    )

    assert written.code == 2
    assert "extra@market" in written.data["incomplete_reasons"][0]
    assert list(harness.work.iterdir()) == []


@pytest.mark.parametrize(
    ("claude_adapter", "kind"),
    [(False, "turn_end"), (False, "rubric_item"), (True, "turn_end")],
    ids=["turn-end", "grading", "turn-end-in-the-claude-adapter"],
)
def test_a_judge_that_asks_for_too_long_a_wait_ends_the_run_and_the_report_says_why(
    harness, capsys, claude_adapter, kind
):
    """The real judge on a client that answers HTTP 429: a trigger session needs no judge, the
    first call of the behaviour layer is turned away."""
    limited = OPENAI.rate_limited({"retry-after": "3600"})
    # For "grading", the turn end is classified and the first rubric item is turned away.
    classified = [{"reason": "it answers", "end": "answer"}] if kind == "rubric_item" else []
    client = FakeClient(OPENAI, *classified, limited)
    waits = []
    judge = partial(Judge, client_factory=lambda **options: client, sleep=waits.append)
    changes = {"judge": judge}
    if claude_adapter:
        changes["claude_session"] = partial(
            run_claude_session, start_agent=RecordedAgent(stream())
        )
    triggers = [] if claude_adapter else [trigger_case()]

    written = harness.run(
        harness.plan(trigger=triggers, behaviour=[behaviour_case()], runs=1), **changes
    )

    assert (written.code, written.data["status"]) == (2, "incomplete")
    reason = written.data["incomplete_reasons"][0]
    assert reason == (
        f"session claude-small behaviour B1 run 1: HTTP 429 from the judge (call {kind}): "
        "the response asks to wait 3600 seconds, longer than the limit of 90 seconds "
        "(judge.max_retry_wait_seconds)"
    )
    assert reason in written.text
    assert reason in capsys.readouterr().err
    assert waits == [] and client.outcomes == []
    # The sessions done before it are in the report; the one it cut off is not.
    assert written.sessions("B1") == []
    if not claude_adapter:
        assert len(written.sessions("T1")) == 1
    assert list(harness.work.iterdir()) == []


@pytest.mark.parametrize("kind", ["turn_end", "rubric_item"], ids=["turn-end", "grading"])
def test_the_usage_limit_of_the_judge_on_the_subscription_ends_the_run_with_exit_2(
    harness, capsys, kind
):
    """The real judge on the subscription, whose CLI prints what it printed at the usage limit:
    the run stops at once, and the session it cut off is reported neither graded nor at all."""
    limited = recorded_cli_end("usage-limit")
    classified = [{"reason": "it answers", "end": "answer"}] if kind == "rubric_item" else []
    client = FakeClient(SUBSCRIPTION, *classified, limited)
    judge = partial(Judge, client_factory=lambda **options: client, sleep=lambda _: None)
    plan = harness.plan(
        trigger=[trigger_case()], behaviour=[behaviour_case(), behaviour_case(id="B2")], runs=1
    )

    written = harness.run(judged_by(plan, "claude_subscription"), judge=judge)

    assert (written.code, written.data["status"]) == (2, "incomplete")
    reason = written.data["incomplete_reasons"][0]
    assert reason == (
        "session claude-small behaviour B1 run 1: the judge reached the usage limit of the "
        f"Claude subscription (call {kind}; exit_code 1, subtype success, terminal_reason "
        "api_error, status_code 429, api_error usage_limit_reached); run again once the limit "
        "has reset"
    )
    assert written.stopped
    assert reason in written.text
    assert reason in capsys.readouterr().err
    # No call after the limit: no repeat, no later session.
    assert client.outcomes == []
    assert [session["request"].case_id for session in harness.agent.sessions] == ["T1", "B1"]
    assert len(written.sessions("T1")) == 1
    assert written.sessions("B1") == written.sessions("B2") == []
    assert list(harness.work.iterdir()) == []


def test_an_unknown_baseline_ends_the_run_before_the_first_session(harness):
    plan = replace(harness.plan(behaviour=[behaviour_case()]), baseline_run_id="no-such-run")

    with pytest.raises(ReportError):
        run_evaluation(plan, harness.dependencies())

    assert harness.installed == [] and harness.asked_secrets == []


def test_a_baseline_adds_the_deltas_to_the_report(harness):
    plan = harness.plan(trigger=[trigger_case()], runs=1)
    first = harness.run(plan)
    first.directory.rename(first.directory.with_name("base-1"))
    second = replace(plan, baseline_run_id="base-1")

    run_evaluation(second, harness.dependencies())

    (directory,) = [
        path
        for path in plan.settings.report_root.iterdir()
        if path.is_dir() and path.name != "base-1"
    ]
    deltas = f"Deltas against baseline {first.data['run_id']}"
    assert deltas in (directory / "report.md").read_text("utf-8")


# --------------------------------------------------------------------------- Codex


def write_codex_login(root):
    login = root / "codex-login"
    login.mkdir()
    credentials = {"auth_mode": "chatgpt", "tokens": {"access_token": "codex-token-4a81f0c2"}}
    (login / "auth.json").write_text(json.dumps(credentials), encoding="utf-8")


def test_a_codex_session_signs_in_with_the_login_whose_values_are_redacted(harness, tmp_path):
    write_codex_login(tmp_path)
    harness.agent.scripts["B1"] = [(message("Signed in with codex-token-4a81f0c2."),)]

    written = harness.run(harness.plan(behaviour=[behaviour_case()], agents=("codex",), runs=1))

    (session,) = harness.agent.sessions
    assert session["login"].directory == tmp_path / "codex-login"
    assert "codex-token-4a81f0c2" not in written.everything()
    assert "CODEX_EVALUATION_LOGIN" in written.everything()
    # The judge redacts with the same values.
    assert "codex-token-4a81f0c2" in harness.judge.options["secrets"]().values()


def test_a_missing_codex_login_ends_the_run_with_a_report(harness):
    written = harness.run(harness.plan(behaviour=[behaviour_case()], agents=("codex",)))

    assert written.code == 2
    assert "codex.login_directory" in written.data["incomplete_reasons"][0]
    assert harness.installed == []


# --------------------------------------------------------------------------- the export


def test_the_export_gets_the_finished_run_and_its_secrets(harness):
    written = harness.run(harness.plan(trigger=[trigger_case()], runs=1, langfuse=True))

    ((gate, metadata, secrets),) = harness.exports
    assert (gate.exit_code, metadata.run_id) == (0, written.directory.name)
    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        assert secrets[name] == secret_value(name)
    assert written.data["warnings"] == []


def test_a_run_without_the_export_asks_for_no_key_of_it(harness):
    harness.run(harness.plan(trigger=[trigger_case()], runs=1))

    assert harness.exports == []
    assert harness.asked_secrets == [("CLAUDE_CODE_OAUTH_TOKEN",)]


def test_a_warning_of_the_export_is_added_to_the_written_report(harness):
    def failing(plan, gate, run, *, secrets):
        # The report is on disk before anything is sent.
        assert (plan.settings.report_root / run.run_id / "report.json").is_file()
        return ExportResult(warnings=("the export failed",))

    written = harness.run(
        harness.plan(trigger=[trigger_case()], runs=1, langfuse=True), export=failing
    )

    assert written.code == 0
    assert written.data["warnings"] == ["the export failed"]
    assert "the export failed" in written.text


@pytest.mark.parametrize(
    ("keys", "warned"),
    [(False, "missing secret LANGFUSE_PUBLIC_KEY"), (True, "langfuse")],
    ids=["no-keys", "no-package"],
)
def test_an_export_that_cannot_run_leaves_the_result_of_the_run_unchanged(
    harness, monkeypatch, keys, warned
):
    """The real exporter; without the package its import fails, as on a bare interpreter."""
    for name in ("langfuse", "langfuse.api"):
        monkeypatch.setitem(sys.modules, name, None)

    def secrets(names):
        if not keys and names[0].startswith("LANGFUSE"):
            raise HarnessFault("cannot read the secret")
        return harness.secrets(names)

    written = harness.run(
        harness.plan(trigger=[trigger_case()], runs=1, langfuse=True),
        secrets=secrets,
        export=export_run,
    )

    assert (written.code, written.data["exit_code"], written.data["status"]) == (0, 0, "passed")
    (warning,) = written.data["warnings"]
    assert warned in warning


def test_a_run_uses_the_exporter_of_the_package_by_default():
    assert Dependencies().export is export_run


# --------------------------------------------------------------------------- the web arm and the index


def abstention_answer():
    return answer_case(
        id="A2",
        facts=...,
        abstention={"reason": "It is not disclosed.", "accessions": [ACCESSION]},
    )


def with_index(plan, index):
    return replace(plan, profile=replace(plan.profile, index=index))


def test_a_run_of_the_web_arm_alone_installs_no_client_and_starts_no_stack(harness):
    plan = harness.plan(answers=[answer_case()], agents=("claude-web",), runs=1)

    written = harness.run(plan)

    assert harness.installed == []
    assert harness.stack.starts == []
    # The stack's secrets are not needed (the judge's own key is).
    assert all(
        not {"VOYAGE_API_KEY", "SEC_USER_AGENT"} & set(names) for names in harness.asked_secrets
    )
    (session,) = harness.agent.sessions
    (seen,) = session["environments"]
    assert (seen["skills"], seen["service"], seen["token"]) == ([], None, None)
    assert "SEC_RAG_CLIENT_CONFIG" not in seen["variables"]
    assert written.data["layers"][0]["setup_seconds"] is None
    assert written.data["run"]["client_version"] is None
    assert list(harness.work.iterdir()) == []


def test_the_report_names_the_arm_of_each_configuration(harness):
    plan = harness.plan(
        answers=[answer_case()], agents=("claude-small", "claude-web"), runs=1
    )

    written = harness.run(plan)

    arms = {
        item["agent"]: (item["skill"], item["web"]) for item in written.data["configurations"]
    }
    assert arms == {"claude-small": (True, False), "claude-web": (False, True)}


def test_the_sec_rag_arm_keeps_its_environment_beside_the_web_arm(harness):
    plan = harness.plan(
        answers=[answer_case()], agents=("claude-small", "claude-web"), runs=1
    )

    harness.run(plan)

    by_agent = {
        session["request"].agent.name: session["environments"][0]
        for session in harness.agent.sessions
    }
    assert by_agent["claude-small"]["skills"] == ["sec-rag:sec-rag"]
    assert by_agent["claude-small"]["service"]["base_url"] == "http://127.0.0.1:9"
    assert by_agent["claude-web"]["skills"] == [] and by_agent["claude-web"]["service"] is None
    # One stack and one installed client serve the sec-rag arm; the web arm uses neither.
    assert len(harness.stack.starts) == 1 and len(harness.installed) == 1


def test_the_web_arm_is_judged_without_the_service_and_its_instructions(harness):
    harness.calibrate("facts", "sourced", "answer_language")
    plan = harness.plan(answers=[answer_case()], agents=("claude-web",), runs=1)

    written = harness.run(plan)

    # The judge asked whether the answer names its sources, never for envelopes or citations.
    assert sorted(item for item, _ in harness.judge.made("rubric_item")) == [
        "answer_language",
        "sourced",
    ]
    assert harness.judge.made("unsupported_claims") == []
    assert harness.judge.records and all(
        record.instructions == {} for record in harness.judge.records
    )
    (session,) = written.sessions("A1", agent="claude-web")
    assert [check["id"] for check in session["checks"]] == [
        "completion",
        "fact-revenue",
        "sourced",
        "invariant-answer_language",
        "source_filing",
    ]
    sourced = next(check for check in session["checks"] if check["id"] == "sourced")
    assert (sourced["outcome"], sourced["counts"]) == ("passed", True)
    filing_check = next(check for check in session["checks"] if check["id"] == "source_filing")
    assert (filing_check["reported"], filing_check["counts"]) == (True, False)


def test_the_sec_rag_arm_is_judged_as_before_with_the_instructions_of_its_tool(harness):
    plan = harness.plan(answers=[answer_case()], runs=1)

    harness.run(plan)

    assert "sourced" not in [item for item, _ in harness.judge.made("rubric_item")]
    assert harness.judge.made("unsupported_claims") == [()]
    assert {"SKILL.md"} <= {name for record in harness.judge.records for name in record.instructions}


def test_the_warm_index_has_the_filings_indexed_before_the_first_session(harness, capsys):
    plan = with_index(harness.plan(answers=[answer_case()], runs=1), "warm")

    written = harness.run(plan)

    ((_, filings, _),) = harness.stack.starts
    assert filings == (FilingToIndex("ACME", "FY2023", "10-K", ACCESSION),)
    # The stack loads the facts of the companies of the filings it indexes.
    assert harness.stack.facts_companies == [()]
    assert "indexing 1 filings" in capsys.readouterr().out
    assert written.data["run"]["index"] == "warm"
    assert "Index at the start of the answer layer: warm" in written.text


def test_the_cold_index_loads_the_facts_of_the_companies_and_indexes_no_filing(harness, capsys):
    plan = with_index(harness.plan(answers=[answer_case()], runs=1), "cold")

    written = harness.run(plan)

    ((values, filings, _),) = harness.stack.starts
    assert filings == ()
    assert harness.stack.facts_companies == [("ACME",)]
    assert set(values) == {"OPENAI_API_KEY", "VOYAGE_API_KEY", "SEC_USER_AGENT"}
    assert "empty index and loading the XBRL facts of 1 companies" in capsys.readouterr().out
    # The sessions still reach the stack: the agent indexes what it needs itself.
    (session,) = harness.agent.sessions
    assert session["environments"][0]["service"]["base_url"] == "http://127.0.0.1:9"
    assert written.data["run"]["index"] == "cold"
    assert "Index at the start of the answer layer: cold" in written.text


def test_the_cold_index_names_each_company_of_all_answer_cases_once(harness):
    other = filing(accession=OTHER_ACCESSION, period="FY2022")
    third = filing(company="ZETA", accession="0000000003-23-000003")
    cases = [answer_case(id="A1"), answer_case(id="A2", filings=[filing(), other, third])]
    plan = with_index(harness.plan(answers=cases, runs=1), "cold")

    harness.run(plan)

    assert harness.stack.facts_companies == [("ACME", "ZETA")]


def test_a_run_without_the_answer_layer_states_no_index(harness):
    written = harness.run(harness.plan(trigger=[trigger_case()], runs=1))

    assert written.data["run"]["index"] is None
    assert "Index at the start" not in written.text


def test_an_answer_that_waits_for_the_users_verdict_is_listed_in_the_report(harness):
    harness.calibrate("abstention", "sourced", "answer_language")
    harness.judge.refuse = {"abstention"}
    plan = harness.plan(answers=[abstention_answer()], agents=("claude-web",), runs=1)

    written = harness.run(plan)

    (case,) = written.data["configurations"][0]["cases"]
    assert (case["outcome"], case["review_runs"]) == ("needs_review", 1)
    check = next(c for c in case["sessions"][0]["checks"] if c["id"] == "abstention")
    assert check["outcome"] == "needs_review"
    assert "Waiting for the user's verdict" in written.text
    assert f"review-outcomes {written.data['run_id']}" in written.text


# --------------------------------------------------------------------------- stage events


_SERVICE_CONFIGURATION = json.loads(SERVICE_CONFIGURATION_PATH.read_text(encoding="utf-8"))
CONFIGURED_EMBEDDING = _SERVICE_CONFIGURATION["retrieval"]["embedding"]
CONFIGURED_RERANKER = f"voyage/{_SERVICE_CONFIGURATION['hosted_reranker_model']}"


def event_line(name, **fields):
    values = {field: None for field in EVENT_FIELDS[name] if field != "event"}
    return stage_event_line(name, {**values, **fields}) + "\n"


def append(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as log:
        log.write(text)


def test_the_stage_events_of_the_local_stack_are_kept_per_session_of_the_sec_rag_arm(harness):
    stack, logs = harness.stack, []

    @contextmanager
    def indexing_stack(settings, **stack_arguments):
        with stack(settings, **stack_arguments) as made:
            logs.append(made.log_dir)
            # What the worker wrote while the stack indexed the filings.
            append(made.log_dir / "worker.log", "started\n" + event_line(
                INDEX_JOB_FINISHED, job_id="j1", accession=ACCESSION, embedding_tokens=500,
                outcome="ready"))
            yield made

    searches = iter(range(1, 10))

    def searching(request, **options):
        # Each sec-rag session makes the service write one search event, a web session none.
        if request.agent.skill:
            append(logs[0] / "service.log", event_line(EVIDENCE_SEARCH_FINISHED, status="ok",
                                   embedding_tokens=next(searches), rerank_tokens=7))
        return harness.agent(request, **options)

    plan = harness.plan(answers=[answer_case()], agents=("claude-small", "claude-web"), runs=2)

    written = harness.run(plan, local_stack=indexing_stack, claude_session=searching)

    document = json.loads((written.directory / STAGE_EVENTS_FILE).read_text(encoding="utf-8"))
    assert document["models"] == {
        "embedding": f"{CONFIGURED_EMBEDDING['provider']}/{CONFIGURED_EMBEDDING['model']}",
        "rerank": CONFIGURED_RERANKER,
    }
    assert [event["job_id"] for event in document["setup"]["events"]] == ["j1"]
    assert {
        key: [event["embedding_tokens"] for event in window["events"]]
        for key, window in document["sessions"].items()
    } == {"claude-small/A1/1": [1], "claude-small/A1/2": [2]}
    assert all(window["available"] for window in document["sessions"].values())


def test_a_run_without_a_local_stack_keeps_no_stage_events(harness):
    plan = harness.plan(answers=[answer_case()], agents=("claude-web",), runs=1)

    written = harness.run(plan)

    assert not (written.directory / STAGE_EVENTS_FILE).exists()
