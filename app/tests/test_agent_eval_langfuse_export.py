"""The Langfuse export: what is sent for each kind of object, the units, the
stable ids, secrets, and what a failed export leaves behind.

A fake with the calls of the Langfuse API client records the payloads. The allowed content is
the list the export is limited to; the other expected fields are the ids, names, parents and the
dataset run that Langfuse needs to place a payload.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest

from sec_rag.agent_eval.assertions import SessionVerdicts, assess_session
from sec_rag.agent_eval.gate import evaluate_gate
from sec_rag.agent_eval.judge import JudgeCounts, RubricVerdict, StatedValue
from sec_rag.agent_eval.langfuse_export import export_run
from sec_rag.agent_eval.report import write_report
from sec_rag.agent_eval.trace import (
    InitReport,
    RawRequest,
    TokenUsage,
    Trace,
    UserMessage,
)
from sec_rag.langfuse_client import ExportResult
from tests.agent_eval_sessions import (
    WHEN,
    command,
    message,
    skill_use,
    tool,
    trace,
    turn,
    unfinished,
)
from tests.test_agent_eval_cases import answer_case, behaviour_case, fact, trigger_case
from tests.test_agent_eval_gate import make_plan
from tests.test_agent_eval_report import metadata

SECRET = "sk-test-71c0d9ab44"
SECRETS = {
    "LANGFUSE_PUBLIC_KEY": "pk-lf-test-0001",
    "LANGFUSE_SECRET_KEY": "sk-lf-test-0002",
    "OPENAI_API_KEY": SECRET,
}
DATASET = "sec-rag-agent-evaluation"
DATASET_ID = "dataset-id-from-langfuse"
CALLS = ("datasets.create", "dataset_items.create", "opentelemetry.export_traces", "scores.create")

# --------------------------------------------------------------------------- the fake client


class FakeLangfuse:
    """The calls of the Langfuse API client that the export makes; each one is recorded.

    ``failures`` maps a call to what it raises, ``answers`` to what it returns instead.
    """

    def __init__(self, failures=None, answers=None):
        self.calls = []
        self.connected = []
        self._failures = failures or {}
        self._answers = {
            "datasets.create": SimpleNamespace(id=DATASET_ID),
            "dataset_items.create": SimpleNamespace(),
            "opentelemetry.export_traces": SimpleNamespace(),
            "scores.create": SimpleNamespace(message="Accepted"),
            **(answers or {}),
        }
        self.datasets = SimpleNamespace(create=self._call("datasets.create"))
        self.dataset_items = SimpleNamespace(create=self._call("dataset_items.create"))
        self.opentelemetry = SimpleNamespace(
            export_traces=self._call("opentelemetry.export_traces")
        )
        self.scores = SimpleNamespace(create=self._call("scores.create"))

    def _call(self, name):
        def call(**arguments):
            if name in self._failures:
                raise self._failures[name]
            # As the wire sees it: only what can be written as JSON.
            self.calls.append((name, json.loads(json.dumps(arguments))))
            return self._answers[name]

        return call

    def connect(self, host, public_key, secret_key):
        self.connected.append((host, public_key, secret_key))
        return self

    def sent(self, name):
        return [arguments for called, arguments in self.calls if called == name]

    def span_lists(self):
        """The spans of each request that sends a trace."""
        return [
            request["resource_spans"][0]["scopeSpans"][0]["spans"]
            for request in self.sent("opentelemetry.export_traces")
        ]

    def spans(self):
        return [span for spans in self.span_lists() for span in spans]

    def score_list(self):
        return [score for request in self.sent("scores.create") for score in request["request"]]

    def text(self):
        return json.dumps(self.calls, ensure_ascii=False)


def attributes(span):
    """The attributes of a span; a list of texts (the trace's tags) as a tuple."""
    values = {}
    for entry in span["attributes"]:
        ((kind, value),) = entry["value"].items()
        if kind == "arrayValue":
            assert all(set(item) == {"stringValue"} for item in value["values"])
            value = tuple(item["stringValue"] for item in value["values"])
        else:
            assert kind == ("intValue" if isinstance(value, int) else "stringValue")
        values[entry["key"]] = value
    return values


def observation(span):
    """A span as (name, observation type, input, output)."""
    values = attributes(span)
    return (
        span["name"],
        values["langfuse.observation.type"],
        values.get("langfuse.observation.input"),
        values.get("langfuse.observation.output"),
    )


def seconds(span):
    """Start and end of a span, in seconds after the start of the test sessions."""
    zero = int(WHEN.timestamp())
    return tuple(
        int(span[name]) / 1_000_000_000 - zero
        for name in ("startTimeUnixNano", "endTimeUnixNano")
    )


# --------------------------------------------------------------------------- a run


class Run:
    def __init__(self, tmp_path, *, trigger=(), behaviour=(), answers=(), **plan_options):
        self.plan = make_plan(
            tmp_path, trigger=trigger, behaviour=behaviour, answers=answers, **plan_options
        )
        self.cases = {
            item.id: item.case for items in self.plan.cases.values() for item in items
        }
        self.sessions = []

    def add(self, session, verdicts=None):
        self.sessions.append(
            assess_session(
                self.cases[session.session.case_id],
                session,
                verdicts or SessionVerdicts(),
                value_tolerance_share=0.02,
            )
        )

    def gate(self):
        return evaluate_gate(
            self.plan, self.sessions, judge_counts=JudgeCounts(calls=9, failures=0),
            gating_items=(),
        )

    def export(self, client=None, *, secrets=SECRETS, **run_changes):
        client = client or FakeLangfuse()
        result = export_run(
            self.plan,
            self.gate(),
            metadata(**run_changes),
            secrets=secrets,
            connect=client.connect,
        )
        return client, result


def at(offset):
    return WHEN + timedelta(seconds=offset)


def timed(record, offset):
    return record.model_copy(update={"time": at(offset)})


def full_session(**changes):
    """Two turns with a tool call, messages and commands, each at its own time."""
    usage = TokenUsage(
        input_tokens=100, output_tokens=20, cache_read_tokens=7, cache_write_tokens=None
    )
    first = turn(
        timed(skill_use(), 2),
        timed(tool(input={"command": "sec-rag --version"}), 3),
        timed(message("Which company do you mean?"), 9),
        end="question",
        usage=usage,
        cost=0.25,
    )
    second = turn(
        timed(message("Zażółć: the revenue was 97 billion."), 20), source="reply"
    ).model_copy(update={"user": UserMessage(source="reply", text="Acme Holdings.")})
    search = command(
        "filings search", {"company": "ACME"}, seconds=2.5, body={"operation_id": "op-1"}
    ).model_copy(update={"started_at": at(4)})
    cut = unfinished("evidence search", {"question": "revenue?"}, turn=2).model_copy(
        update={"started_at": at(18)}
    )
    return trace(first, second, commands=(search, cut), wall_seconds=30, **changes)


def behaviour_run(tmp_path, *assertions, **options):
    case = behaviour_case(assertions=list(assertions) or [{"kind": "no_web"}])
    options.setdefault("runs", 1)
    return Run(tmp_path, behaviour=[case], **options)


# --------------------------------------------------------------------------- the payloads

# Run id, case id, layer, agent configuration, model, run index, git commit, the arm (also as
# the trace's tag). The rest places the observation: its type, the trace's name and the dataset run (experiment).
EVERY_OBSERVATION = {
    "langfuse.observation.type",
    "langfuse.trace.name",
    "langfuse.trace.metadata.run_id",
    "langfuse.trace.metadata.case_id",
    "langfuse.trace.metadata.layer",
    "langfuse.trace.metadata.agent_configuration",
    "langfuse.trace.metadata.model",
    "langfuse.trace.metadata.run_index",
    "langfuse.trace.metadata.git_commit",
    "langfuse.trace.metadata.arm",
    "langfuse.trace.tags",
    "langfuse.experiment.id",
    "langfuse.experiment.name",
    "langfuse.experiment.dataset.id",
    "langfuse.experiment.item.id",
    "langfuse.experiment.item.root_observation_id",
}
INPUT = "langfuse.observation.input"
OUTPUT = "langfuse.observation.output"
EXIT_CODE = "langfuse.observation.metadata.exit_code"
SPAN_FIELDS = {
    "traceId", "spanId", "name", "kind", "startTimeUnixNano", "endTimeUnixNano", "attributes",
}


def test_each_kind_of_payload_has_exactly_its_fields(tmp_path):
    run = behaviour_run(tmp_path)
    run.add(full_session())

    client, _ = run.export()

    assert [name for name, _ in client.calls] == list(CALLS)
    assert client.sent("datasets.create") == [{"name": DATASET}]
    (item,) = client.sent("dataset_items.create")
    assert set(item) == {"dataset_name", "id", "input", "metadata"}
    assert set(item["metadata"]) == {"case_id", "layer"}
    (request,) = client.sent("opentelemetry.export_traces")
    assert set(request) == {"resource_spans"}
    (resource_span,) = request["resource_spans"]
    assert set(resource_span) == {"resource", "scopeSpans"}
    # Nothing about the process or the machine that sends.
    assert resource_span["resource"] == {"attributes": []}
    (scope,) = resource_span["scopeSpans"]
    assert scope["scope"] == {"name": "sec_rag.agent_eval"}

    session, turn_1, skill, shell, search, turn_2, cut = client.spans()
    assert set(session) == SPAN_FIELDS
    for child in (turn_1, skill, shell, search, turn_2, cut):
        assert set(child) == SPAN_FIELDS | {"parentSpanId"}
    expected = {
        "session": {INPUT, OUTPUT},
        "turn with usage": {
            INPUT,
            OUTPUT,
            "langfuse.observation.model.name",
            "langfuse.observation.usage_details",
            "langfuse.observation.cost_details",
        },
        "turn": {INPUT, OUTPUT, "langfuse.observation.model.name"},
        "tool call": {INPUT},
        "command": {INPUT, OUTPUT, EXIT_CODE},
        "unfinished command": {INPUT},
    }
    for span, kind in (
        (session, "session"),
        (turn_1, "turn with usage"),
        (skill, "tool call"),
        (shell, "tool call"),
        (search, "command"),
        (turn_2, "turn"),
        (cut, "unfinished command"),
    ):
        assert set(attributes(span)) == EVERY_OBSERVATION | expected[kind], kind

    (batch,) = client.sent("scores.create")
    assert set(batch) == {"request"}
    for score in batch["request"]:
        assert set(score) == {
            "id", "traceId", "observationId", "name", "value", "dataType", "comment",
            "timestamp",
        }


def test_a_session_is_a_trace_with_its_turns_tool_calls_and_commands(tmp_path):
    run = behaviour_run(tmp_path)
    run.add(full_session())

    client, _ = run.export()

    session, turn_1, skill, shell, search, turn_2, cut = client.spans()
    assert len({span["traceId"] for span in client.spans()}) == 1
    assert "parentSpanId" not in session
    assert turn_1["parentSpanId"] == turn_2["parentSpanId"] == session["spanId"]
    assert {skill["parentSpanId"], shell["parentSpanId"], search["parentSpanId"]} == {
        turn_1["spanId"]
    }
    assert cut["parentSpanId"] == turn_2["spanId"]
    assert len({span["spanId"] for span in client.spans()}) == 7

    answer = "Zażółć: the revenue was 97 billion."
    assert observation(session) == (
        "session",
        "agent",
        "What the user wrote.",
        json.dumps([answer], ensure_ascii=False),
    )
    assert observation(turn_1) == (
        "user turn 1",
        "generation",
        "What the user wrote.",
        '["Which company do you mean?"]',
    )
    assert observation(turn_2)[:3] == ("user turn 2", "generation", "Acme Holdings.")
    assert observation(skill) == ("skill_use", "tool", "{}", None)
    assert observation(shell) == ("shell", "tool", '{"command": "sec-rag --version"}', None)
    assert observation(search)[:3] == ("sec-rag filings search", "tool", '{"company": "ACME"}')
    assert json.loads(attributes(search)[OUTPUT]) == {
        "version": 1,
        "status": "ok",
        "body": {"operation_id": "op-1"},
        "error_class": None,
    }
    assert attributes(search)[EXIT_CODE] == 0
    assert observation(cut) == (
        "sec-rag evidence search", "tool", '{"question": "revenue?"}', None,
    )

    shared = attributes(search)
    assert {
        key.removeprefix("langfuse.trace.metadata."): value
        for key, value in shared.items()
        if key.startswith("langfuse.trace.metadata.")
    } == {
        "run_id": "run-1",
        "case_id": "B1",
        "layer": "behaviour",
        "agent_configuration": "claude-small",
        "model": "model-a",
        "run_index": 1,
        "git_commit": "0123abc",
        "arm": "sec-rag",
    }
    assert shared["langfuse.trace.tags"] == ("sec-rag",)
    turn_values = attributes(turn_1)
    assert turn_values["langfuse.observation.model.name"] == "model-a"
    assert json.loads(turn_values["langfuse.observation.usage_details"]) == {
        "input_all_tokens": 100,
        "output_all_tokens": 20,
        "cache_read_part_tokens": 7,
        "total": 120,  # the cached tokens are parts of the input
    }
    assert json.loads(turn_values["langfuse.observation.cost_details"]) == {"total": 0.25}


# The usage types that Langfuse Cloud prices for the models of the configured agents
# (claude-sonnet-5-5, claude-opus-5-5, gpt-6-luna), read on 2026-11-30 from
# GET /api/public/models. For an observation that brings no cost, Langfuse prices every usage
# key it finds among them and shows a cost that no agent reported.
PRICED_USAGE_TYPES = frozenset({
    "input", "input_tokens", "input_cache_creation", "input_cache_creation_1h",
    "input_cache_creation_5m", "input_cache_read", "input_cache_write_tokens",
    "input_cached_tokens", "cache_creation_input_tokens", "cache_read_input_tokens",
    "cache_write_tokens", "output", "output_tokens", "output_reasoning",
    "output_reasoning_tokens", "reasoning_tokens",
})


def test_langfuse_finds_nothing_to_price_in_a_turn_without_a_cost_estimate(tmp_path):
    usage = TokenUsage(
        input_tokens=100, output_tokens=20, cache_read_tokens=7, cache_write_tokens=0
    )
    run = behaviour_run(tmp_path)
    run.add(trace(turn(message("97 billion."), usage=usage)))

    client, _ = run.export()

    _, turn_span, *_ = client.spans()
    values = attributes(turn_span)
    assert "langfuse.observation.cost_details" not in values
    sent = json.loads(values["langfuse.observation.usage_details"])
    assert PRICED_USAGE_TYPES.isdisjoint(sent)
    # Every count still arrives, under keys that Langfuse sums as input and output.
    assert sent == {
        "input_all_tokens": 100,
        "output_all_tokens": 20,
        "cache_read_part_tokens": 7,
        "cache_write_part_tokens": 0,
        "total": 120,
    }


def test_observations_last_as_long_as_what_they_record(tmp_path):
    run = behaviour_run(tmp_path)
    run.add(full_session())

    client, _ = run.export()

    session, turn_1, skill, shell, search, turn_2, cut = map(seconds, client.spans())
    assert session == (0, 30)
    assert turn_1 == (0, 9)  # to the last thing recorded in it
    assert turn_2 == (9, 20)  # from the end of the turn before it
    assert skill == (2, 2)
    assert shell == (3, 3)
    assert search == (4, 6.5)
    assert cut == (18, 18)


def test_a_command_without_a_subcommand_request_or_envelope(tmp_path):
    run = behaviour_run(tmp_path)
    raw = command(None, RawRequest(data=b"company=ACME \xff"), exit_code=2)
    run.add(trace(commands=(raw,)))

    client, _ = run.export()

    sent = client.spans()[-1]
    assert observation(sent) == ("sec-rag", "tool", "company=ACME �", None)
    assert attributes(sent)[EXIT_CODE] == 2


def test_one_score_per_check_with_its_verdict_and_reason(tmp_path):
    judged = {"kind": "judge", "item_id": "cites", "criterion": "Cites the filing."}
    case = behaviour_case(assertions=[{"kind": "no_web"}, judged], facts=[fact()])
    run = Run(tmp_path, behaviour=[case], runs=1)
    verdicts = SessionVerdicts(
        invariant=(RubricVerdict("answer_language", True, "English throughout."),),
        case_items=(RubricVerdict("cites", False, "No accession is named."),),
        stated_values=(
            StatedValue("revenue", Decimal("97000000000"), Decimal("1E+9"), "97 billion"),
        ),
        failures={"grounded": "invalid output"},
    )
    run.add(full_session(), verdicts)

    client, _ = run.export()

    session = client.spans()[0]
    scores = {score["name"]: score for score in client.score_list()}
    checks = run.sessions[0].checks
    assert len(client.score_list()) == len(checks) == 9
    assert set(scores) == {
        "completion", "assertion-1", "assertion-2", "fact-revenue", "grounded",
        "invariant-answer_language", "invariant-no_service_internals",
        "invariant-admits_missing_evidence", "invariant-plans_as_expectations",
    }
    assert {name: score["value"] for name, score in scores.items()} == {
        "completion": "passed",
        "assertion-1": "passed",
        "assertion-2": "failed",
        "fact-revenue": "passed",
        "grounded": "no_verdict",
        "invariant-answer_language": "passed",
        "invariant-no_service_internals": "no_verdict",
        "invariant-admits_missing_evidence": "no_verdict",
        "invariant-plans_as_expectations": "no_verdict",
    }
    assert scores["assertion-2"]["comment"] == "No accession is named."
    assert scores["invariant-answer_language"]["comment"] == "English throughout."
    assert "97 billion" in scores["fact-revenue"]["comment"]
    assert "invalid output" in scores["grounded"]["comment"]
    for score in scores.values():
        assert score["traceId"] == session["traceId"]
        assert score["observationId"] == session["spanId"]
        assert score["dataType"] == "CATEGORICAL"
        assert score["timestamp"] == at(30).isoformat()


def test_nothing_outside_the_allowed_fields_is_sent(tmp_path):
    hidden = "HIDDEN"
    case = behaviour_case(
        replies=[f"{hidden}-reply-never-sent"],
        assertions=[
            {"kind": "no_web"},
            {"kind": "judge", "item_id": "cites", "criterion": f"{hidden}-criterion"},
        ],
        facts=[fact(description=f"{hidden}-fact-description")],
    )
    case["service"]["companies"][0]["name"] = f"{hidden}-service-company"
    run = Run(tmp_path, behaviour=[case], runs=1, agents=("codex",))
    call = tool(
        "file_read", f"{hidden}-tool-name", paths=[f"{hidden}-path"], allowed=False,
        input={"file": "notes.txt"},
    )
    record = command("filings search", {"company": "ACME"}).model_copy(
        update={"arguments": ("filings", "search", f"{hidden}-argument")}
    )
    recorded = trace(
        turn(skill_use(f"{hidden}-skill"), call, message(), end="gave_up"),
        commands=(record,),
        agent="codex",
        adapter="codex",
    )
    init = InitReport(
        plugins=(f"{hidden}-plugin",),
        skills=(f"{hidden}-loaded-skill",),
        mcp_servers=(f"{hidden}-mcp",),
        tools=(f"{hidden}-tool",),
        auth_source=f"{hidden}-auth",
    )
    run.add(Trace.model_validate({**recorded.model_dump(), "init": init.model_dump()}))

    client, result = run.export(
        client_version=f"{hidden}-client", plugin_version=f"{hidden}-plugin-version"
    )

    assert result.warnings == ()
    assert hidden not in client.text()
    # The configured places of this machine are not sent either.
    for place in (run.plan.plugin_directory, run.plan.settings.report_root):
        assert place.as_posix() not in client.text()
        assert json.dumps(str(place))[1:-1] not in client.text()


def test_dataset_items_mirror_the_cases_that_ran_once_each(tmp_path):
    run = Run(
        tmp_path,
        trigger=[trigger_case(), trigger_case(id="T2", prompt="A case that did not run.")],
        answers=[answer_case()],
        agents=("claude-small", "claude-large"),
        runs=1,
    )
    for agent in ("claude-small", "claude-large"):
        run.add(trace(case_id="T1", layer="trigger", agent=agent))
        run.add(trace(case_id="A1", layer="answer", agent=agent))

    client, _ = run.export()

    assert client.sent("dataset_items.create") == [
        {
            "dataset_name": DATASET,
            "id": f"{DATASET}:T1",
            "input": "What did Acme Holdings plan for the third quarter?",
            "metadata": {"case_id": "T1", "layer": "trigger"},
        },
        {
            "dataset_name": DATASET,
            "id": f"{DATASET}:A1",
            "input": "What was Acme's revenue in fiscal 2023?",
            "metadata": {"case_id": "A1", "layer": "answer"},
        },
    ]


def test_the_sessions_of_one_run_and_configuration_form_one_dataset_run(tmp_path):
    cases = [
        behaviour_case(id=case_id, assertions=[{"kind": "no_web"}]) for case_id in ("B1", "B2")
    ]
    run = Run(tmp_path, behaviour=cases, agents=("claude-small", "codex"), runs=2)
    for agent in ("claude-small", "codex"):
        for case_id in ("B1", "B2"):
            for index in (1, 2):
                run.add(trace(case_id=case_id, agent=agent, run_index=index))

    client, _ = run.export()

    runs, traces = {}, set()
    for spans in client.span_lists():
        # Every observation of a trace names the same dataset run, item and root.
        links = {
            tuple(
                (key, value)
                for key, value in sorted(attributes(span).items())
                if key.startswith("langfuse.experiment.")
            )
            for span in spans
        }
        assert len(links) == 1
        link = dict(links.pop())
        assert link["langfuse.experiment.item.root_observation_id"] == spans[0]["spanId"]
        assert link["langfuse.experiment.dataset.id"] == DATASET_ID
        case_id = attributes(spans[0])["langfuse.trace.metadata.case_id"]
        assert link["langfuse.experiment.item.id"] == f"{DATASET}:{case_id}"
        run_of = (link["langfuse.experiment.name"], link["langfuse.experiment.id"])
        runs.setdefault(run_of, []).append(case_id)
        traces.add(spans[0]["traceId"])
    assert sorted(name for name, _ in runs) == ["run-1 claude-small", "run-1 codex"]
    assert len({identifier for _, identifier in runs}) == 2
    assert [sorted(cases) for cases in runs.values()] == [["B1", "B1", "B2", "B2"]] * 2
    assert len(traces) == 8


def test_the_units_are_the_traces_observations_and_scores_sent(tmp_path, capsys):
    run = Run(
        tmp_path, trigger=[trigger_case()], behaviour=[behaviour_case(
            assertions=[{"kind": "no_web"}]
        )], runs=1,
    )
    # One turn and one tool call; completion and the trigger check.
    run.add(trace(turn(skill_use(), end=None), case_id="T1", layer="trigger"))
    # Two turns, two tool calls, two commands; completion, one assertion, four invariant
    # items and the supported claims.
    run.add(full_session())

    client, result = run.export()

    assert (result.traces, result.observations, result.scores) == (2, 3 + 7, 2 + 7)
    assert result.units == 21
    assert len(client.spans()) == result.observations
    assert len({span["traceId"] for span in client.spans()}) == result.traces
    assert len(client.score_list()) == result.scores
    assert capsys.readouterr().out == (
        "Langfuse export: 21 units sent (2 traces, 10 observations, 9 scores).\n"
    )


def test_sending_a_run_again_repeats_every_id_and_time(tmp_path):
    case = behaviour_case(assertions=[{"kind": "no_web"}])
    run = Run(tmp_path, behaviour=[case], agents=("claude-small", "codex"), runs=2)
    for agent in ("claude-small", "codex"):
        for index in (1, 2):
            run.add(full_session(agent=agent, run_index=index))

    first, _ = run.export()
    second, _ = run.export()

    assert second.calls == first.calls
    identifiers = [score["id"] for score in first.score_list()]
    assert len(identifiers) == len(set(identifiers)) == 4 * 7
    spans = [(span["traceId"], span["spanId"]) for span in first.spans()]
    assert len(spans) == len(set(spans))


def test_another_run_has_other_ids(tmp_path):
    run = behaviour_run(tmp_path)
    run.add(full_session())
    first, _ = run.export()
    (tmp_path / "other").mkdir()
    other = behaviour_run(tmp_path / "other")
    other.add(full_session(run_id="run-2"))

    second, _ = other.export()

    for ids in (
        lambda client: {score["id"] for score in client.score_list()},
        lambda client: {span["traceId"] for span in client.spans()},
        lambda client: {attributes(span)["langfuse.experiment.id"] for span in client.spans()},
    ):
        assert not ids(first) & ids(second)


def test_scores_are_split_into_requests_below_the_body_limit(tmp_path):
    items = [
        {"kind": "judge", "item_id": f"item-{number}", "criterion": "Holds."}
        for number in range(6)
    ]
    run = behaviour_run(tmp_path, *items)
    verdicts = SessionVerdicts(
        case_items=tuple(
            RubricVerdict(f"item-{number}", True, "ż" * 100_000) for number in range(6)
        )
    )
    run.add(full_session(), verdicts)

    client, result = run.export()

    requests = [request["request"] for request in client.sent("scores.create")]
    assert len(requests) > 1
    for request in requests:
        assert len(json.dumps(request).encode()) <= 1_000_000
    assert result.scores == sum(map(len, requests)) == len(run.sessions[0].checks)


# --------------------------------------------------------------------------- secrets

KEYS_TEXT = f"{SECRETS['LANGFUSE_SECRET_KEY']} and {SECRETS['LANGFUSE_PUBLIC_KEY']}"


def test_no_secret_value_is_sent_from_anywhere(tmp_path):
    judged = {"kind": "judge", "item_id": "cites", "criterion": "Cites the filing."}
    case = behaviour_case(prompt=f"Use {SECRET} please.", assertions=[judged])
    run = Run(tmp_path, behaviour=[case], runs=1)
    usage = TokenUsage(
        input_tokens=1, output_tokens=1, cache_read_tokens=None, cache_write_tokens=None
    )
    first = turn(
        skill_use(),
        tool(input={SECRET: [f"echo {SECRET}"]}),
        message(f"The key is {SECRET}."),
        usage=usage,
    ).model_copy(update={"user": UserMessage(source="prompt", text=f"Here: {SECRET}")})
    commands = (
        command("filings search", RawRequest(data=f"x={SECRET}".encode("utf-16"))),
        command("evidence search", {"question": SECRET}, body={"text": KEYS_TEXT}),
        command("facts search", RawRequest(data=SECRET.encode())),
    )
    verdicts = SessionVerdicts(
        case_items=(RubricVerdict("cites", True, f"It quotes {SECRET}."),)
    )
    run.add(trace(first, commands=commands), verdicts)

    client, result = run.export(git_commit=SECRET)

    assert result.warnings == ()
    sent = client.text()
    for value in SECRETS.values():
        assert value not in sent
    # UTF-16 bytes would show up with a zero after each character once decoded.
    assert "\\u0000".join(SECRET) not in sent
    assert "x=OPENAI_API_KEY" in sent.replace("\\u0000", "").replace("�", "")
    spans = client.spans()
    session, first_turn = spans[0], spans[1]
    assert attributes(session)[INPUT] == "Here: OPENAI_API_KEY"
    assert attributes(first_turn)[OUTPUT] == '["The key is OPENAI_API_KEY."]'
    assert attributes(first_turn)["langfuse.trace.metadata.git_commit"] == "OPENAI_API_KEY"
    assert json.loads(attributes(spans[3])[INPUT]) == {
        "OPENAI_API_KEY": ["echo OPENAI_API_KEY"]
    }
    assert "LANGFUSE_SECRET_KEY" in attributes(spans[5])[OUTPUT]
    assert client.sent("dataset_items.create")[0]["input"] == "Use OPENAI_API_KEY please."
    comments = {score["name"]: score["comment"] for score in client.score_list()}
    assert comments["assertion-1"] == "It quotes OPENAI_API_KEY."


# --------------------------------------------------------------------------- failures


class HttpFailure(Exception):
    status_code = 429


def exported_report(tmp_path, client):
    """A run exported through ``client``, with the report written from its warnings."""
    run = behaviour_run(tmp_path)
    run.add(full_session())
    gate = run.gate()
    result = export_run(
        run.plan, gate, metadata(), secrets=SECRETS, connect=client.connect
    )
    directory = write_report(
        run.plan, gate, metadata(), secrets=SECRETS, warnings=result.warnings
    )
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    return result, gate, report


@pytest.mark.parametrize(
    ("call", "units"),
    [
        ("datasets.create", 0),
        ("dataset_items.create", 0),
        ("opentelemetry.export_traces", 0),
        ("scores.create", 8),  # the trace and its seven observations arrived
    ],
)
def test_a_failed_call_becomes_a_warning_and_leaves_the_gate_unchanged(
    tmp_path, capsys, call, units
):
    failure = HttpFailure(f"refused {SECRET} What the user wrote.")
    client = FakeLangfuse(failures={call: failure})

    result, gate, report = exported_report(tmp_path, client)

    (warning,) = result.warnings
    assert warning == (
        f"The Langfuse export failed after {units} units were sent: "
        "HttpFailure (HTTP status 429)."
    )
    assert result.units == units
    # Nothing is tried after the first failure.
    assert [name for name, _ in client.calls] == list(CALLS[: CALLS.index(call)])
    assert report["warnings"] == [warning]
    assert (report["status"], report["exit_code"]) == (gate.status, gate.exit_code)
    assert gate.status == "passed"
    output = capsys.readouterr()
    assert output.out == (
        f"Langfuse export: {units} units sent ({1 if units else 0} traces, "
        f"{units - 1 if units else 0} observations, 0 scores).\n"
    )
    assert output.err == f"warning: {warning}\n"


def test_rejected_scores_are_not_counted_and_are_warned_about(tmp_path):
    answer = SimpleNamespace(accepted=5, rejected=2, errors=[SimpleNamespace(message=SECRET)])
    client = FakeLangfuse(answers={"scores.create": answer})

    result, gate, report = exported_report(tmp_path, client)

    assert (result.traces, result.observations, result.scores) == (1, 7, 5)
    assert report["warnings"] == [
        "The Langfuse export failed after 13 units were sent: Langfuse rejected 2 of 7 scores."
    ]
    assert report["exit_code"] == gate.exit_code == 0


def test_rejected_observations_are_not_counted_and_are_warned_about(tmp_path):
    answer = SimpleNamespace(partialSuccess={"rejectedSpans": "2", "errorMessage": SECRET})
    client = FakeLangfuse(answers={"opentelemetry.export_traces": answer})

    result, _, report = exported_report(tmp_path, client)

    assert (result.traces, result.observations, result.scores) == (1, 5, 0)
    assert report["warnings"] == [
        "The Langfuse export failed after 6 units were sent: Langfuse rejected 2 of 7 "
        "observations of a trace."
    ]
    assert client.sent("scores.create") == []


def test_a_missing_sdk_is_a_warning_that_names_the_package(tmp_path):
    run = behaviour_run(tmp_path)
    run.add(full_session())

    def connect(host, public_key, secret_key):
        raise ModuleNotFoundError("No module named 'langfuse'", name="langfuse")

    result = export_run(run.plan, run.gate(), metadata(), secrets=SECRETS, connect=connect)

    assert result.warnings == (
        "The Langfuse export failed after 0 units were sent: the Python package langfuse is "
        "not installed (the agent-eval extra).",
    )


@pytest.mark.parametrize("name", ["LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"])
@pytest.mark.parametrize("value", [None, " "])
def test_a_missing_key_is_a_warning_and_nothing_is_sent(tmp_path, name, value):
    run = behaviour_run(tmp_path)
    run.add(full_session())
    secrets = {key: entry for key, entry in {**SECRETS, name: value}.items() if entry}

    client, result = run.export(secrets=secrets)

    assert client.connected == [] and client.calls == []
    assert result.warnings == (
        f"The Langfuse export failed after 0 units were sent: missing secret {name}.",
    )


# --------------------------------------------------------------------------- the switch


def test_the_configured_host_and_the_keys_of_the_secrets_are_used(tmp_path):
    run = behaviour_run(tmp_path)
    run.add(full_session())

    client, _ = run.export()

    assert client.connected == [
        ("https://langfuse.example", "pk-lf-test-0001", "sk-lf-test-0002")
    ]


def test_nothing_happens_when_the_export_is_off(tmp_path, capsys):
    run = behaviour_run(tmp_path)
    run.add(full_session())
    run.plan = replace(run.plan, langfuse_export=False)

    client, result = run.export()

    assert result == ExportResult()
    assert client.connected == [] and client.calls == []
    assert capsys.readouterr().out == ""


def test_a_run_without_sessions_sends_nothing(tmp_path, capsys):
    run = behaviour_run(tmp_path)

    client, result = run.export()

    assert result == ExportResult()
    assert client.calls == []
    assert capsys.readouterr().out == (
        "Langfuse export: 0 units sent (0 traces, 0 observations, 0 scores).\n"
    )


# --------------------------------------------------------------------------- the arm


def test_every_session_is_tagged_with_its_arm(tmp_path):
    run = Run(tmp_path, answers=[answer_case()], runs=1, agents=("claude-small", "claude-web"))
    for agent in ("claude-small", "claude-web"):
        run.add(trace(turn(message()), case_id="A1", layer="answer", agent=agent))
    cold = replace(run.plan, profile=replace(run.plan.profile, index="cold"))

    for plan, sec_rag in ((run.plan, "sec-rag-warm"), (cold, "sec-rag-cold")):
        run.plan = plan
        client, _ = run.export()

        tags = {
            (values["langfuse.trace.metadata.agent_configuration"], values["langfuse.trace.tags"],
             values["langfuse.trace.metadata.arm"])
            for values in map(attributes, client.spans())
        }
        assert tags == {
            ("claude-small", (sec_rag,), sec_rag),
            ("claude-web", ("web",), "web"),
        }
