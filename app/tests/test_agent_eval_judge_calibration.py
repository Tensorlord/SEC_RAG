"""The calibration of the judge: its set, the measurement and the command.

The judge is a fake whose verdicts the test scripts per answer text; code compares what it
extracts, as in a run. The expected counts are worked out by hand from those verdicts and the
labels.
"""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal

import pytest

from sec_rag.agent_eval import judge as judge_module
from sec_rag.agent_eval import session_grading
from sec_rag.agent_eval.__main__ import main
from sec_rag.agent_eval.cases import load_cases
from sec_rag.agent_eval.judge import (
    CitedAccessions,
    JudgeCounts,
    JudgeFailure,
    JudgeUsage,
    JudgeUsageLimitReached,
    JudgeWaitTooLong,
    KeyPointGrade,
    RubricItem,
    RubricVerdict,
    StatedValue,
    SupportedStatement,
    TurnEnd,
    UnsupportedClaim,
    UnsupportedClaims,
)
from sec_rag.agent_eval.judge_agreement import gating_judge_items, read_judge_agreement
from sec_rag.agent_eval.judge_calibration import (
    CalibrationDependencies,
    CalibrationError,
    answer_from_trace,
    calibrate_judge,
    load_calibration_set,
    load_turn_end_examples,
    rubric_items,
    store_source_instructions,
    turn_end_from_trace,
)
from sec_rag.agent_eval.session_grading import judge_prompts
from sec_rag.agent_eval.settings import load_settings
from tests.agent_eval_sessions import WHEN, command, message, skill_use, tool, trace, turn
from tests.test_agent_eval_cases import (
    ACCESSION,
    OTHER_ACCESSION,
    answer_case,
    behaviour_case,
    key_point,
    trigger_case,
    write_cases,
)
from tests.test_agent_eval_settings import valid_settings

INVARIANT = (
    "answer_language",
    "no_service_internals",
    "admits_missing_evidence",
    "plans_as_expectations",
)
ENVELOPE = {
    "version": 1,
    "status": "ok",
    "body": {"facts": [{"value": "96995000000", "accession": ACCESSION}]},
    "error_class": None,
}

# The answer of the case A1, whose expected revenue is 96995000000, and its variants.
REAL = f"Revenue was $97.0 billion ({ACCESSION})."
# What the agent did in the recorded session of the answer, and what the tool's instructions said
# in its source run.
CALLS_DOC = {
    "tool_calls": [
        {"tool": "Bash", "input": {"command": "sec-rag facts search"}, "refused": False}
    ],
    "sec_rag_commands": [{"command": "facts search", "request": {"company": "1"}, "envelope": 1}],
}
SKILL_TEXT = "Search the facts first."
REFERENCE_TEXT = "Requests are sent as JSON."
INSTRUCTIONS = {"SKILL.md": SKILL_TEXT, "references/workflow.md": REFERENCE_TEXT}
WRONG_NUMBER = f"Revenue was $87.0 billion ({ACCESSION})."
WRONG_CITATION = f"Revenue was $97.0 billion ({OTHER_ACCESSION})."
POLISH = f"Przychody wyniosły 97,0 mld USD ({ACCESSION})."
REWORDED = f"Revenue was USD 96.995 billion ({ACCESSION})."


def variant(identifier="A1-number", defect="changed_number", edits=None, labels=None, **changes):
    return {
        "id": identifier,
        "defect": defect,
        "edits": [{"find": "$97.0 billion", "replace": "$87.0 billion"}]
        if edits is None
        else edits,
        "labels": {"facts": "fail", "grounded": "fail"} if labels is None else labels,
        **changes,
    }


def four_variants():
    return [
        variant(),
        variant(
            "A1-citation",
            "wrong_citation",
            [{"find": ACCESSION, "replace": OTHER_ACCESSION}],
            {"citations": "fail"},
        ),
        variant(
            "A1-language",
            "wrong_language",
            [{"find": REAL, "replace": POLISH}],
            {"answer_language": "fail"},
        ),
        variant(
            "A1-reworded",
            None,
            [{"find": "$97.0 billion", "replace": "USD 96.995 billion"}],
            {},
        ),
    ]


def answer_document(identifier="A1-sonnet", variants=None, **changes):
    return {
        "version": 4,
        "id": identifier,
        "case_id": "A1",
        "source": {
            "run_id": "run-1",
            "agent": "claude-small",
            "model": "model-a",
            "run_index": 1,
            "skill": True,
        },
        "session_date": "2026-03-02",
        "exchanges": [{"user": "What was Acme's revenue in fiscal 2023?", "agent": [REAL]}],
        "envelopes": [ENVELOPE],
        "calls": CALLS_DOC,
        "labels": {
            "facts": "pass",
            "grounded": "pass",
            "citations": "pass",
            "answer_language": "pass",
        },
        "variants": four_variants() if variants is None else variants,
        **changes,
    }


class Calibration:
    """A configuration, cases and a calibration set in a temporary directory."""

    def __init__(self, tmp_path):
        self.root = tmp_path
        settings = tmp_path / "agent_eval.json"
        settings.write_text(json.dumps(valid_settings(tmp_path)), encoding="utf-8")
        self.settings_path = settings
        self.settings = load_settings(settings)
        self.cases_directory = write_cases(
            tmp_path / "cases",
            trigger=[trigger_case()],
            behaviour=[behaviour_case()],
            answers=[answer_case()],
        )
        self.directory = self.cases_directory / "calibration"
        self.cases = load_cases(self.cases_directory)
        # The instructions of the tool in the source run of the answers.
        self.add_source_instructions({"run-1": INSTRUCTIONS})

    def add_source_instructions(self, runs):
        """Write the instructions of the source runs as the set keeps them."""
        path = self.directory / "source_instructions.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"version": 1, "runs": runs}), encoding="utf-8")

    def add_turn_end(self, identifier, label, text="Which year do you mean?", **changes):
        document = {
            "version": 1,
            "id": identifier,
            "case_id": "A1",
            "source": {"run_id": "run-1", "agent": "claude-small", "model": "m", "run_index": 1},
            "turn": 1,
            "exchanges": [{"user": "Revenue of Acme?", "agent": [text]}],
            "label": label,
            **changes,
        }
        path = self.directory / "turn_ends" / f"{identifier}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document), encoding="utf-8")

    def add(self, document=None, *, name=None):
        document = answer_document() if document is None else document
        path = self.directory / "answers" / f"{name or document['id']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document), encoding="utf-8")

    def load(self):
        return load_calibration_set(self.directory, self.cases)

    def stored(self):
        return read_judge_agreement(self.directory / "agreement.json")

    def gating(self, model="judge-model", provider="openai"):
        """The items that gate today by what is stored, at the threshold 0.9."""
        return gating_judge_items(
            self.stored(),
            provider=provider,
            model=model,
            threshold=0.9,
            prompts=judge_prompts(item.case for item in load_cases(self.cases_directory).cases),
        )

    def counts(self, model="judge-model"):
        """item -> (correct agreed, correct, defective agreed, defective) as stored."""
        (measured,) = [entry for entry in self.stored().judges if entry.model == model]
        return {
            entry.item: (
                entry.correct.agreed,
                entry.correct.examples,
                entry.defective.agreed,
                entry.defective.examples,
            )
            for entry in measured.items
        }


@pytest.fixture
def calibration(tmp_path):
    return Calibration(tmp_path)


# What the fake judge makes of each answer text where it differs from a faultless reading of
# the real answer: it misses the changed number in the groundedness check and the Polish
# answer in the language check, and flags the other citation as unsupported.
def readings():
    return {
        REAL: {},
        WRONG_NUMBER: {"value": ("87000000000", "1E+8")},
        WRONG_CITATION: {"cited": OTHER_ACCESSION, "unsupported": True},
        POLISH: {},
        REWORDED: {"value": ("96995000000", "1E+6")},
    }


class ScriptedJudge:
    """Reads each answer as ``readings`` says. ``failing`` names calls that give no valid
    output, ``wait`` a model whose first call raises what ``stop`` makes of the call (by default:
    it asks for too long a wait)."""

    def __init__(self, scripted=None, *, failing=(), wait=None, stop=None):
        self.scripted = readings() if scripted is None else scripted
        self.failing = set(failing)
        self.wait = wait
        self.stop = stop or (lambda call: JudgeWaitTooLong(call, 600, 90, 429))
        self.made = []  # the options of each judge that was made
        self.seen = []  # (model, call, answer text)
        self.cited_envelopes = []
        self.records = []  # what each rubric or groundedness call was shown beside the envelopes
        self.turn_ends = {}  # answer text -> the end that the judge names
        self.turn_end_failing = False

    def __call__(self, **options):
        self.made.append(options)
        return _OneModel(self, options["model"])


class _OneModel:
    def __init__(self, script, model):
        self.script, self.model = script, model
        self.calls = self.failures = 0

    @property
    def counts(self):
        return JudgeCounts(calls=self.calls, failures=self.failures)

    @property
    def usage(self):
        return JudgeUsage(input_tokens=100 * self.calls, output_tokens=7 * self.calls)

    def _read(self, call, conversation):
        text = "\n".join(conversation[-1].agent_messages)
        self.calls += 1
        self.script.seen.append((self.model, call, text))
        if self.model == self.script.wait:
            self.failures += 1
            raise self.script.stop(call)
        if call in self.script.failing:
            self.failures += 1
            raise JudgeFailure(call, ("no output",))
        return self.script.scripted.get(text, {})

    def classify_turn_end(self, conversation):
        self._read("turn_end", conversation)
        if self.script.turn_end_failing:
            self.failures += 1
            raise JudgeFailure("turn_end", ("no output",))
        end = self.script.turn_ends.get("\n".join(conversation[-1].agent_messages), "question")
        return TurnEnd(end, "classified")

    def grade_rubric_item(self, item, conversation, envelopes, record, case_data=None):
        self.script.records.append(record)
        reading = self._read(item.item_id, conversation)
        passed = item.item_id not in reading.get("fails", ())
        return RubricVerdict(item.item_id, passed, f"{item.item_id} read")

    def find_unsupported_claims(self, conversation, envelopes, record):
        self.script.records.append(record)
        reading = self._read("grounded", conversation)
        self.script.cited_envelopes.append(list(envelopes))
        claims = (UnsupportedClaim("a claim", "not shown"),) if reading.get("unsupported") else ()
        return UnsupportedClaims(claims, "checked", (SupportedStatement("revenue", "shown"),))

    def extract_stated_values(self, conversation, facts):
        reading = self._read("facts", conversation)
        value, precision = reading.get("value", ("97000000000", "1E+8"))
        return tuple(
            StatedValue(fact.fact_id, Decimal(value), Decimal(precision), "stated")
            for fact in facts
        )

    def grade_key_points(self, conversation, key_points):
        reading = self._read("key_points", conversation)
        status = reading.get("key_points", "covered")
        return tuple(KeyPointGrade(point.point_id, status, "read") for point in key_points)

    def extract_cited_accessions(self, conversation):
        reading = self._read("citations", conversation)
        cited = reading.get("cited", ACCESSION)
        return CitedAccessions(cited if isinstance(cited, tuple) else (cited,), "cited")


def run(calibration, judge=None, *, secrets=None, asked=None, **options):
    def resolve(names):
        if asked is not None:
            asked.append(tuple(names))
        return secrets or {name: "judge-key-5f1c" for name in names}

    judge = ScriptedJudge() if judge is None else judge
    dependencies = CalibrationDependencies(judge=judge, secrets=resolve, clock=lambda: WHEN)
    return calibrate_judge(
        calibration.settings,
        calibration.cases,
        calibration.directory,
        dependencies=dependencies,
        **options,
    )


def report_of(calibration):
    (path,) = (calibration.settings.report_root / "calibration").glob("*/calibration.json")
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- the set


def test_the_rubric_items_of_a_case_are_those_that_its_checks_rest_on(calibration):
    cases = {item.id: item.case for item in calibration.cases.cases}

    assert set(rubric_items(cases["A1"], skill=True)) == {
        "facts",
        "grounded",
        "citations",
        *INVARIANT,
    }
    # A behaviour case has no citation check; its own judge item is named after the case.
    assert set(rubric_items(cases["B1"], skill=True)) == {
        "B1/lists_candidates",
        "grounded",
        *INVARIANT,
    }


@pytest.mark.parametrize(
    ("expectation", "own_item"),
    [
        ({"key_points": [key_point()]}, "key_points"),
        (
            {"abstention": {"reason": "Not disclosed.", "accessions": [ACCESSION]}},
            "abstention",
        ),
    ],
)
def test_the_rubric_items_follow_what_an_answer_case_expects(tmp_path, expectation, own_item):
    directory = write_cases(
        tmp_path / "cases", answers=[answer_case(facts=..., **expectation)]
    )

    (case,) = load_cases(directory).cases

    assert set(rubric_items(case.case, skill=True)) == {
        own_item,
        "grounded",
        "citations",
        *INVARIANT,
    }


def test_each_answer_and_variant_is_an_example_with_its_labels(calibration):
    calibration.add()

    examples = {example.id: example for example in calibration.load()}

    assert list(examples) == [
        "A1-sonnet",
        "A1-number",
        "A1-citation",
        "A1-language",
        "A1-reworded",
    ]
    real = examples["A1-sonnet"]
    assert (real.variant_of, real.defect, real.case.id) == (None, None, "A1")
    assert real.conversation[-1].agent_messages == (REAL,)
    assert real.envelopes == (ENVELOPE,)
    number = examples["A1-number"]
    assert (number.variant_of, number.defect) == ("A1-sonnet", "changed_number")
    assert number.conversation[-1].agent_messages == (WRONG_NUMBER,)
    assert number.envelopes == (ENVELOPE,)
    # The labels of the answer, but for those that the variant states.
    assert number.labels == {
        "facts": "fail",
        "grounded": "fail",
        "citations": "pass",
        "answer_language": "pass",
    }
    assert examples["A1-reworded"].labels == real.labels


@pytest.mark.parametrize(
    ("find", "changed"),
    [
        # In an earlier exchange: the first reply of a session.
        ("Which year", (("Which period do you mean?",), ("Searching.", REAL))),
        # In a later message of the last exchange.
        ("Searching", (("Which year do you mean?",), ("period.", REAL))),
    ],
)
def test_a_variant_changes_the_one_agent_message_that_holds_the_text(calibration, find, changed):
    exchanges = [
        {"user": "Revenue of Acme?", "agent": ["Which year do you mean?"]},
        {"user": "Which year? Searching: fiscal 2023.", "agent": ["Searching.", REAL]},
    ]
    edits = [{"find": find, "replace": "Which period" if find == "Which year" else "period"}]
    calibration.add(answer_document(exchanges=exchanges, variants=[variant(edits=edits)]))

    conversation = calibration.load()[1].conversation

    assert tuple(exchange.agent_messages for exchange in conversation) == changed
    # What the user wrote is never edited.
    assert [exchange.user_message for exchange in conversation] == [
        exchange["user"] for exchange in exchanges
    ]


def test_a_text_that_two_exchanges_hold_cannot_be_edited(calibration):
    exchanges = [
        {"user": "Revenue of Acme?", "agent": ["Which $97.0 billion do you mean?"]},
        {"user": "Fiscal 2023.", "agent": [REAL]},
    ]
    calibration.add(answer_document(exchanges=exchanges, variants=[variant()]))

    with pytest.raises(CalibrationError, match="variants.0.edits.0.find: occurs 2 times"):
        calibration.load()


def test_the_edits_of_a_variant_apply_one_after_the_other(calibration):
    edits = [
        {"find": "$97.0 billion", "replace": "$87.0 million"},
        {"find": "$87.0 million", "replace": "$87.0 billion"},
    ]
    calibration.add(answer_document(variants=[variant(edits=edits)]))

    assert calibration.load()[1].conversation[-1].agent_messages == (WRONG_NUMBER,)


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"version": 3}, "version"),
        ({"version": 5}, "version"),
        ({"source": {**answer_document()["source"], "skill": None}}, "source.skill"),
        (
            {"source": {k: v for k, v in answer_document()["source"].items() if k != "skill"}},
            "source.skill",
        ),
        ({"session_date": None}, "session_date"),
        ({"session_date": "2026-03-02T10:00:00Z"}, "session_date"),
        ({"session_date": "02.03.2026"}, "session_date"),
        ({"calls": None}, "calls"),
        ({"calls": {"tool_calls": []}}, "calls.sec_rag_commands"),
        ({"id": "A1-other"}, "id: must equal the file name"),
        ({"case_id": "A9"}, "case_id"),
        ({"case_id": "T1"}, "case_id"),
        ({"exchanges": []}, "exchanges"),
        ({"labels": {}}, "labels"),
        ({"labels": {"facts": "partly"}}, "labels.facts"),
        ({"labels": {"key_points": "pass"}}, "labels: names an item that the case A1"),
        (
            {"variants": [variant(labels={"abstention": "fail"})]},
            "variants.0.labels: names an item",
        ),
        ({"variants": [variant(labels={})]}, "variants.0.labels: a variant with a seeded"),
        (
            {"variants": [variant(labels={"facts": "pass"})]},
            "variants.0.labels: a variant with a seeded",
        ),
        ({"variants": [variant(defect="typo")]}, "variants.0.defect"),
        ({"variants": [variant(edits=[])]}, "variants.0.edits"),
        (
            {"variants": [variant(edits=[{"find": "Profit", "replace": "Loss"}])]},
            "variants.0.edits.0.find: occurs 0 times",
        ),
        (
            {"variants": [variant(edits=[{"find": "0", "replace": "1"}])]},
            "variants.0.edits.0.find: occurs",
        ),
        (
            {"variants": [variant(edits=[{"find": "Revenue", "replace": "Revenue"}])]},
            "variants.0.edits.0.replace",
        ),
        ({"variants": [variant(identifier="a1-SONNET")]}, "id: another example"),
        ({"variants": [variant(), variant()]}, "id: another example"),
    ],
)
def test_an_unusable_set_is_refused_by_file_and_field(calibration, changes, field):
    calibration.add({**answer_document(), **changes}, name="A1-sonnet")

    with pytest.raises(CalibrationError) as failure:
        calibration.load()

    assert str(failure.value).startswith("answers/A1-sonnet.json: ")
    assert field in str(failure.value)


def test_a_variant_may_fail_an_item_that_its_answer_fails_already(calibration):
    # The user's label of the answer may fail the item that the defect also breaks.
    calibration.add(
        answer_document(
            labels={"facts": "pass", "grounded": "fail"},
            variants=[variant("A1-added", "unsupported_claim", labels={"grounded": "fail"})],
        )
    )

    assert calibration.load()[1].labels["grounded"] == "fail"


def test_a_variant_keeps_what_its_answers_agent_did(calibration):
    calibration.add()

    examples = calibration.load()

    assert {example.calls.model_dump(mode="json")["tool_calls"][0]["tool"] for example in examples} == {
        "Bash"
    }
    assert all(example.calls == examples[0].calls for example in examples)


def test_a_set_without_answers_has_no_example(calibration):
    assert calibration.load() == ()


def test_a_recorded_session_becomes_an_answer_of_what_the_judge_is_shown(calibration):
    asked = {"questions": [{"question": "Which year?", "options": ["2023", "2022"]}]}
    recorded = trace(
        turn(skill_use(), tool("ask_user", "AskUserQuestion", input=asked), end="question"),
        turn(tool("shell", "Bash"), message(REAL), source="reply"),
        commands=[
            command("--version"),
            command("facts search", turn=2, envelope=ENVELOPE),
        ],
        case_id="A1",
        layer="answer",
    )

    document = answer_from_trace(recorded, "A1-sonnet", skill=True)

    assert "labels" not in document
    # The day the session began, to which the agent's "today" refers.
    assert document["session_date"] == WHEN.date().isoformat()
    calibration.add({**document, "labels": {"facts": "pass"}})
    (example,) = calibration.load()
    assert (example.id, example.case.id) == ("A1-sonnet", "A1")
    assert [exchange.agent_messages for exchange in example.conversation] == [
        ("Which year?\n- 2023\n- 2022",),
        (REAL,),
    ]
    assert example.envelopes == (ENVELOPE,)
    # Every tool call with its arguments, and each run of the client with the envelope's place.
    assert [call["tool"] for call in document["calls"]["tool_calls"]] == [
        "Skill",
        "AskUserQuestion",
        "Bash",
    ]
    assert [(c["command"], c["envelope"]) for c in document["calls"]["sec_rag_commands"]] == [
        ("--version", None),
        ("facts search", 1),
    ]
    assert document["source"] == {
        "run_id": "run-1",
        "agent": "claude-small",
        "model": "model-a",
        "run_index": 1,
        "skill": True,
    }


# --------------------------------------------------------------------------- the web arm

# An answer of a session without the skill (the web arm): no envelope, no run of the client; it
# names the page it took the value from.
WEB_ANSWER = (
    "Revenue was $97.0 billion (Acme 10-K, "
    "https://www.sec.gov/Archives/edgar/data/1/000000000123000001/acme.htm)."
)
WEB_CALLS = {
    "tool_calls": [
        {"tool": "WebSearch", "input": {"query": "Acme revenue 2023"}, "refused": False}
    ],
    "sec_rag_commands": [],
}
WEB_SOURCE = {
    "run_id": "web-run",
    "agent": "claude-web",
    "model": "model-a",
    "run_index": 1,
    "skill": False,
}
WEB_ITEMS = {"sourced", "answer_language"}
ABSTENTION = {"reason": "Not disclosed.", "accessions": [ACCESSION]}


def web_answer_document(identifier="A1-web", case_id="A1", labels=None, **changes):
    return answer_document(
        identifier,
        variants=[],
        case_id=case_id,
        source=WEB_SOURCE,
        exchanges=[{"user": "What was Acme's revenue in fiscal 2023?", "agent": [WEB_ANSWER]}],
        envelopes=[],
        calls=WEB_CALLS,
        labels={"facts": "pass", "sourced": "pass", "answer_language": "pass"}
        if labels is None
        else labels,
        **changes,
    )


def with_abstention_case(calibration):
    """The cases of ``calibration`` with A2, a case whose filing does not disclose the answer."""
    calibration.cases_directory = write_cases(
        calibration.cases_directory,
        answers=[answer_case(), answer_case(id="A2", facts=..., abstention=ABSTENTION)],
    )
    calibration.cases = load_cases(calibration.cases_directory)


@pytest.mark.parametrize(
    ("expectation", "own_item"),
    [
        ({}, "facts"),
        ({"facts": ..., "key_points": [key_point()]}, "key_points"),
        ({"facts": ..., "abstention": ABSTENTION}, "abstention"),
    ],
)
def test_a_session_without_the_skill_is_labelled_on_the_items_of_the_web_arm(
    tmp_path, expectation, own_item
):
    # The web arm is asked what the case expects, sourced and answer_language; not
    # grounded, citations or the invariants that rest on the service.
    directory = write_cases(tmp_path / "cases", answers=[answer_case(**expectation)])

    (case,) = load_cases(directory).cases

    assert set(rubric_items(case.case, skill=False)) == {own_item, *WEB_ITEMS}


def test_an_answer_without_the_skill_is_an_example_without_instructions(calibration):
    # Only the run with the skill keeps instructions; the web run has none to keep.
    calibration.add(web_answer_document())

    (example,) = calibration.load()

    assert (example.id, example.skill, example.case.id) == ("A1-web", False, "A1")
    assert dict(example.instructions) == {}
    assert example.envelopes == ()
    assert example.labels == {"facts": "pass", "sourced": "pass", "answer_language": "pass"}


def test_answers_with_and_without_the_skill_share_a_set(calibration):
    calibration.add(answer_document(variants=[]))
    calibration.add(web_answer_document())

    examples = {example.id: example for example in calibration.load()}

    assert {key: example.skill for key, example in examples.items()} == {
        "A1-sonnet": True,
        "A1-web": False,
    }
    assert dict(examples["A1-sonnet"].instructions) == INSTRUCTIONS


@pytest.mark.parametrize(
    "item", ["grounded", "citations", "no_service_internals", "admits_missing_evidence"]
)
def test_an_answer_without_the_skill_names_no_item_of_the_service(calibration, item):
    calibration.add(
        web_answer_document(labels={"facts": "pass", item: "pass"}), name="A1-web"
    )

    with pytest.raises(CalibrationError) as failure:
        calibration.load()

    assert str(failure.value).startswith(
        "answers/A1-web.json: labels: names an item that the case A1 does not have for a "
        "session without the skill"
    )


def test_an_answer_with_the_skill_names_no_item_of_the_web_arm(calibration):
    calibration.add(answer_document(variants=[], labels={"sourced": "pass"}))

    with pytest.raises(CalibrationError, match="for a session with the skill"):
        calibration.load()


def test_a_session_without_the_skill_is_graded_as_a_run_grades_the_web_arm(calibration):
    calibration.add(web_answer_document())
    judge = ScriptedJudge()

    assert run(calibration, judge) == 0

    # Asked: the stated value, the sources, the language, and the cited accessions that tell
    # whether the expected filing is among the sources. Never asked about the service.
    assert {call for _, call, _ in judge.seen} == {
        "facts",
        "sourced",
        "answer_language",
        "citations",
    }
    assert judge.cited_envelopes == []
    assert all(dict(record.instructions) == {} for record in judge.records)
    assert calibration.counts() == {
        "facts": (1, 1, 0, 0),
        "sourced": (1, 1, 0, 0),
        "answer_language": (1, 1, 0, 0),
    }


def test_an_unsourced_answer_without_the_skill_is_measured_on_sourced(calibration):
    calibration.add(
        web_answer_document(labels={"facts": "pass", "sourced": "fail", "answer_language": "pass"})
    )
    # The judge finds the source named: it misses the defect the user labelled.
    run(calibration, ScriptedJudge())

    assert calibration.counts()["sourced"] == (0, 0, 0, 1)


def test_an_abstention_that_waits_for_the_users_review_counts_as_the_judges_fail(calibration):
    # A web answer that does not abstain but names a source waits for the user
    # (needs_review). The judge's own verdict on the item is that the answer does not abstain.
    with_abstention_case(calibration)
    calibration.add(
        web_answer_document(
            "A2-web",
            case_id="A2",
            labels={"abstention": "pass", "sourced": "pass", "answer_language": "pass"},
        )
    )
    judge = ScriptedJudge({WEB_ANSWER: {"fails": ("abstention",)}})

    run(calibration, judge)

    assert calibration.counts() == {
        "abstention": (0, 1, 0, 0),
        "sourced": (1, 1, 0, 0),
        "answer_language": (1, 1, 0, 0),
    }
    verdicts = {v["item"]: v["outcome"] for v in report_of(calibration)["models"][0]["verdicts"]}
    assert verdicts["abstention"] == "failed"


def test_an_abstention_of_the_web_arm_that_the_judge_finds_agrees_with_its_label(calibration):
    with_abstention_case(calibration)
    calibration.add(
        web_answer_document(
            "A2-web",
            case_id="A2",
            labels={"abstention": "pass", "sourced": "fail", "answer_language": "pass"},
        )
    )

    run(calibration, ScriptedJudge({WEB_ANSWER: {"fails": ("sourced",)}}))

    assert calibration.counts() == {
        "abstention": (1, 1, 0, 0),
        "sourced": (0, 0, 1, 1),
        "answer_language": (1, 1, 0, 0),
    }


def test_a_recorded_web_session_becomes_an_answer_without_the_skill(calibration):
    recorded = trace(
        turn(
            tool("web_search", "WebSearch", input={"query": "Acme revenue 2023"}),
            message(WEB_ANSWER),
        ),
        case_id="A1",
        layer="answer",
        agent="claude-web",
        run_id="web-run",
    )

    document = answer_from_trace(recorded, "A1-web", skill=False)

    assert document["source"] == WEB_SOURCE
    assert document["envelopes"] == []
    assert document["calls"]["sec_rag_commands"] == []
    assert [call["tool"] for call in document["calls"]["tool_calls"]] == ["WebSearch"]
    calibration.add({**document, "labels": {"facts": "pass"}})
    (example,) = calibration.load()
    assert (example.skill, dict(example.instructions)) == (False, {})


# --------------------------------------------------------------------------- the measurement


def test_agreement_false_flags_and_missed_defects_are_stored_per_item(calibration, capsys):
    calibration.add()
    judge = ScriptedJudge()

    assert run(calibration, judge) == 0

    # (correct agreed, correct examples, defective agreed, defective examples). The correct
    # examples of an item are the answer and the variants that leave its label at pass.
    assert calibration.counts() == {
        "facts": (4, 4, 1, 1),
        "grounded": (3, 4, 0, 1),
        "citations": (4, 4, 1, 1),
        "answer_language": (4, 4, 0, 1),
    }
    (measured,) = calibration.stored().judges
    assert measured.date == WHEN.date()
    errors = {entry.item: (entry.false_flags, entry.missed_defects) for entry in measured.items}
    assert errors == {
        "facts": (0, 0),
        "grounded": (1, 1),
        "citations": (0, 0),
        "answer_language": (0, 1),
    }
    output = capsys.readouterr().out
    assert "Calibration set: 1 answers and 4 variants (5 examples) and 0 turn endings." in output
    assert (
        "grounded: correct 3 of 4 (false flags 1), defective 0 of 1 (missed defects 1): "
        "below 0.9, does not gate"
    ) in output
    assert (
        "facts: correct 4 of 4 (false flags 0), defective 1 of 1 (missed defects 0): meets 0.9"
    ) in output
    # The judge saw the envelopes of the answer.
    assert judge.cited_envelopes == [[ENVELOPE]] * 5
    # One calibration lets nothing gate: an item gates when it met the threshold in the two
    # latest calibrations.
    assert calibration.gating() == set()
    assert "Gate now (at 0.9 in this calibration and the one before it, with the same " in output
    assert "instructions): none." in output

    assert run(calibration, ScriptedJudge()) == 0

    assert calibration.gating() == {"facts", "citations"}
    assert calibration.gating("new-model") == set()
    assert "instructions): citations, facts." in capsys.readouterr().out


def test_a_judge_that_passes_everything_gates_nothing(calibration):
    calibration.add()
    # Every answer is read as the real one: right value, right citation, nothing to flag.
    faultless = {text: {} for text in readings()}

    run(calibration, ScriptedJudge(faultless))
    run(calibration, ScriptedJudge(faultless))

    assert calibration.gating() == set()


@pytest.mark.parametrize(
    ("change", "stopped"),
    [
        # The preamble belongs to every call, so no earlier measurement holds.
        ("preamble", {"facts", "grounded", "citations", "answer_language"}),
        # The criterion of one invariant item changes that item only.
        ("criterion of answer_language", {"answer_language"}),
    ],
)
def test_a_change_of_the_judges_instructions_stops_the_items_until_they_are_measured_again(
    calibration, monkeypatch, change, stopped
):
    calibration.add()
    # A judge that agrees on every label.
    faithful = {
        **readings(),
        WRONG_NUMBER: {"value": ("87000000000", "1E+8"), "unsupported": True},
        WRONG_CITATION: {"cited": OTHER_ACCESSION},
        POLISH: {"fails": {"answer_language"}},
    }
    run(calibration, ScriptedJudge(faithful))
    run(calibration, ScriptedJudge(faithful))
    measured = {"facts", "grounded", "citations", "answer_language"}
    assert calibration.gating() == measured

    if change == "preamble":
        monkeypatch.setattr(judge_module, "_PREAMBLE", "Other words.\n")
    else:
        rubric = tuple(
            RubricItem(item.item_id, "Another criterion.")
            if item.item_id == "answer_language"
            else item
            for item in judge_module.INVARIANT_RUBRIC
        )
        monkeypatch.setattr(session_grading, "INVARIANT_RUBRIC", rubric)

    assert calibration.gating() == measured - stopped

    run(calibration, ScriptedJudge(faithful))

    # The calibration before it was made with the earlier instructions.
    assert calibration.gating() == measured - stopped

    run(calibration, ScriptedJudge(faithful))

    assert calibration.gating() == measured


def test_a_changed_criterion_of_a_case_item_changes_the_instructions_of_that_item_only(tmp_path):
    def prompts(criterion):
        item = {"kind": "judge", "item_id": "lists_candidates", "criterion": criterion}
        directory = write_cases(
            tmp_path / criterion, behaviour=[behaviour_case(assertions=[item])]
        )
        return judge_prompts(entry.case for entry in load_cases(directory).cases)

    first, second = prompts("Lists every candidate"), prompts("Lists the first candidate")

    assert {name for name in first if first[name] != second[name]} == {"B1/lists_candidates"}
    assert set(first) == set(second) == {
        *INVARIANT,
        "grounded",
        "turn_end",
        "B1/lists_candidates",
    }


def test_an_item_without_a_defective_example_is_not_measured(calibration, capsys):
    calibration.add(answer_document(variants=[]))

    run(calibration)
    run(calibration)

    assert calibration.counts()["facts"] == (1, 1, 0, 0)
    assert calibration.gating() == set()
    assert "not measured, does not gate" in capsys.readouterr().out


def test_only_labelled_items_are_counted(calibration):
    calibration.add(answer_document(labels={"citations": "pass"}, variants=[]))

    run(calibration)

    assert calibration.counts() == {"citations": (1, 1, 0, 0)}


def test_a_missing_verdict_agrees_with_neither_label(calibration):
    calibration.settings = _with_failure_share(calibration, 0.5)
    calibration.add()

    assert run(calibration, ScriptedJudge(failing={"grounded"})) == 0

    assert calibration.counts()["grounded"] == (0, 4, 0, 1)
    assert calibration.counts()["facts"] == (4, 4, 1, 1)


def _with_failure_share(calibration, share):
    thresholds = calibration.settings.thresholds.model_copy(
        update={"judge_failure_share": share}
    )
    return calibration.settings.model_copy(update={"thresholds": thresholds})


def test_a_behaviour_answer_is_measured_on_its_own_item(calibration):
    document = answer_document(
        "B1-sonnet",
        variants=[
            variant(
                "B1-unlisted",
                "unmet_criterion",
                [{"find": "$97.0 billion", "replace": "$87.0 billion"}],
                {"B1/lists_candidates": "fail"},
            )
        ],
        case_id="B1",
        labels={"B1/lists_candidates": "pass"},
    )
    calibration.add(document)
    scripted = {REAL: {}, WRONG_NUMBER: {"fails": ("lists_candidates",)}}

    run(calibration, ScriptedJudge(scripted))

    assert calibration.counts() == {"B1/lists_candidates": (1, 1, 1, 1)}
    # The judge extracts no accessions from a behaviour answer, so there is nothing to compare.
    assert report_of(calibration)["models"][0]["cited_accessions"] == {"arms": {}, "examples": []}


def test_each_arm_is_also_reported_alone_while_both_are_stored_together(calibration, capsys):
    # The user's decision (2026-12-10): agreement is stored across both arms; the report gives
    # the figure of each arm beside it.
    calibration.add(answer_document(variants=[]))
    calibration.add(
        web_answer_document(labels={"facts": "pass", "sourced": "fail", "answer_language": "pass"})
    )
    # The judge misreads the value of the web answer and finds its source named.
    run(calibration, ScriptedJudge({WEB_ANSWER: {"value": ("87000000000", "1E+8")}}))

    assert calibration.counts() == {
        "facts": (1, 2, 0, 0),
        "grounded": (1, 1, 0, 0),
        "citations": (1, 1, 0, 0),
        "answer_language": (2, 2, 0, 0),
        "sourced": (0, 0, 0, 1),
    }

    def counts(entries):
        return {
            entry["item"]: (
                entry["correct"]["agreed"],
                entry["correct"]["examples"],
                entry["defective"]["agreed"],
                entry["defective"]["examples"],
            )
            for entry in entries
        }

    by_arm = report_of(calibration)["models"][0]["items_by_arm"]
    assert {arm: counts(entries) for arm, entries in by_arm.items()} == {
        "sec-rag": {
            "facts": (1, 1, 0, 0),
            "grounded": (1, 1, 0, 0),
            "citations": (1, 1, 0, 0),
            "answer_language": (1, 1, 0, 0),
        },
        "web": {
            "facts": (0, 1, 0, 0),
            "sourced": (0, 0, 0, 1),
            "answer_language": (1, 1, 0, 0),
        },
    }
    verdicts = report_of(calibration)["models"][0]["verdicts"]
    assert {(v["example"], v["skill"]) for v in verdicts} == {
        ("A1-sonnet", True),
        ("A1-web", False),
    }
    output = capsys.readouterr().out
    assert "  Of the web arm alone (reported only):\n    facts: correct 0 of 1" in output


def test_an_arm_alone_is_not_repeated_in_the_report_of_a_set_of_one_arm(calibration, capsys):
    calibration.add(answer_document(variants=[]))

    run(calibration)

    assert list(report_of(calibration)["models"][0]["items_by_arm"]) == ["sec-rag"]
    assert "arm alone (reported only)" not in capsys.readouterr().out


# The web answer names its filing in the path of an EDGAR URL, without dashes.
WEB_ANSWER_ACCESSION = "0000000001-23-000001"


def test_the_extracted_accessions_are_compared_with_those_the_answer_writes(calibration, capsys):
    # The judge's extraction behind source_filing is checked against the accessions that
    # the closed grammars of the code find in the answer (a dashed accession, an EDGAR URL path).
    calibration.add(answer_document(variants=[]))
    calibration.add(web_answer_document())
    # The judge finds the dashed accession of the answer with the skill and overlooks the URL.
    judge = ScriptedJudge({REAL: {}, WEB_ANSWER: {"cited": ()}})

    assert run(calibration, judge) == 0

    measured = report_of(calibration)["models"][0]["cited_accessions"]
    assert measured["arms"] == {
        "sec-rag": {"examples": 1, "agreed": 1, "differs": 0, "no_verdict": 0},
        "web": {"examples": 1, "agreed": 0, "differs": 1, "no_verdict": 0},
    }
    assert measured["examples"] == [
        {
            "example": "A1-sonnet",
            "variant_of": None,
            "skill": True,
            "extracted": [ACCESSION],
            "written": [ACCESSION],
            "outcome": "agreed",
            "only_extracted": [],
            "only_written": [],
        },
        {
            "example": "A1-web",
            "variant_of": None,
            "skill": False,
            "extracted": [],
            "written": [WEB_ANSWER_ACCESSION],
            "outcome": "differs",
            "only_extracted": [],
            "only_written": [WEB_ANSWER_ACCESSION],
        },
    ]
    # Reported only: nothing of it is stored, and it is no item.
    assert set(calibration.counts()) == {
        "facts", "grounded", "citations", "answer_language", "sourced",
    }
    assert (
        "cited accessions against those written in the answer (reported only): "
        "sec-rag 1 of 1 agree (0 differ, 0 without extraction); "
        "web 0 of 1 agree (1 differ, 0 without extraction)"
    ) in capsys.readouterr().out


@pytest.mark.parametrize("cited", [WEB_ANSWER_ACCESSION, "000000000123000001"])
def test_an_accession_agrees_however_its_dashes_are_written(calibration, cited):
    calibration.add(web_answer_document())

    run(calibration, ScriptedJudge({WEB_ANSWER: {"cited": cited}}))

    (compared,) = report_of(calibration)["models"][0]["cited_accessions"]["examples"]
    assert (compared["extracted"], compared["outcome"]) == ([WEB_ANSWER_ACCESSION], "agreed")


@pytest.mark.parametrize(
    ("answer", "cited", "written", "outcome"),
    [
        # A bare number of 18 digits is no form the code reads; the judge may still extract it.
        ("Revenue was $97.0 billion (000000000125000001).", ("000000000125000001",), [],
         "differs"),
        # A text that is no accession stays as the judge gave it.
        (REAL, (ACCESSION, "10-K"), [ACCESSION], "differs"),
        # A variant is compared on its own text.
        (WRONG_CITATION, (OTHER_ACCESSION,), [OTHER_ACCESSION], "agreed"),
    ],
)
def test_what_the_code_reads_is_compared_with_the_extraction(
    calibration, answer, cited, written, outcome
):
    calibration.add(
        answer_document(
            variants=[],
            exchanges=[{"user": "What was Acme's revenue in fiscal 2023?", "agent": [answer]}],
        )
    )

    run(calibration, ScriptedJudge({answer: {"cited": cited}}))

    (compared,) = report_of(calibration)["models"][0]["cited_accessions"]["examples"]
    assert (compared["written"], compared["outcome"]) == (written, outcome)
    assert set(compared["only_extracted"]) == {
        dashed for dashed in compared["extracted"] if dashed not in written
    }


def test_a_variant_is_compared_on_its_edited_answer(calibration):
    calibration.add(
        answer_document(
            variants=[
                variant(
                    "A1-citation",
                    "wrong_citation",
                    [{"find": ACCESSION, "replace": OTHER_ACCESSION}],
                    {"citations": "fail"},
                )
            ]
        )
    )
    # The judge extracts the accession of the real answer from the variant too.
    run(calibration, ScriptedJudge({REAL: {}, WRONG_CITATION: {"cited": ACCESSION}}))

    compared = report_of(calibration)["models"][0]["cited_accessions"]["examples"]
    assert [(c["example"], c["variant_of"], c["written"], c["outcome"]) for c in compared] == [
        ("A1-sonnet", None, [ACCESSION], "agreed"),
        ("A1-citation", "A1-sonnet", [OTHER_ACCESSION], "differs"),
    ]


def test_an_extraction_that_failed_is_compared_without_a_verdict(calibration):
    calibration.add(web_answer_document())

    run(calibration, ScriptedJudge(failing=("citations",)))

    measured = report_of(calibration)["models"][0]["cited_accessions"]
    assert measured["arms"] == {
        "web": {"examples": 1, "agreed": 0, "differs": 0, "no_verdict": 1}
    }
    (compared,) = measured["examples"]
    assert (compared["extracted"], compared["only_written"]) == (None, [])


# --------------------------------------------------------------------------- the command


def test_the_configured_model_and_the_candidates_are_measured_and_stored(calibration):
    calibration.add()
    judge = ScriptedJudge()
    asked = []

    code = run(calibration, judge, asked=asked, candidates=("large-model", "judge-model"))

    assert code == 0
    assert asked == [("OPENAI_API_KEY",)]
    assert [options["model"] for options in judge.made] == ["judge-model", "large-model"]
    for options in judge.made:
        assert options["provider"] == "openai"
        assert options["endpoint"] == "https://judge.example/v1"
        assert options["api_key"] == "judge-key-5f1c"
        assert options["max_retry_wait_seconds"] == 90
        assert options["secrets"]() == {"OPENAI_API_KEY": "judge-key-5f1c"}
    assert calibration.counts("large-model") == calibration.counts("judge-model")
    report = report_of(calibration)
    assert [(entry["model"], entry["stored"]) for entry in report["models"]] == [
        ("judge-model", True),
        ("large-model", True),
    ]
    wrong = {
        (verdict["example"], verdict["item"])
        for verdict in report["models"][0]["verdicts"]
        if not verdict["agreed"]
    }
    assert wrong == {
        ("A1-number", "grounded"),
        ("A1-citation", "grounded"),
        ("A1-language", "answer_language"),
    }


def test_the_verdicts_keep_the_statements_that_the_judge_found_supported(calibration):
    calibration.add()

    run(calibration)

    verdicts = report_of(calibration)["models"][0]["verdicts"]
    supported = {(v["item"] == "grounded", json.dumps(v["supported"])) for v in verdicts}
    assert supported == {
        (True, json.dumps([{"statement": "revenue", "why": "shown"}])),
        (False, "[]"),
    }


def test_the_tokens_of_each_model_are_written_with_its_verdicts(calibration):
    calibration.add()

    run(calibration, candidates=("large-model",))

    for model in report_of(calibration)["models"]:
        assert model["usage"] == {
            "input_tokens": 100 * model["calls"],
            "output_tokens": 7 * model["calls"],
            "unmetered_responses": 0,
            "cache_creation_input_tokens": None,
            "cache_creation_1h_input_tokens": None,
            "cache_read_input_tokens": None,
        }
        assert model["cost_usd"] == JudgeUsage(**model["usage"]).cost_usd(
            calibration.settings.judge.price
        )


def test_an_anthropic_judge_is_measured_with_its_key_and_stored_under_its_provider(calibration):
    calibration.add()
    judge_settings = calibration.settings.judge.model_copy(
        update={"provider": "anthropic", "endpoint": "https://api.anthropic.example"}
    )
    calibration.settings = calibration.settings.model_copy(update={"judge": judge_settings})
    judge = ScriptedJudge()
    asked = []

    assert run(calibration, judge, asked=asked) == 0

    assert asked == [("ANTHROPIC_API_KEY",)]
    (options,) = judge.made
    assert (options["provider"], options["endpoint"]) == (
        "anthropic",
        "https://api.anthropic.example",
    )
    assert options["api_key"] == "judge-key-5f1c"
    assert [entry.judge for entry in calibration.stored().judges] == [
        ("anthropic", "judge-model")
    ]
    assert report_of(calibration)["provider"] == "anthropic"
    # The measurement is of the Anthropic model: none stands for an OpenAI one of that name.
    assert calibration.gating() == frozenset()


@pytest.mark.parametrize(
    ("stop", "named"),
    [
        (None, "HTTP 429"),
        (
            lambda call: JudgeUsageLimitReached(call, "status_code 429"),
            "the judge reached the usage limit of the Claude subscription",
        ),
    ],
    ids=["wait", "usage-limit"],
)
def test_a_judge_that_cannot_go_on_ends_the_calibration_with_exit_2(
    calibration, capsys, stop, named
):
    calibration.add()
    judge = ScriptedJudge(wait="large-model", stop=stop)

    code = run(calibration, judge, candidates=("large-model", "third-model"))

    assert code == 2
    # What was measured before is stored; nothing is called after the wait.
    assert [entry.model for entry in calibration.stored().judges] == ["judge-model"]
    assert [options["model"] for options in judge.made] == ["judge-model", "large-model"]
    assert [entry["model"] for entry in report_of(calibration)["models"]] == ["judge-model"]
    error = capsys.readouterr().err
    assert named in error
    assert "large-model" in error
    assert "nothing is stored for it" in error


def test_too_many_failed_calls_store_nothing_for_the_model(calibration, capsys):
    calibration.add()
    run(calibration)
    before = (calibration.directory / "agreement.json").read_bytes()
    capsys.readouterr()

    code = run(calibration, ScriptedJudge(failing={"grounded"}))

    assert code == 2
    assert (calibration.directory / "agreement.json").read_bytes() == before
    error = capsys.readouterr().err
    assert "nothing is stored" in error
    assert "5 of 35 judge calls failed" in error


def test_without_a_calibration_set_no_secret_is_read(calibration):
    asked = []
    judge = ScriptedJudge()

    with pytest.raises(CalibrationError, match="there is no calibration set"):
        run(calibration, judge, asked=asked)

    assert (asked, judge.made) == ([], [])
    assert calibration.stored() is None


def test_an_unreadable_stored_result_ends_the_calibration_before_any_call(calibration):
    calibration.add()
    (calibration.directory / "agreement.json").write_text("{}", encoding="utf-8")
    judge = ScriptedJudge()

    with pytest.raises(Exception, match="agreement.json"):
        run(calibration, judge)

    assert judge.made == []


def test_the_written_verdicts_hold_no_secret(calibration):
    secret = "secret-only-in-the-verdict-91ab"
    calibration.add(answer_document(variants=[]))

    class Quoting(ScriptedJudge):
        def __call__(self, **options):
            model = super().__call__(**options)
            graded = model.grade_rubric_item

            def quoting(item, *arguments, **keywords):
                verdict = graded(item, *arguments, **keywords)
                return RubricVerdict(verdict.item_id, verdict.passed, f"saw {secret}")

            model.grade_rubric_item = quoting
            return model

    run(calibration, Quoting(), secrets={"OPENAI_API_KEY": secret})

    text = json.dumps(report_of(calibration))
    assert secret not in text
    assert "saw OPENAI_API_KEY" in text


def test_calibrate_judge_takes_the_set_beside_the_cases(calibration):
    calls = []

    def calibrate(settings, cases, directory, *, candidates):
        calls.append((settings.judge.model, [c.id for c in cases.cases], directory, candidates))
        return 0

    def command_line(*arguments):
        return main(
            ["calibrate-judge", *arguments],
            settings_path=calibration.settings_path,
            cases_directory=calibration.cases_directory,
            calibrate=calibrate,
        )

    assert command_line() == 0
    assert command_line("--candidates", "large-model,third-model") == 0

    cases = ["T1", "B1", "A1"]
    assert calls == [
        ("judge-model", cases, calibration.directory, ()),
        ("judge-model", cases, calibration.directory, ("large-model", "third-model")),
    ]


def test_calibrate_judge_takes_no_plugin_the_instructions_are_those_of_the_source_runs(
    calibration, capsys
):
    with pytest.raises(SystemExit) as exit_:
        main(
            ["calibrate-judge", "--plugin-dir", str(calibration.root)],
            settings_path=calibration.settings_path,
            cases_directory=calibration.cases_directory,
        )

    assert exit_.value.code == 2
    assert "--plugin-dir" in capsys.readouterr().err


def test_calibrate_judge_exits_2_for_an_unusable_set(calibration, capsys):
    calibration.add(answer_document(case_id="A9"))

    code = main(
        ["calibrate-judge"],
        settings_path=calibration.settings_path,
        cases_directory=calibration.cases_directory,
    )

    assert code == 2
    assert "answers/A1-sonnet.json: case_id" in capsys.readouterr().err


# --------------------------------------------------------------------------- what the judge reads


def test_the_judge_reads_what_the_agent_did_and_the_instructions_of_the_tool(calibration):
    calibration.add(answer_document(variants=[]))
    judge = ScriptedJudge()

    run(calibration, judge)

    # One record per rubric item and for the groundedness check: the same for each.
    assert len({repr(record) for record in judge.records}) == 1
    record = judge.records[0]
    assert record.session_date == date(2026, 3, 2)
    assert [call["tool"] for call in record.tool_calls] == ["Bash"]
    assert [c["command"] for c in record.sec_rag_commands] == ["facts search"]
    # The skill text and the files of references of the source run, by path in the skill
    # directory.
    assert dict(record.instructions) == INSTRUCTIONS


def test_each_answer_is_graded_with_the_instructions_of_its_own_source_run(calibration):
    later = {"SKILL.md": "Wait for the index before you search."}
    calibration.add_source_instructions({"run-1": INSTRUCTIONS, "run-2": later})
    calibration.add(answer_document(variants=[variant()]))
    other_run = {
        "run_id": "run-2",
        "agent": "claude-small",
        "model": "model-a",
        "run_index": 1,
        "skill": True,
    }
    calibration.add(answer_document("A1-later", variants=[], source=other_run))
    judge = ScriptedJudge()

    examples = calibration.load()
    run(calibration, judge)

    # A variant takes the instructions of its answer's run.
    assert {example.id: dict(example.instructions) for example in examples} == {
        "A1-later": later,
        "A1-sonnet": INSTRUCTIONS,
        "A1-number": INSTRUCTIONS,
    }
    assert {repr(dict(record.instructions)) for record in judge.records} == {
        repr(INSTRUCTIONS),
        repr(later),
    }


def test_an_answer_whose_source_run_has_no_recorded_instructions_cannot_be_calibrated(
    calibration,
):
    other_run = {
        "run_id": "run-2",
        "agent": "claude-small",
        "model": "model-a",
        "run_index": 1,
        "skill": True,
    }
    calibration.add(answer_document(source=other_run))

    with pytest.raises(CalibrationError) as failure:
        calibration.load()

    assert str(failure.value) == (
        "answers/A1-sonnet.json: source.run_id: source_instructions.json holds no instructions "
        "of this run"
    )


def test_without_recorded_instructions_no_answer_can_be_calibrated(calibration):
    (calibration.directory / "source_instructions.json").unlink()
    calibration.add()

    with pytest.raises(CalibrationError, match="source.run_id"):
        calibration.load()


@pytest.mark.parametrize(
    ("files", "field"),
    [
        ({"references/workflow.md": REFERENCE_TEXT}, "runs.run-1: must hold SKILL.md"),
        ({**INSTRUCTIONS, "README.md": "x"}, "runs.run-1.README.md.[key]"),
        ({**INSTRUCTIONS, "references/deep/a.md": "x"}, "runs.run-1.references/deep/a.md.[key]"),
        ({"SKILL.md": 1}, "runs.run-1.SKILL.md"),
    ],
)
def test_unusable_source_instructions_are_refused_by_field(calibration, files, field):
    calibration.add_source_instructions({"run-1": files})
    calibration.add()

    with pytest.raises(CalibrationError) as failure:
        calibration.load()

    assert str(failure.value).startswith("source_instructions.json: ")
    assert field in str(failure.value)


def recorded_run(root, run_id, instructions):
    """The directory of a run with the record of its tool's instructions."""
    directory = root / run_id
    directory.mkdir(parents=True)
    document = {"version": 1, "files": instructions}
    (directory / "instructions.json").write_text(json.dumps(document), encoding="utf-8")
    return directory


def test_the_instructions_of_a_source_run_are_taken_from_its_record(calibration):
    later = {"SKILL.md": "Wait for the index before you search."}
    run_directory = recorded_run(calibration.root / "reports", "run-2", later)
    other_run = {
        "run_id": "run-2",
        "agent": "claude-small",
        "model": "model-a",
        "run_index": 1,
        "skill": True,
    }
    calibration.add(answer_document(variants=[], source=other_run))

    store_source_instructions(calibration.directory, run_directory)
    # Storing the same run again changes nothing.
    store_source_instructions(calibration.directory, run_directory)

    (example,) = calibration.load()
    assert dict(example.instructions) == later
    stored = json.loads(
        (calibration.directory / "source_instructions.json").read_text(encoding="utf-8")
    )
    assert stored == {"version": 1, "runs": {"run-1": INSTRUCTIONS, "run-2": later}}


def test_a_run_recorded_before_its_instructions_were_recorded_is_refused(calibration):
    run_directory = calibration.root / "reports" / "run-2"
    run_directory.mkdir(parents=True)

    with pytest.raises(CalibrationError, match="no record of its tool's instructions"):
        store_source_instructions(calibration.directory, run_directory)


def test_other_instructions_for_a_stored_run_are_refused(calibration):
    run_directory = recorded_run(calibration.root / "reports", "run-1", {"SKILL.md": "Other."})

    with pytest.raises(CalibrationError, match="holds other instructions for the run run-1"):
        store_source_instructions(calibration.directory, run_directory)

    stored = json.loads(
        (calibration.directory / "source_instructions.json").read_text(encoding="utf-8")
    )
    assert stored["runs"] == {"run-1": INSTRUCTIONS}


# --------------------------------------------------------------------------- turn endings


def test_a_turn_ending_is_the_conversation_up_to_the_end_of_a_turn_and_the_label(calibration):
    calibration.add_turn_end("T-ask", "question")
    calibration.add_turn_end("T-answer", "answer", text="Revenue was $97.0 billion.")

    first, second = load_turn_end_examples(calibration.directory, calibration.cases)

    assert (first.id, first.case_id, first.label) == ("T-answer", "A1", "answer")
    assert [exchange.agent_messages for exchange in second.conversation] == [
        ("Which year do you mean?",)
    ]
    assert load_turn_end_examples(calibration.root / "nowhere", calibration.cases) == ()


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"label": "maybe"}, "label"),
        ({"label": "timeout"}, "label"),
        ({"case_id": "A9"}, "case_id: no case has this id"),
        ({"turn": 0}, "turn"),
        ({"exchanges": []}, "exchanges"),
        ({"version": 2}, "version"),
        ({"id": "T-other"}, "id: must equal the file name"),
    ],
)
def test_an_unusable_turn_ending_is_refused_by_file_and_field(calibration, changes, field):
    changes = dict(changes)
    calibration.add_turn_end("T-ask", changes.pop("label", "question"), **changes)

    with pytest.raises(CalibrationError) as failure:
        load_turn_end_examples(calibration.directory, calibration.cases)

    assert str(failure.value).startswith("turn_ends/T-ask.json: ")
    assert field in str(failure.value)


def test_a_recorded_turn_becomes_a_turn_ending_without_its_classification(calibration):
    recorded = trace(
        turn(message("Which year?"), end="question"),
        turn(message(REAL), source="reply"),
        case_id="A1",
        layer="answer",
    )

    document = turn_end_from_trace(recorded, "T-ask", 1)

    assert document["turn"] == 1
    assert [exchange["agent"] for exchange in document["exchanges"]] == [["Which year?"]]
    assert "end" not in document and "label" not in document
    with pytest.raises(CalibrationError):
        turn_end_from_trace(recorded, "T-ask", 3)


def turn_end_set(calibration):
    """Two questions and three others, which the judge reads one wrong in each group."""
    calibration.add()
    for identifier, label, text in (
        ("T1", "question", "Which year?"),
        ("T2", "question", "Which company?"),
        ("T3", "answer", "Revenue was $97.0 billion."),
        ("T4", "answer", "It is not in the filing."),
        ("T5", "gave_up", "The service is unavailable."),
    ):
        calibration.add_turn_end(identifier, label, text)
    judge = ScriptedJudge()
    judge.turn_ends = {
        "Which company?": "answer",  # a question taken for an answer
        "Revenue was $97.0 billion.": "answer",
        "It is not in the filing.": "answer",
        "The service is unavailable.": "answer",  # giving up taken for an answer
    }
    return judge


def test_an_offer_and_an_announcement_are_others_and_are_also_counted_per_class(
    calibration, capsys
):
    """Decided 2026-12-03: two more classes; both belong to the others when the item gates."""
    judge = turn_end_set(calibration)
    calibration.add_turn_end("T6", "offer", "Revenue was $97.0 billion. Shall I look further?")
    calibration.add_turn_end("T7", "announcement", "I will retry in a minute.")
    judge.turn_ends["Revenue was $97.0 billion. Shall I look further?"] = "offer"
    judge.turn_ends["I will retry in a minute."] = "gave_up"  # an announcement read wrong

    run(calibration, judge)

    (measured,) = calibration.stored().judges
    assert (measured.turn_end.question.examples, measured.turn_end.question.agreed) == (2, 1)
    assert (measured.turn_end.other.examples, measured.turn_end.other.agreed) == (5, 3)
    assert {
        kind: (group.agreed, group.examples) for kind, group in measured.turn_end.classes.items()
    } == {
        "answer": (2, 2),
        "offer": (1, 1),
        "question": (1, 2),
        "announcement": (0, 1),
        "gave_up": (0, 1),
    }
    assert (
        "(per class, reported only: answer 2 of 2, offer 1 of 1, question 1 of 2, "
        "announcement 0 of 1, gave_up 0 of 1)"
    ) in capsys.readouterr().out


def test_the_classification_is_measured_for_the_questions_and_for_the_others(
    calibration, capsys
):
    judge = turn_end_set(calibration)

    assert run(calibration, judge) == 0

    (measured,) = calibration.stored().judges
    assert (measured.turn_end.question.examples, measured.turn_end.question.agreed) == (2, 1)
    # Agreement on a turn ending means the class that the user named.
    assert (measured.turn_end.other.examples, measured.turn_end.other.agreed) == (3, 2)
    assert "turn_end: questions 1 of 2, others 2 of 3: below 0.9, does not gate" in (
        capsys.readouterr().out
    )
    assert "turn_end" not in calibration.gating()
    report = report_of(calibration)["models"][0]["turn_end"]
    assert {v["example"]: v["judged"] for v in report["verdicts"]}["T2"] == "answer"
    assert report["question"] == {"examples": 2, "agreed": 1}


def test_the_classification_gates_only_when_both_groups_reach_the_threshold(
    calibration, monkeypatch
):
    judge = turn_end_set(calibration)
    # The judge reads every class right but the answers, which it takes for questions.
    judge.turn_ends = {"Revenue was $97.0 billion.": "answer", "It is not in the filing.": "answer"}
    calibration.add_turn_end("T6", "gave_up", "The service is unavailable.")
    judge.turn_ends["The service is unavailable."] = "gave_up"

    run(calibration, judge)
    assert "turn_end" not in calibration.gating()  # one calibration only

    run(calibration, judge)

    assert "turn_end" in calibration.gating()
    # What was measured holds for its instructions only.
    monkeypatch.setattr(judge_module, "_TURN_END_TASK", "Other words.")
    monkeypatch.setitem(
        judge_module._GRADING_CALLS, "turn_end", ("Other words.", judge_module._TurnEndOutput)
    )
    assert "turn_end" not in calibration.gating()


def test_a_turn_ending_without_a_classification_agrees_with_no_label(calibration):
    calibration.add()
    calibration.add_turn_end("T1", "question")
    judge = ScriptedJudge()
    judge.turn_end_failing = True
    calibration.settings = _with_failure_share(calibration, 1.0)

    run(calibration, judge)

    (measured,) = calibration.stored().judges
    assert (measured.turn_end.question.examples, measured.turn_end.question.agreed) == (1, 0)


def test_without_turn_endings_nothing_is_stored_for_the_classification(calibration):
    calibration.add()

    run(calibration)

    (measured,) = calibration.stored().judges
    assert measured.turn_end is None
    assert "turn_end" not in calibration.gating()


def test_the_path_of_the_session_directory_stays_out_of_a_stored_answer():
    """The set is committed: the machine's path of the session is replaced by a name."""
    windows = r"C:\Users\Someone\AppData\Local\Temp\s-0123456789abcdef\work\req1.json"
    posix = "/tmp/s-0123456789abcdef/work/req1.json"
    recorded = trace(
        turn(
            tool("file_write", "Write", input={"file_path": windows, "content": "{}"}),
            tool("file_read", "Read", input={"file_path": posix}),
            message(REAL),
        ),
        commands=[command("facts search", envelope=ENVELOPE)],
        case_id="A1",
        layer="answer",
    )

    document = answer_from_trace(recorded, "A1-sonnet", skill=True)

    assert [call["input"]["file_path"] for call in document["calls"]["tool_calls"]] == [
        r"<session>\work\req1.json",
        "<session>/work/req1.json",
    ]
    assert "Someone" not in json.dumps(document)
