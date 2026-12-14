"""The stored agreement of the judge, and which rubric items gate because of it."""

from __future__ import annotations

import json

import pytest

from sec_rag.agent_eval.judge_agreement import (
    JUDGE_AGREEMENT_PATH,
    JudgeAgreementError,
    ModelAgreement,
    gating_judge_items,
    outdated_judge_items,
    read_judge_agreement,
    store_measurement,
)

MARKER = "marker-value-4711"


def fingerprint(name):
    """What stands for the judge's instructions of an item as they are today."""
    return f"instructions of {name}"


class Today(dict):
    """The current instructions of every item that a test names."""

    def get(self, name, default=None):
        return fingerprint(name)


def group(agreed=10, examples=None):
    return {"examples": agreed if examples is None else examples, "agreed": agreed}


def item(name="grounded", correct=None, defective=None, **changes):
    return {
        "item": name,
        "prompt": fingerprint(name),
        "correct": group() if correct is None else correct,
        "defective": group() if defective is None else defective,
        **changes,
    }


def measured(model="judge-model", items=None, provider="openai", **changes):
    """The two latest calibrations of a model; the one before the latest (``previous``) has the
    same counts unless the test gives it."""
    latest = {"date": "2026-11-29", "items": [item()] if items is None else items, **changes}
    earlier = {name: value for name, value in latest.items() if name != "note"}
    return {
        "provider": provider,
        "model": model,
        **latest,
        "previous": changes.get("previous", {**earlier, "date": "2026-11-28"}),
    }


def turn_end(question=None, other=None, **changes):
    return {
        "prompt": fingerprint("turn_end"),
        "question": group() if question is None else question,
        "other": group() if other is None else other,
        "classes": {"question": group(), "answer": group()},
        **changes,
    }


def stored(*judges):
    return {"version": 7, "judges": list(judges) or [measured()]}


def read(tmp_path, document):
    path = tmp_path / "agreement.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return read_judge_agreement(path)


def gating(tmp_path, document, model="judge-model", threshold=0.9, provider="openai"):
    return gating_judge_items(
        read(tmp_path, document),
        provider=provider,
        model=model,
        threshold=threshold,
        prompts=Today(),
    )


@pytest.mark.parametrize(
    ("correct", "defective", "gates"),
    [
        (group(9, 10), group(9, 10), True),  # both groups exactly at the threshold
        (group(10), group(1), True),
        (group(8, 9), group(10), False),  # the correct answers below it
        (group(10), group(8, 9), False),  # the defective answers below it
        # A judge that passes everything: 90 % of all examples agree, no defect is found.
        (group(90), group(0, 10), False),
        (group(0, 10), group(90), False),  # a judge that fails everything
        (group(10), group(0, 0), False),  # no defective example: not measured
        (group(0, 0), group(10), False),  # no correct example: not measured
    ],
)
def test_an_item_gates_when_both_groups_of_examples_meet_the_threshold(
    tmp_path, correct, defective, gates
):
    document = stored(measured(items=[item("grounded", correct, defective)]))

    assert gating(tmp_path, document) == ({"grounded"} if gates else frozenset())


def test_each_item_gates_by_its_own_agreement(tmp_path):
    document = stored(
        measured(
            items=[
                item("grounded"),
                item("citations", group(1), group(1)),
                item("key_points", defective=group(1, 2)),
                item("B2/lists_candidates"),
            ]
        )
    )

    assert gating(tmp_path, document) == {"grounded", "citations", "B2/lists_candidates"}


def test_only_the_agreement_of_the_configured_judge_model_counts(tmp_path):
    document = stored(
        measured("judge-model", [item("grounded", group(5, 10))]),
        measured("other-model", [item("citations")]),
    )

    assert gating(tmp_path, document) == frozenset()
    assert gating(tmp_path, document, model="other-model") == {"citations"}
    assert gating(tmp_path, document, model="third-model") == frozenset()


def test_a_model_of_another_provider_is_another_judge(tmp_path):
    """The same model name under two providers is measured, stored and looked up apart."""
    document = stored(
        measured("same-name", [item("grounded")], provider="openai"),
        measured("same-name", [item("citations")], provider="anthropic"),
    )

    assert gating(tmp_path, document, model="same-name") == {"grounded"}
    assert gating(tmp_path, document, model="same-name", provider="anthropic") == {"citations"}
    assert gating(tmp_path, stored(measured()), provider="anthropic") == frozenset()


def test_the_checked_in_agreement_can_be_read():
    """The stored file is in the current format: every measurement names its provider."""
    agreement = read_judge_agreement(JUDGE_AGREEMENT_PATH)

    assert agreement is not None
    providers = ("openai", "anthropic", "claude_subscription")
    assert all(entry.provider in providers for entry in agreement.judges)


def test_without_a_stored_result_no_item_gates(tmp_path):
    agreement = read_judge_agreement(tmp_path / "agreement.json")

    assert agreement is None
    assert (
        gating_judge_items(
            agreement, provider="openai", model="judge-model", threshold=0.0, prompts=Today()
        )
        == frozenset()
    )
    assert (
        outdated_judge_items(agreement, provider="openai", model="judge-model", prompts=Today())
        == ()
    )


def test_an_item_gates_only_for_the_instructions_it_was_measured_with(tmp_path):
    agreement = read(
        tmp_path,
        stored(
            measured(items=[item("grounded"), item("facts"), item("citations")]),
            measured("other-model", [item("key_points", prompt="other instructions")]),
        ),
    )
    # The instructions of "grounded" changed since the measurement; the run asks about
    # no "citations".
    today = {"grounded": "changed instructions", "facts": fingerprint("facts")}

    gating_now = gating_judge_items(
        agreement, provider="openai", model="judge-model", threshold=0.9, prompts=today
    )

    assert gating_now == {"facts"}
    assert outdated_judge_items(
        agreement, provider="openai", model="judge-model", prompts=today
    ) == ("grounded",)


def test_false_flags_and_missed_defects_are_the_disagreements_of_the_two_groups(tmp_path):
    document = stored(measured(items=[item("grounded", group(7, 10), group(2, 3))]))

    (entry,) = read(tmp_path, document).judges[0].items

    assert (entry.false_flags, entry.missed_defects) == (3, 1)


def calibrated(model, name, day, provider="openai", prompt=None):
    """What one calibration of ``model`` measured: ``name`` agreed on every example."""
    entry = item(name) if prompt is None else item(name, prompt=prompt)
    document = {"provider": provider, "model": model, "date": f"2026-12-{day:02}", "items": [entry]}
    return ModelAgreement.model_validate_json(json.dumps(document))


def test_a_measurement_becomes_the_latest_of_its_model_and_keeps_the_one_before(tmp_path):
    path = tmp_path / "calibration" / "agreement.json"

    store_measurement(path, calibrated("judge-model", "grounded", 1))
    store_measurement(path, calibrated("other-model", "citations", 2))
    store_measurement(path, calibrated("judge-model", "key_points", 4, "anthropic"))
    store_measurement(path, calibrated("judge-model", "facts", 3))
    store_measurement(path, calibrated("judge-model", "abstention", 5))

    agreement = read_judge_agreement(path)
    assert agreement.version == 7

    def described(measurement):
        return None if measurement is None else (
            measurement.date.day,
            [entry.item for entry in measurement.items],
        )

    # The first calibration of judge-model of openai (day 1) is dropped: two are kept.
    assert {
        entry.judge: (described(entry), described(entry.previous)) for entry in agreement.judges
    } == {
        ("openai", "judge-model"): ((5, ["abstention"]), (3, ["facts"])),
        ("openai", "other-model"): ((2, ["citations"]), None),
        ("anthropic", "judge-model"): ((4, ["key_points"]), None),
    }
    assert [path.name for path in path.parent.iterdir()] == ["agreement.json"]


@pytest.mark.parametrize(
    ("latest", "previous", "gates"),
    [
        (group(10), group(10), True),
        (group(10), group(8, 10), False),  # met the threshold in the latest calibration only
        (group(8, 10), group(10), False),  # in the one before only
        (group(8, 10), group(8, 10), False),
    ],
)
def test_an_item_gates_only_when_it_met_the_threshold_in_the_two_latest_calibrations(
    tmp_path, latest, previous, gates
):
    earlier = {"date": "2026-11-28", "items": [item("grounded", correct=previous)]}
    document = stored(measured(items=[item("grounded", correct=latest)], previous=earlier))

    assert gating(tmp_path, document) == ({"grounded"} if gates else frozenset())


def test_an_item_measured_in_one_calibration_only_does_not_gate(tmp_path):
    earlier = {"date": "2026-11-28", "items": [item("citations")]}
    document = stored(measured(items=[item("grounded"), item("citations")], previous=earlier))

    assert gating(tmp_path, document) == {"citations"}
    assert gating(tmp_path, stored(measured(previous=None))) == frozenset()


def test_after_a_change_of_instructions_an_item_gates_again_after_two_calibrations(tmp_path):
    path = tmp_path / "agreement.json"

    def gating_now():
        return gating_judge_items(
            read_judge_agreement(path),
            provider="openai",
            model="judge-model",
            threshold=0.9,
            prompts=Today(),
        )

    store_measurement(path, calibrated("judge-model", "grounded", 1, prompt="earlier"))
    store_measurement(path, calibrated("judge-model", "grounded", 2, prompt="earlier"))
    assert gating_now() == frozenset()  # both measured with instructions changed since

    store_measurement(path, calibrated("judge-model", "grounded", 3))
    assert gating_now() == frozenset()  # one calibration with today's instructions

    store_measurement(path, calibrated("judge-model", "grounded", 4))
    assert gating_now() == {"grounded"}


def test_an_item_measured_with_todays_instructions_only_before_does_not_gate(tmp_path):
    """The latest calibration was made with other instructions than today's: it is outdated,
    whatever the one before it measured."""
    earlier = {"date": "2026-11-28", "items": [item("grounded")]}
    document = stored(
        measured(items=[item("grounded", prompt="other instructions")], previous=earlier)
    )

    assert gating(tmp_path, document) == frozenset()
    today = {"grounded": fingerprint("grounded")}
    assert outdated_judge_items(
        read(tmp_path, document), provider="openai", model="judge-model", prompts=today
    ) == ("grounded",)


@pytest.mark.parametrize(
    ("document", "field"),
    [
        ({**stored(), "version": 6}, "version"),  # the format before the previous calibration
        (stored({k: v for k, v in measured().items() if k != "provider"}), "judges.0.provider"),
        (stored(measured(provider=MARKER)), "judges.0.provider"),
        (stored(measured(items=[item(prompt="")])), "judges.0.items.0.prompt"),
        (stored(measured(date=MARKER)), "judges.0.date"),
        (
            stored(measured(items=[item(correct=group("9", 10))])),
            "judges.0.items.0.correct.agreed",
        ),
        (
            stored(measured(items=[item(defective=group(2, 1))])),
            "judges.0.items.0.defective.agreed",
        ),
        (
            stored(measured(items=[item(correct=group(0, -1))])),
            "judges.0.items.0.correct.examples",
        ),
        (stored(measured(items=[item(agreement=0.95)])), "judges.0.items.0.agreement"),
        (stored(measured(items=[item(), item()])), "judges.0.items"),
        (stored(measured(), measured()), "judges"),
        (stored(measured(extra=1)), "judges.0.extra"),
        (stored(measured(note=" ")), "judges.0.note"),
        (stored(measured(previous={**measured(), "previous": None})), "judges.0.previous.provider"),
        (
            stored(measured(previous={"date": "2026-11-28", "items": [], "previous": None})),
            "judges.0.previous.previous",
        ),
        (
            stored(measured(previous={"date": "2026-11-28", "items": [item(), item()]})),
            "judges.0.previous.items",
        ),
        (
            stored(measured(turn_end=turn_end(classes={"refusal": group()}))),
            "judges.0.turn_end.classes",
        ),
        (
            stored(measured(turn_end={k: v for k, v in turn_end().items() if k != "classes"})),
            "judges.0.turn_end.classes",
        ),
    ],
)
def test_an_invalid_stored_result_is_refused_by_field(tmp_path, document, field):
    with pytest.raises(JudgeAgreementError) as failure:
        read(tmp_path, document)

    assert field in str(failure.value)
    assert MARKER not in str(failure.value)


# --------------------------------------------------------------------------- turn endings


@pytest.mark.parametrize(
    ("question", "other", "gates"),
    [
        (group(9, 10), group(9, 10), True),
        (group(8, 9), group(10), False),  # the questions below the threshold
        (group(10), group(8, 9), False),  # the others below it
        (group(10), group(0, 0), False),  # no other turn ending: not measured
        (group(0, 0), group(10), False),  # no question: not measured
    ],
)
def test_the_classification_gates_when_the_questions_and_the_others_meet_the_threshold(
    tmp_path, question, other, gates
):
    document = stored(measured(items=[], turn_end=turn_end(question, other)))

    assert gating(tmp_path, document) == ({"turn_end"} if gates else frozenset())


def test_the_classification_gates_beside_the_items_and_by_its_own_instructions(tmp_path):
    document = stored(measured(turn_end=turn_end(prompt="earlier instructions")))
    agreement = read(tmp_path, document)

    assert gating(tmp_path, document) == {"grounded"}
    today = {name: fingerprint(name) for name in ("grounded", "turn_end")}
    assert outdated_judge_items(
        agreement, provider="openai", model="judge-model", prompts=today
    ) == ("turn_end",)


def test_an_agreement_without_a_classification_gates_no_turn_end(tmp_path):
    assert gating(tmp_path, stored(measured())) == {"grounded"}


def test_the_agreement_per_class_is_kept_and_decides_nothing(tmp_path):
    """A class with too few examples to mean anything (one announcement) is reported only."""
    classes = {
        "question": group(10),
        "answer": group(5),
        "offer": group(4),
        "announcement": group(0, 1),
    }
    document = stored(measured(items=[], turn_end=turn_end(group(10), group(9, 10), classes=classes)))

    assert gating(tmp_path, document) == {"turn_end"}
    stored_classes = read(tmp_path, document).judges[0].turn_end.classes
    assert {kind: (entry.agreed, entry.examples) for kind, entry in stored_classes.items()} == {
        "question": (10, 10),
        "answer": (5, 5),
        "offer": (4, 4),
        "announcement": (0, 1),
    }


def test_a_note_says_how_counts_were_made_without_changing_what_gates(tmp_path):
    note = "Counted again from stored verdicts against changed labels; not a calibration."
    document = stored(measured(note=note))

    assert read(tmp_path, document).judges[0].note == note
    assert gating(tmp_path, document) == {"grounded"}
