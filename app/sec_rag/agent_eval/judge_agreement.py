"""The stored agreement of the judge with the user's labels, and the rubric items it lets gate.

The calibration of the judge writes the file; the gate reads it. For each rubric item it holds
how often the judge agreed with the labels, counted apart for the correct examples (labelled as
meeting the item) and the defective ones (labelled as not meeting it), and the fingerprint of the
instructions the judge was given. It keeps the two latest calibrations of each judge model: the
latest, and the one before it (``previous``). An item gates only while the agreement for the
configured judge model meets the configured threshold in both groups in both calibrations, each
measured with the instructions the judge is given today, so that an item near the threshold
does not gate on the run-to-run variation of a single calibration, and a judge which passes
everything, or fails everything, does not qualify; an item without an example in one of the
groups has not been measured. The classification of how a turn ended is
measured beside the rubric items, in two groups of the user's label: the questions and the
others; it gates under the name ``turn_end`` on the same terms. Its agreement on each
class is stored as well, for the report only. A measurement belongs to a model of a provider
(``judge.provider``), so that a model of one provider never stands for one of another. After a
change of the judge model or its provider nothing gates until that model has been measured
twice, and after a change of the instructions for an item it does not gate until it has been
measured twice again.

An item is named as the checks of a session name it: an item of the invariant rubric,
``grounded``, ``abstention``, ``facts``, ``key_points``, ``citations``, or
``<case id>/<item id>`` for a case's own ``judge`` assertion.
"""

from __future__ import annotations

import datetime
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from sec_rag.agent_eval.cases import CASES_DIRECTORY
from sec_rag.agent_eval.judge import TURN_END_ITEM, TurnEndKind
from sec_rag.agent_eval.settings import JudgeProvider, share_within
from sec_rag.validated_json import (
    InvalidDocument,
    Text,
    distinct,
    parse_document,
    read_text,
)

# The calibration directory, in the cases directory, and the file in it.
CALIBRATION_SUBDIRECTORY = "calibration"
AGREEMENT_FILE = "agreement.json"
JUDGE_AGREEMENT_PATH = CASES_DIRECTORY / CALIBRATION_SUBDIRECTORY / AGREEMENT_FILE
AGREEMENT_VERSION = 7

Count = Annotated[int, Field(ge=0)]


class JudgeAgreementError(InvalidDocument):
    """The stored agreement of the judge cannot be used."""


class _StoredModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class ExampleGroup(_StoredModel):
    """The examples of one rubric item with one label, and how many the judge agreed on."""

    examples: Count
    agreed: Count

    @field_validator("agreed")
    @classmethod
    def _within_examples(cls, value: int, info: ValidationInfo) -> int:
        if value > info.data.get("examples", value):
            raise ValueError("must not exceed examples")
        return value

    @property
    def disagreed(self) -> int:
        return self.examples - self.agreed

    def meets(self, threshold: float) -> bool:
        """False without an example: nothing has been measured."""
        return self.examples > 0 and share_within(
            self.agreed, self.examples, threshold, "at_least"
        )


class ItemAgreement(_StoredModel):
    item: Text
    prompt: Text  # the fingerprint of the judge's instructions that were measured
    correct: ExampleGroup  # labelled as meeting the item
    defective: ExampleGroup  # labelled as not meeting it

    @property
    def false_flags(self) -> int:
        """Correct examples the judge did not pass."""
        return self.correct.disagreed

    @property
    def missed_defects(self) -> int:
        """Defective examples the judge did not fail."""
        return self.defective.disagreed

    def meets(self, threshold: float) -> bool:
        return self.correct.meets(threshold) and self.defective.meets(threshold)


class TurnEndAgreement(_StoredModel):
    """The agreement of the judge's classification of how a turn ended with the user's labels.

    ``question``: the turn endings labelled as a question to the user; ``other``: those
    labelled with any other class. The judge agrees on an example when it names the class the
    user did. ``classes``: the same per class of the label, for every class that has an
    example; it is reported and decides nothing.
    """

    prompt: Text  # the fingerprint of the judge's instructions that were measured
    question: ExampleGroup
    other: ExampleGroup
    classes: dict[TurnEndKind, ExampleGroup]

    @property
    def item(self) -> str:
        return TURN_END_ITEM

    def meets(self, threshold: float) -> bool:
        return self.question.meets(threshold) and self.other.meets(threshold)


class Measurement(_StoredModel):
    """One calibration of one judge model: its counts per item and for the turn endings."""

    date: datetime.date
    items: tuple[ItemAgreement, ...]
    turn_end: TurnEndAgreement | None = None
    # How the counts were made when not by a calibration of their own, for example when they
    # were counted again from stored verdicts against changed labels; None for a calibration.
    note: Text | None = None

    @field_validator("items")
    @classmethod
    def _each_item_once(cls, items: tuple[ItemAgreement, ...]) -> tuple[ItemAgreement, ...]:
        distinct(tuple(entry.item for entry in items))
        return items

    @property
    def measured_items(self) -> tuple[ItemAgreement | TurnEndAgreement, ...]:
        """The rubric items and, when measured, the classification of turn endings."""
        return self.items if self.turn_end is None else (*self.items, self.turn_end)

    def measurement(self) -> Measurement:
        """This calibration alone."""
        return Measurement(date=self.date, items=self.items, turn_end=self.turn_end, note=self.note)


class _Judge(_StoredModel):
    provider: JudgeProvider
    model: Text


class ModelAgreement(Measurement, _Judge):
    """The latest calibration of one judge model of one provider, and the one before it."""

    # The calibration that the latest one replaced; None until the model is calibrated twice.
    previous: Measurement | None = None

    @property
    def judge(self) -> tuple[str, str]:
        """The provider and the model: what a measurement is stored and looked up by."""
        return (self.provider, self.model)


class JudgeAgreement(_StoredModel):
    version: Annotated[int, Field(ge=AGREEMENT_VERSION, le=AGREEMENT_VERSION)]
    judges: tuple[ModelAgreement, ...]

    @field_validator("judges")
    @classmethod
    def _each_model_once(cls, judges: tuple[ModelAgreement, ...]) -> tuple[ModelAgreement, ...]:
        distinct(tuple(entry.judge for entry in judges))
        return judges


def read_judge_agreement(path: Path) -> JudgeAgreement | None:
    """The stored result, or None when the judge has never been calibrated."""
    if not path.exists():
        return None
    document, _ = parse_document(
        JudgeAgreement, read_text(path, JudgeAgreementError), str(path), JudgeAgreementError
    )
    return document


def store_measurement(path: Path, measured: ModelAgreement) -> None:
    """Store ``measured`` as the latest calibration of its model of its provider. The latest
    stored one becomes its ``previous``, and the one before that is dropped; the measurements of
    other models stay."""
    stored = read_judge_agreement(path)
    others = () if stored is None else stored.judges
    replaced = [entry for entry in others if entry.judge == measured.judge]
    latest = measured.model_copy(
        update={"previous": replaced[0].measurement() if replaced else None}
    )
    document = JudgeAgreement(
        version=AGREEMENT_VERSION,
        judges=(*(entry for entry in others if entry.judge != measured.judge), latest),
    )
    text = json.dumps(document.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def gating_judge_items(
    agreement: JudgeAgreement | None,
    *,
    provider: JudgeProvider,
    model: str,
    threshold: float,
    prompts: Mapping[str, str],
) -> frozenset[str]:
    """The rubric items of ``prompts`` whose agreement for ``model`` of ``provider`` meets
    ``threshold`` in the latest calibration and in the one before it, both measured with the
    instructions that ``prompts`` names for them (item to fingerprint)."""
    measured = _measured(agreement, (provider, model))
    if measured is None or measured.previous is None:
        return frozenset()
    earlier = {entry.item: entry for entry in measured.previous.measured_items}

    def holds(entry: ItemAgreement | TurnEndAgreement | None) -> bool:
        return (
            entry is not None
            and prompts.get(entry.item) == entry.prompt
            and entry.meets(threshold)
        )

    return frozenset(
        entry.item
        for entry in measured.measured_items
        if holds(entry) and holds(earlier.get(entry.item))
    )


def outdated_judge_items(
    agreement: JudgeAgreement | None,
    *,
    provider: JudgeProvider,
    model: str,
    prompts: Mapping[str, str],
) -> tuple[str, ...]:
    """The rubric items of ``prompts`` whose latest measurement for ``model`` of ``provider``
    was made with other instructions than ``prompts`` names, in order of their names."""
    measured = _measured(agreement, (provider, model))
    return tuple(
        sorted(
            entry.item
            for entry in (() if measured is None else measured.measured_items)
            if entry.item in prompts and prompts[entry.item] != entry.prompt
        )
    )


def _measured(agreement: JudgeAgreement | None, judge: tuple[str, str]) -> ModelAgreement | None:
    judges = () if agreement is None else agreement.judges
    return next((measured for measured in judges if measured.judge == judge), None)
