"""The finished stages of a sweep on disk, so that a sweep that failed goes on where it stopped.

Under the run's directory lie ``sweep_inputs.json``, what decides the results of the sweep, and
``stages/<stage>.json``, the retrieval run of each stage that finished. Only the runs are stored:
summaries, intervals, selections and the decision are computed from them again, so a resumed
sweep reports and decides as an unbroken one.

A sweep is resumed only with the inputs it started with (:func:`check_inputs`).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, TypeAdapter

from sec_rag.agent_eval.trace import redact
from sec_rag.pipeline_eval.retrieval_run import RetrievalRun
from sec_rag.pipeline_eval.variants import Variant
from sec_rag.validated_json import (
    FirstVersion,
    InvalidDocument,
    parse_document,
    read_text,
    replace_text,
)

INPUTS_FILE = "sweep_inputs.json"
STAGES_DIRECTORY = "stages"


class StageStoreError(InvalidDocument):
    """The stored sweep cannot be resumed."""


class SweepInputs(BaseModel):
    """What decides the results of a sweep; stored stages of other inputs are not used."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    version: FirstVersion
    git_commit: str | None
    code_digest: str  # of the package's sources, so that uncommitted changes count too
    configuration_digest: str
    case_set_digest: str  # of the retrieval cases' contents and approval states
    corpus_digest: str
    parser_version: str


class _StageFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    version: FirstVersion
    variants: tuple[Variant, ...]  # the variants the stage was asked for
    run: RetrievalRun


def write_inputs(directory: Path, inputs: SweepInputs) -> None:
    _write(directory / INPUTS_FILE, inputs.model_dump(mode="json"))


def check_inputs(directory: Path, inputs: SweepInputs) -> None:
    """Refuse unless ``directory`` holds a sweep that started with ``inputs``."""
    path = directory / INPUTS_FILE
    if not path.is_file():
        raise StageStoreError(f"there is no stored sweep to resume: {path} does not exist")
    stored, _ = parse_document(
        SweepInputs, read_text(path, StageStoreError), str(path), StageStoreError)
    differing = [name for name in SweepInputs.model_fields
                 if getattr(stored, name) != getattr(inputs, name)]
    if differing:
        raise StageStoreError(
            f"the stored stages of {directory.name} come from other inputs "
            f"({', '.join(differing)} differ): start a new sweep without --resume")


def has_stored_stages(directory: Path) -> bool:
    return any((directory / STAGES_DIRECTORY).glob("*.json"))


class StageStore:
    """The stored stages of one run. ``resume`` reads them; without it they are only written.
    ``secrets`` are replaced by their names in what is written."""

    def __init__(self, directory: Path, secrets: Mapping[str, str], *, resume: bool) -> None:
        self._directory = directory / STAGES_DIRECTORY
        self._secrets = secrets
        self._resume = resume
        self.reused: list[str] = []  # the stages taken from storage, in order

    def load(self, stage: str, variants: Sequence[Variant]) -> RetrievalRun | None:
        """The stored run of ``stage``, or None when the stage has to run: not resuming, nothing
        stored, or stored for other variants (an earlier stage chose differently this time)."""
        path = self._path(stage)
        if not self._resume or not path.is_file():
            return None
        document, _ = parse_document(
            _StageFile, read_text(path, StageStoreError), str(path), StageStoreError)
        if document.variants != tuple(variants):
            return None
        self.reused.append(stage)
        return document.run

    def save(self, stage: str, variants: Sequence[Variant], run: RetrievalRun) -> None:
        document = {
            "version": 1,
            "variants": [variant.model_dump(mode="json") for variant in variants],
            "run": TypeAdapter(RetrievalRun).dump_python(run, mode="json"),
        }
        _write(self._path(stage), redact(document, self._secrets))

    def _path(self, stage: str) -> Path:
        return self._directory / f"{stage}.json"


def _write(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_text(path, json.dumps(document, indent=2, ensure_ascii=False) + "\n")
