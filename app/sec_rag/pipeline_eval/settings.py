"""Settings of the pipeline evaluation: ``app/config/pipeline_eval.json`` and, for a deployed
service, the operator's deployment file.

Every value comes from a file; the code has no default for any of them. A capability that needs a
setting adds a field to a model here and a value to the file. The deployment file says how one
operator reaches one deployed service, so it is not part of the repository: ``run --profile
deployed`` reads it from the path the caller gives, outside every git repository.
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from sec_rag.errors import ConfigurationError
from sec_rag.evaluation_paths import in_home_directory, outside_every_repository
from sec_rag.local_stack import LocalStackSettings
from sec_rag.pipeline.embedder import EmbeddingConfig
from sec_rag.pipeline_eval.variants import EmbeddingVariant
from sec_rag.validated_json import (
    FirstVersion,
    InvalidDocument,
    NonEmpty,
    Text,
    distinct,
    parse_document,
    read_text,
)

APP_DIRECTORY = Path(__file__).resolve().parents[2]
SETTINGS_PATH = APP_DIRECTORY / "config" / "pipeline_eval.json"


class SettingsError(InvalidDocument):
    """The configuration of the pipeline evaluation cannot be used."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


_Count = Annotated[int, Field(ge=1)]
_Seconds = Annotated[float, Field(gt=0)]
_Share = Annotated[float, Field(ge=0, le=1)]
_Positive = Annotated[float, Field(gt=0)]


class Service(_Section):
    """The timing measurements through the HTTP service."""

    # Runs of every search case at each concurrency level.
    repetitions: _Count
    concurrency_levels: Annotated[tuple[_Count, ...], NonEmpty]

    _distinct_levels = field_validator("concurrency_levels")(distinct)


class ModelPrice(_Section):
    """US dollars per million tokens, from the provider's page."""

    input: Annotated[float, Field(ge=0)]
    source: Text


class Prices(_Section):
    """Dated prices of the providers' usage; a model of the service must be listed to be costed."""

    read_on: datetime.date
    # By ``provider/model``.
    embedding: dict[str, ModelPrice]
    rerank: dict[str, ModelPrice]


class Retrieval(_Section):
    """The arguments of the retrieval metrics and the window of the ``block``
    boundary in the variants of stage A."""

    budget_characters: _Count
    k: _Count
    coverage_threshold: Annotated[float, Field(gt=0, le=1)]
    boundary_window_characters: _Count


class Providers(_Section):
    """How often a provider call of the retrieval run is tried, and the first wait after a
    failure (doubled after each further one)."""

    attempts: _Count
    backoff_seconds: Annotated[float, Field(ge=0)]


class StatisticsSettings(_Section):
    """The paired cluster bootstrap of the decision."""

    bootstrap_replicates: _Count
    seed: int
    confidence: Annotated[float, Field(gt=0, lt=1)]


class DecisionRuleSettings(_Section):
    """The pre-registered decision rule: fixed before the sweep runs."""

    min_improvement: _Positive
    max_latency_p95_ratio: _Positive
    max_query_cost_ratio: _Positive
    max_index_cost_ratio: _Positive


class StageA(_Section):
    """Chunking: every size with every boundary rule and every overlap (a share of the size)."""

    max_characters: Annotated[tuple[_Count, ...], NonEmpty]
    boundaries: Annotated[tuple[Literal["fixed", "block"], ...], NonEmpty]
    overlap_shares: Annotated[tuple[Annotated[float, Field(ge=0, lt=1)], ...], NonEmpty]

    _distinct = field_validator("max_characters", "boundaries", "overlap_shares")(distinct)


# A Voyage reranker model, sent as the ``model`` of the production reranker endpoint.
_RerankModel = Annotated[str, StringConstraints(pattern=r"^[a-z0-9]+(?:[.-][a-z0-9]+)*$")]


class StageB(_Section):
    """Query settings: every candidate pool with the lexical channel off and on and every
    reranker (null: none)."""

    candidate_pools: Annotated[tuple[_Count, ...], NonEmpty]
    lexical: Annotated[tuple[bool, ...], NonEmpty]
    rerankers: Annotated[tuple[_RerankModel | None, ...], NonEmpty]

    _distinct = field_validator("candidate_pools", "lexical", "rerankers")(distinct)


class StageC(_Section):
    """Embedding models, each with its provider, dimensions and endpoint."""

    embeddings: Annotated[tuple[EmbeddingVariant, ...], NonEmpty]

    @field_validator("embeddings")
    @classmethod
    def _distinct_models(cls, rows: tuple[EmbeddingVariant, ...]) -> tuple[EmbeddingVariant, ...]:
        keys = [(row.provider, row.model, row.dimensions) for row in rows]
        if len(set(keys)) != len(keys):
            raise ValueError("an embedding model and dimension is listed twice")
        for row in rows:
            # The pipeline's own rules decide what an embedding description may say.
            try:
                EmbeddingConfig(**row.model_dump())
            except ConfigurationError as failure:
                raise ValueError(str(failure)) from None
        return rows


class Sweep(_Section):
    """The grids of the three stages of the sweep."""

    stage_a: StageA
    stage_b: StageB
    stage_c: StageC


class Thresholds(_Section):
    """What the gate requires, over the approved gating cases; null: not set yet.

    While ``provisional`` is true the thresholds are not applied and the gate's exit code says
    only whether the run could be graded; the user sets them from a baseline run and then turns
    ``provisional`` off, which requires every value.
    """

    provisional: bool
    # The mean of the retrieval cases' recall at the character budget.
    evidence_recall_at_budget: _Share | None
    # The share of the search cases of each kind that pass.
    facts_pass_share: _Share | None
    filings_pass_share: _Share | None
    companies_pass_share: _Share | None

    @model_validator(mode="after")
    def _set_when_final(self) -> Thresholds:
        if not self.provisional:
            unset = [name for name, value in self.values().items() if value is None]
            if unset:
                raise ValueError(f"provisional false needs every threshold; unset: {', '.join(unset)}")
        return self

    def values(self) -> dict[str, float | None]:
        return {name: value for name, value in self.model_dump().items() if name != "provisional"}


class LangfuseSettings(_Section):
    enabled: bool
    host: Text


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    version: FirstVersion
    # Where each run writes its report, and where the frozen corpus keeps the raw filings.
    report_root: Path
    corpus_root: Path
    local_stack: LocalStackSettings
    retrieval: Retrieval
    providers: Providers
    statistics: StatisticsSettings
    decision_rule: DecisionRuleSettings
    sweep: Sweep
    thresholds: Thresholds
    langfuse: LangfuseSettings
    service: Service
    prices: Prices

    @field_validator("report_root", "corpus_root")
    @classmethod
    def _outside_repositories(cls, path: Path) -> Path:
        return outside_every_repository(path)


def load_settings(path: Path) -> Settings:
    """The validated settings of ``path``."""
    settings, _ = parse_document(Settings, read_text(path, SettingsError), str(path), SettingsError)
    return settings


# --------------------------------------------------------------------------- a deployed service

# A systemd unit name: the closed grammar that may be put into the journal command.
_Unit = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9:_.@-]+\.service$")]
# A host name or address and an account name: closed grammars that cannot be read as an option.
_Host = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9.:_-]*$")]
_Account = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_.-]*$")]


class RequestCaps(_Section):
    """What the deployed profile may send; it stops before it would exceed any of them.

    The per-minute figures are the caller's limits of the service (the read class and the
    ``filings index`` class); the profile paces itself under them instead of being refused.
    """

    requests: _Count
    index_requests: _Count
    read_per_minute: _Count
    index_per_minute: _Count


class GatewayRetry(_Section):
    """What the gateway in front of the service answers while it cannot reach it, and how often
    such a request is tried."""

    statuses: Annotated[tuple[Annotated[int, Field(ge=500, le=599)], ...], NonEmpty]
    attempts: _Count
    delay_seconds: _Seconds

    _distinct_statuses = field_validator("statuses")(distinct)


class SshTarget(_Section):
    """The host whose journal is read: who logs in, with which key, and the pinned host key."""

    host: _Host
    port: Annotated[int, Field(ge=1, le=65535)]
    user: _Account
    identity_file: Path
    # A known-hosts file that holds the host's key; no other key is accepted.
    known_hosts_file: Path

    @field_validator("identity_file", "known_hosts_file")
    @classmethod
    def _expanded(cls, path: Path) -> Path:
        return in_home_directory(path)


class Journal(_Section):
    """Where the deployed service writes its stage events: the journal of its host."""

    # An ``SshTarget``, validated when the journal is opened: a target that cannot be used
    # leaves the stage events unavailable and does not fail the run.
    ssh: Any
    # The program that reads the journal on the host, as the remote shell takes it.
    command: Text
    units: Annotated[tuple[_Unit, ...], NonEmpty]
    # How long one SSH call may take.
    timeout_seconds: _Seconds
    # How often the journal is read while an event of a finished request is not in it yet, and the
    # wait between two reads.
    read_attempts: _Count
    read_delay_seconds: Annotated[float, Field(ge=0)]

    _distinct_units = field_validator("units")(distinct)


class Deployment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    version: FirstVersion
    caps: RequestCaps
    gateway_retry: GatewayRetry
    journal: Journal


def load_deployment(path: Path) -> Deployment:
    """The validated deployment file of ``path``, which must lie outside every git repository."""
    try:
        path = outside_every_repository(in_home_directory(path).resolve())
    except ValueError as failure:
        raise SettingsError(f"the deployment file {failure}") from None
    deployment, _ = parse_document(
        Deployment, read_text(path, SettingsError), str(path), SettingsError)
    return deployment
