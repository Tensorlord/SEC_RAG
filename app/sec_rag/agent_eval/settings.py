"""Settings of the agent evaluation: load ``app/config/agent_eval.json`` and resolve a profile.

Every value comes from the file; the code has no default for any of them. A later capability
that needs a setting adds a field to its section.
"""

from __future__ import annotations

import datetime
import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Literal, get_args
from urllib.parse import urlsplit

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationInfo,
    field_validator,
    model_validator,
)

from sec_rag.evaluation_paths import outside_every_repository
from sec_rag.evaluation_secrets import resolve_secrets
from sec_rag.local_stack import LocalStackSettings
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
SETTINGS_PATH = APP_DIRECTORY / "config" / "agent_eval.json"

Layer = Literal["trigger", "behaviour", "answer"]
# In the order in which a run takes them.
LAYERS: tuple[Layer, ...] = get_args(Layer)
Adapter = Literal["claude", "codex"]
# Whether the answer layer indexes the filings of its cases before the first session (warm) or
# leaves the index empty, so that the agent has to index them itself (cold). The XBRL facts of
# their companies are loaded either way.
IndexState = Literal["warm", "cold"]
# What serves the judge model: the API of OpenAI or of Anthropic, each with its own client and
# key, or the Claude subscription through the CLI of the pinned Claude Agent SDK.
JudgeProvider = Literal["openai", "anthropic", "claude_subscription"]
# The secret that the judge's provider takes: the key of an API, or for the subscription the
# token of `claude setup-token`, which the Claude agents use too. The harness alone holds an
# API key: no agent session gets it, and ANTHROPIC_API_KEY in a Claude session would outrank its
# subscription login.
JUDGE_KEY_NAMES: dict[JudgeProvider, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "claude_subscription": "CLAUDE_CODE_OAUTH_TOKEN",
}
# The providers that serve a Claude model, which takes an effort level; the others do not.
CLAUDE_JUDGE_PROVIDERS: frozenset[JudgeProvider] = frozenset({"anthropic", "claude_subscription"})
# An effort level of a Claude model.
JudgeEffort = Literal["low", "medium", "high", "xhigh", "max"]

# A value of the Codex setting model_reasoning_effort; it goes into a command-line option.
ReasoningEffort = Annotated[str, StringConstraints(pattern=r"^[a-z]+$")]

# Names of agent configurations, profiles and runs: they occur in file names and options.
NAME_PATTERN = r"^[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*$"
Name = Annotated[str, StringConstraints(pattern=NAME_PATTERN, max_length=64)]


class SettingsError(InvalidDocument):
    """The configuration, or the selection made from it on the command line, cannot be used."""


def resolve_agent_secrets(names: Sequence[str]) -> dict[str, str]:
    """The values of the secrets ``names`` for a run of the agent evaluation: from the process
    environment, else from the store that the ``secrets.json`` of ``app/config`` names."""
    return resolve_secrets(names, config_directory=SETTINGS_PATH.parent)


def _http_url(value: str) -> str:
    try:
        parts = urlsplit(value)
        usable = parts.scheme in ("http", "https") and bool(parts.hostname)
        _ = parts.port  # raises for a port that is not a number
    except ValueError:
        usable = False
    if not usable:
        raise ValueError("must be an http or https URL with a host")
    return value


HttpUrl = Annotated[str, AfterValidator(_http_url)]
Count = Annotated[int, Field(ge=1)]
Share = Annotated[float, Field(ge=0, le=1)]


Bound = Literal["at_least", "at_most"]


def share_within(numerator: int, denominator: int, threshold: float, bound: Bound) -> bool:
    """Whether the share of ``numerator`` in ``denominator`` keeps ``threshold``."""
    # Exact fractions, so that a share equal to the threshold as written meets it.
    share, limit = Fraction(numerator, denominator), Fraction(str(threshold))
    return share >= limit if bound == "at_least" else share <= limit


class SettingsSection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class AgentConfiguration(SettingsSection):
    name: Name
    adapter: Adapter
    model: Text
    # Of a Codex agent only, and required there; the Claude adapter has no such setting.
    reasoning_effort: Annotated[ReasoningEffort | None, Field(validate_default=True)] = None
    gating: bool
    # The arm: whether the session gets the sec-rag skill with its client, and whether
    # the web tools run instead of being denied. Both are stated, never assumed.
    skill: bool
    web: bool

    @model_validator(mode="after")
    def _arm_is_possible(self) -> AgentConfiguration:
        # Only the Claude adapter can let the web tools run, and only a session with the skill
        # is one of the layers that Codex runs.
        if self.adapter == "codex" and (self.web or not self.skill):
            raise ValueError("the codex adapter runs with the skill and without web tools")
        return self

    @field_validator("reasoning_effort")
    @classmethod
    def _of_codex_agents(cls, value: str | None, info: ValidationInfo) -> str | None:
        adapter = info.data.get("adapter")
        if adapter == "codex" and value is None:
            raise ValueError("is required for the codex adapter")
        if adapter == "claude" and value is not None:
            raise ValueError("applies to the codex adapter only")
        return value


class JudgePrice(SettingsSection):
    """What the judge model's API bills, in US dollars per million tokens: for input read
    without the cache, for input written to the cache for five minutes or for one hour, for
    input read from the cache, and for output. On the subscription nothing is billed and the
    same prices give the cost that the API would have billed."""

    input_usd_per_million_tokens: Annotated[float, Field(ge=0)]
    cache_write_5m_usd_per_million_tokens: Annotated[float, Field(ge=0)]
    cache_write_1h_usd_per_million_tokens: Annotated[float, Field(ge=0)]
    cache_read_usd_per_million_tokens: Annotated[float, Field(ge=0)]
    output_usd_per_million_tokens: Annotated[float, Field(ge=0)]


# What a model's API bills, by the kind of token: the same five prices as the judge's.
TokenPrice = JudgePrice


class AgentPrices(SettingsSection):
    """The dated API prices of the agents' models and of a web search, as read from the
    provider's page on ``read_on``. The agents run on the subscription, which bills nothing:
    these prices give what the API would have billed. Every model that a session
    reports usage for needs a price here to be costed, the model that runs a web search for the
    agent included."""

    read_on: datetime.date
    source: HttpUrl
    models: Annotated[dict[Text, TokenPrice], NonEmpty]
    usd_per_thousand_web_searches: Annotated[float, Field(ge=0)]


class JudgeSettings(SettingsSection):
    provider: JudgeProvider
    # The root of the provider's API; the subscription has none, its CLI knows where to go.
    endpoint: HttpUrl | None = None
    model: Text
    # The effort level of a Claude model (the providers in CLAUDE_JUDGE_PROVIDERS), required
    # there and nowhere else, so that every transport of the judge thinks alike.
    effort: JudgeEffort | None = None
    # The longest the judge waits after an HTTP 429; a response that asks for more ends the run.
    max_retry_wait_seconds: Count
    # Without it the report shows the judge's tokens and no cost.
    price: JudgePrice | None = None

    @model_validator(mode="after")
    def _fits_the_provider(self) -> JudgeSettings:
        through_api = self.provider != "claude_subscription"
        if through_api and self.endpoint is None:
            raise ValueError(f"judge.endpoint is required for the provider {self.provider}")
        if not through_api and self.endpoint is not None:
            raise ValueError("judge.endpoint does not apply to the provider claude_subscription")
        claude = self.provider in CLAUDE_JUDGE_PROVIDERS
        if claude and self.effort is None:
            raise ValueError(f"judge.effort is required for the provider {self.provider}")
        if not claude and self.effort is not None:
            raise ValueError(f"judge.effort does not apply to the provider {self.provider}")
        return self


class SessionLimits(SettingsSection):
    max_turns: Count
    max_replies: Annotated[int, Field(ge=0)]
    timeout_seconds: Count


class Repetition(SettingsSection):
    runs: Count
    required_passes: Count

    @field_validator("required_passes")
    @classmethod
    def _within_runs(cls, value: int, info: ValidationInfo) -> int:
        if "runs" in info.data and value > info.data["runs"]:
            raise ValueError("must not exceed repetition.runs")
        return value


class Thresholds(SettingsSection):
    # True until the thresholds come from a measured baseline that the user approved.
    provisional: bool
    trigger_recall: Share
    false_trigger_rate: Share
    judge_agreement: Share
    judge_failure_share: Share
    answer_case_pass_share: Share
    # How far a stated figure may differ from the expected value, as a share of that value,
    # when it is not the expected value rounded to the stated precision.
    value_tolerance_share: Share


class TriggerSettings(SettingsSection):
    # Skill directories, relative to app/ unless absolute.
    distractor_skills: tuple[Text, ...]

    _distinct = field_validator("distractor_skills")(distinct)

    @property
    def distractor_skill_directories(self) -> tuple[Path, ...]:
        return tuple(APP_DIRECTORY / entry for entry in self.distractor_skills)


class CodexSettings(SettingsSection):
    # The Codex home that holds the login made for the evaluation alone (its auth.json). It
    # differs per machine; whether it exists is checked when a Codex agent runs.
    login_directory: Path

    @field_validator("login_directory")
    @classmethod
    def _outside_repositories(cls, path: Path) -> Path:
        return outside_every_repository(path)


class LangfuseSettings(SettingsSection):
    enabled: bool
    host: HttpUrl


class Profile(SettingsSection):
    agents: Annotated[tuple[Name, ...], NonEmpty]
    layers: Annotated[tuple[Layer, ...], NonEmpty]
    # Absent: the profile takes repetition.runs.
    runs: Count | None = None
    # The states of the index at the start of the answer layer, one run each: the first runs
    # the profile, each further one the answer layer again with the agents that have the skill.
    index: Annotated[tuple[IndexState, ...], NonEmpty]
    # Whether the runs of the profile end in the comparison report of their arms.
    comparison: bool

    _distinct = field_validator("agents", "layers", "index")(distinct)


class Settings(SettingsSection):
    version: FirstVersion
    report_root: Path
    agents: Annotated[tuple[AgentConfiguration, ...], NonEmpty]
    judge: JudgeSettings
    session: SessionLimits
    repetition: Repetition
    thresholds: Thresholds
    trigger: TriggerSettings
    codex: CodexSettings
    local_stack: LocalStackSettings
    langfuse: LangfuseSettings
    prices: AgentPrices
    profiles: Annotated[dict[Name, Profile], NonEmpty]

    @field_validator("report_root")
    @classmethod
    def _outside_repositories(cls, path: Path) -> Path:
        return outside_every_repository(path)

    @field_validator("agents")
    @classmethod
    def _distinct_agent_names(
        cls, agents: tuple[AgentConfiguration, ...]
    ) -> tuple[AgentConfiguration, ...]:
        distinct(tuple(agent.name.casefold() for agent in agents))
        return agents

    @model_validator(mode="after")
    def _profiles_name_configured_agents(self) -> Settings:
        configured = {agent.name for agent in self.agents}
        for name, profile in self.profiles.items():
            if not set(profile.agents) <= configured:
                raise ValueError(
                    f"profiles.{name}.agents: names an agent configuration that is not in agents"
                )
        return self


def local_override_path(path: Path) -> Path:
    """The file that sets this machine's values over those of ``path``: ``agent_eval.local.json``
    beside ``agent_eval.json``. It is not tracked (``.gitignore``), so no personal value reaches
    the published tree."""
    return path.with_suffix(".local.json")


def _merged(base: object, override: object) -> object:
    if isinstance(base, dict) and isinstance(override, dict):
        return {**base, **{key: _merged(base.get(key), value) for key, value in override.items()}}
    return override


def load_settings(path: Path) -> Settings:
    """The validated settings of ``path``, with the values of its local override laid over them
    (objects merge by key; any other value is replaced)."""
    text = read_text(path, SettingsError)
    local = local_override_path(path)
    if local.is_file():
        try:
            merged = _merged(json.loads(text), json.loads(read_text(local, SettingsError)))
        except ValueError:
            raise SettingsError(f"{path} or {local}: invalid JSON") from None
        text = json.dumps(merged)
    settings, _ = parse_document(Settings, text, str(path), SettingsError)
    return settings


def arm_name(*, skill: bool, web: bool, index: IndexState | None) -> str:
    """The arm of the comparison that a session belongs to: what its agent configuration
    has, ``sec-rag`` (the skill and its client) and ``web`` (the web tools), and with the skill
    the state of the index (``index``; None outside the answer layer)."""
    parts = [name for name, has in (("sec-rag", skill), ("web", web)) if has]
    if skill and index is not None:
        parts.append(index)
    return "-".join(parts or ["no-tools"])


@dataclass(frozen=True)
class ResolvedProfile:
    """What one run takes from a profile after the command-line overrides."""

    name: str
    agents: tuple[AgentConfiguration, ...]
    layers: tuple[Layer, ...]
    runs: int
    required_passes: int
    index: IndexState


def resolve_profile(
    settings: Settings,
    name: str,
    *,
    agents: Sequence[str] | None = None,
    layers: Sequence[str] | None = None,
    runs: int | None = None,
    index: IndexState | None = None,
) -> ResolvedProfile:
    """The profile ``name`` with the overrides applied, for one run: that of the first state of
    its index unless ``index`` names another (:func:`resolve_runs` gives every run).

    ``agents`` may name any configured agent configuration, so that a profile can be run with
    another agent; ``layers`` narrows the layers of the profile. A case needs
    ``repetition.required_passes`` passing sessions, and all of them when there are fewer runs.
    An agent configuration without the skill is no subject of the trigger and behaviour layers, which
    test the skill.
    """
    profile = _profile(settings, name)
    configured = {agent.name: agent for agent in settings.agents}
    chosen_agents = _selection("--agents", agents, profile.agents, configured)
    chosen_layers = _selection("--layers", layers, profile.layers, profile.layers)
    if runs is None:
        runs = settings.repetition.runs if profile.runs is None else profile.runs
    elif runs < 1:
        raise SettingsError("--runs: must be at least 1")
    resolved_layers = tuple(layer for layer in LAYERS if layer in chosen_layers)
    for agent in chosen_agents:
        if not configured[agent].skill and set(resolved_layers) - {"answer"}:
            raise SettingsError(
                f"--agents: {agent} has no skill, so it runs the answer layer only "
                "(narrow the layers with --layers answer)"
            )
    return ResolvedProfile(
        name=name,
        agents=tuple(configured[agent] for agent in chosen_agents),
        layers=resolved_layers,
        runs=runs,
        required_passes=min(settings.repetition.required_passes, runs),
        index=index or profile.index[0],
    )


def resolve_runs(
    settings: Settings,
    name: str,
    *,
    agents: Sequence[str] | None = None,
    layers: Sequence[str] | None = None,
    runs: int | None = None,
    index: IndexState | None = None,
) -> tuple[ResolvedProfile, ...]:
    """The runs of the profile ``name``, one per state of its index, with the overrides of
    :func:`resolve_profile` applied.

    The first run is the profile with its first state. Each further state runs the answer layer
    again, with the agent configurations that have the skill: a session without it uses no
    index. ``index`` replaces the states of the profile with one.
    """
    states = (index,) if index is not None else _profile(settings, name).index
    first = resolve_profile(
        settings, name, agents=agents, layers=layers, runs=runs, index=states[0]
    )
    with_index = tuple(agent for agent in first.agents if agent.skill)
    if "answer" not in first.layers or not with_index:
        return (first,)
    return (first,) + tuple(
        replace(first, agents=with_index, layers=("answer",), index=state)
        for state in states[1:]
    )


def _profile(settings: Settings, name: str) -> Profile:
    profile = settings.profiles.get(name)
    if profile is None:
        raise SettingsError(
            f"--profile: no such profile (configured: {', '.join(sorted(settings.profiles))})"
        )
    return profile


def _selection(option: str, chosen, from_profile, allowed) -> tuple[str, ...]:
    if chosen is None:
        return tuple(from_profile)
    if not chosen or len(set(chosen)) != len(chosen) or any(item not in allowed for item in chosen):
        raise SettingsError(
            f"{option}: expected distinct entries out of: {', '.join(allowed)}"
        )
    return tuple(chosen)
