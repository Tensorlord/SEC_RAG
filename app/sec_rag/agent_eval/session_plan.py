"""The plan of a run: which agents run which cases, how often, with which plugin."""

from __future__ import annotations

import re
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from sec_rag.agent_eval.cases import CaseError, CaseSet, LoadedCase
from sec_rag.agent_eval.settings import (
    APP_DIRECTORY,
    NAME_PATTERN,
    IndexState,
    Layer,
    ResolvedProfile,
    Settings,
    SettingsError,
    resolve_profile,
    resolve_runs,
)

# The plugin of the checkout, evaluated unless another copy is named.
CHECKOUT_PLUGIN_DIRECTORY = APP_DIRECTORY.parent / "plugins" / "sec-rag"
_PLUGIN_FILES = (".claude-plugin/plugin.json", "skills/sec-rag/SKILL.md")


@dataclass(frozen=True)
class SessionCount:
    agent: str
    layer: Layer
    sessions: int


@dataclass(frozen=True)
class RunPlan:
    settings: Settings
    profile: ResolvedProfile
    cases: Mapping[Layer, tuple[LoadedCase, ...]]  # the layers of the profile
    plugin_directory: Path
    baseline_run_id: str | None
    langfuse_export: bool
    # The id of the run, given when the plan is one of several runs of a profile; None: the
    # run takes a new one when it starts.
    run_id: str | None = None

    def session_counts(self) -> tuple[SessionCount, ...]:
        """The number of sessions per agent configuration and layer."""
        return tuple(
            SessionCount(agent.name, layer, len(cases) * self.profile.runs)
            for agent in self.profile.agents
            for layer, cases in self.cases.items()
        )


def new_run_id(started_at: datetime) -> str:
    """The id of a run that starts at ``started_at``: the time and a random part."""
    return f"{started_at:%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


def plan_run(
    settings: Settings,
    case_set: CaseSet,
    profile_name: str,
    *,
    agents: Sequence[str] | None = None,
    layers: Sequence[str] | None = None,
    case_ids: Sequence[str] | None = None,
    runs: int | None = None,
    index: IndexState | None = None,
    plugin_directory: Path | None = None,
    baseline_run_id: str | None = None,
    no_langfuse: bool = False,
) -> RunPlan:
    """Resolve a profile and the command-line overrides against the cases."""
    profile = resolve_profile(
        settings, profile_name, agents=agents, layers=layers, runs=runs, index=index
    )
    try:
        cases = case_set.select(profile.layers, case_ids)
    except CaseError as failure:
        raise CaseError(f"--cases: {failure}") from None
    if case_ids is None:
        for layer, chosen in cases.items():
            if not chosen:
                raise CaseError(f"the layer {layer} has no cases")
    elif not case_ids:
        raise CaseError("--cases: no case id was given")
    if baseline_run_id is not None and not re.fullmatch(NAME_PATTERN, baseline_run_id):
        raise SettingsError("--baseline: not a run id")
    plugin = (plugin_directory or CHECKOUT_PLUGIN_DIRECTORY).resolve()
    if not all((plugin / name).is_file() for name in _PLUGIN_FILES):
        raise SettingsError(
            f"--plugin-dir: the directory must hold {' and '.join(_PLUGIN_FILES)}"
        )
    return RunPlan(
        settings=settings,
        profile=profile,
        cases=cases,
        plugin_directory=plugin,
        baseline_run_id=baseline_run_id,
        langfuse_export=settings.langfuse.enabled and not no_langfuse,
    )


def plan_runs(
    settings: Settings,
    case_set: CaseSet,
    profile_name: str,
    *,
    agents: Sequence[str] | None = None,
    layers: Sequence[str] | None = None,
    case_ids: Sequence[str] | None = None,
    runs: int | None = None,
    index: IndexState | None = None,
    plugin_directory: Path | None = None,
    baseline_run_id: str | None = None,
    no_langfuse: bool = False,
    now: datetime,
) -> tuple[RunPlan, ...]:
    """The plans of the runs of a profile, one per state of its index (``resolve_runs``),
    each with its run id, so that what follows the runs can name them."""
    first = plan_run(
        settings,
        case_set,
        profile_name,
        agents=agents,
        layers=layers,
        case_ids=case_ids,
        runs=runs,
        index=index,
        plugin_directory=plugin_directory,
        baseline_run_id=baseline_run_id,
        no_langfuse=no_langfuse,
    )
    profiles = resolve_runs(
        settings, profile_name, agents=agents, layers=layers, runs=runs, index=index
    )
    ids: list[str] = []
    while len(ids) < len(profiles):
        run_id = new_run_id(now)
        if run_id not in ids:
            ids.append(run_id)
    return tuple(
        replace(
            first,
            profile=profile,
            cases={layer: first.cases[layer] for layer in profile.layers},
            # A baseline is of the first run's kind.
            baseline_run_id=first.baseline_run_id if number == 0 else None,
            run_id=run_id,
        )
        for number, (profile, run_id) in enumerate(zip(profiles, ids, strict=True))
    )
