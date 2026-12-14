"""Loading of the agent evaluation settings and resolution of a profile."""

from __future__ import annotations

import copy
import json

import pytest

from sec_rag.agent_eval.settings import (
    APP_DIRECTORY,
    SETTINGS_PATH,
    SettingsError,
    arm_name,
    load_settings,
    resolve_profile,
    resolve_runs,
)

MARKER = "marker-value-4711"
# The arm of the sec-rag agents.
ARM = {"skill": True, "web": False}


def valid_settings(tmp_path):
    return {
        "version": 1,
        "report_root": (tmp_path / "reports").as_posix(),
        "agents": [
            {**ARM, "name": "claude-small", "adapter": "claude", "model": "model-a", "gating": True},
            {**ARM, "name": "claude-large", "adapter": "claude", "model": "model-b", "gating": True},
            {
                **ARM,
                "name": "codex",
                "adapter": "codex",
                "model": "model-c",
                "reasoning_effort": "low",
                "gating": False,
            },
            {
                "name": "claude-web",
                "adapter": "claude",
                "model": "model-a",
                "gating": False,
                "skill": False,
                "web": True,
            },
        ],
        "judge": {
            "provider": "openai",
            "endpoint": "https://judge.example/v1",
            "model": "judge-model",
            "max_retry_wait_seconds": 90,
        },
        "session": {"max_turns": 40, "max_replies": 2, "timeout_seconds": 600},
        "repetition": {"runs": 3, "required_passes": 2},
        "thresholds": {
            "provisional": True,
            "trigger_recall": 0.9,
            "false_trigger_rate": 0.1,
            "judge_agreement": 0.9,
            "judge_failure_share": 0.05,
            "answer_case_pass_share": 0.8,
            "value_tolerance_share": 0.05,
        },
        "trigger": {"distractor_skills": ["sec_rag/agent_eval/cases/distractors/web-research"]},
        "codex": {"login_directory": (tmp_path / "codex-login").as_posix()},
        "local_stack": {
            "postgres_port": 55444,
            "qdrant_http_port": 56344,
            "qdrant_grpc_port": 56345,
            "http_port": 58080,
            "caller_limits": {
                "read": {"per_minute": 120, "per_day": 10000},
                "filings_index": {"per_minute": 30, "per_day": 1000},
            },
        },
        "langfuse": {"enabled": True, "host": "https://langfuse.example"},
        "prices": copy.deepcopy(AGENT_PRICES),
        "profiles": {
            "quick": {
                "agents": ["claude-small"],
                "layers": ["trigger", "behaviour"],
                "runs": 1,
                "index": ["warm"],
                "comparison": False,
            },
            "full": {
                "agents": ["claude-small", "claude-large", "codex"],
                "layers": ["trigger", "behaviour", "answer"],
                "index": ["warm"],
                "comparison": False,
            },
            "comparison": {
                "agents": ["claude-small", "claude-web"],
                "layers": ["answer"],
                "index": ["warm", "cold"],
                "comparison": True,
            },
        },
    }


# The dated API prices of the agents' models (model-a runs the agent, model-h its web searches).
AGENT_PRICES = {
    "read_on": "2026-12-09",
    "source": "https://prices.example/models",
    "models": {
        "model-a": {
            "input_usd_per_million_tokens": 2.0,
            "cache_write_5m_usd_per_million_tokens": 2.5,
            "cache_write_1h_usd_per_million_tokens": 4.0,
            "cache_read_usd_per_million_tokens": 0.1,
            "output_usd_per_million_tokens": 10.0,
        },
        "model-h": {
            "input_usd_per_million_tokens": 0.1,
            "cache_write_5m_usd_per_million_tokens": 0.125,
            "cache_write_1h_usd_per_million_tokens": 0.2,
            "cache_read_usd_per_million_tokens": 0.01,
            "output_usd_per_million_tokens": 0.5,
        },
    },
    "usd_per_thousand_web_searches": 10.0,
}


def load(tmp_path, document):
    path = tmp_path / "agent_eval.json"
    text = document if isinstance(document, str) else json.dumps(document)
    path.write_text(text, encoding="utf-8")
    return load_settings(path)


def test_a_valid_file_is_loaded_into_typed_settings(tmp_path):
    settings = load(tmp_path, valid_settings(tmp_path))

    assert settings.report_root == tmp_path / "reports"
    assert [agent.name for agent in settings.agents] == [
        "claude-small",
        "claude-large",
        "codex",
        "claude-web",
    ]
    assert (settings.agents[2].adapter, settings.agents[2].gating) == ("codex", False)
    assert [agent.reasoning_effort for agent in settings.agents] == [None, None, "low", None]
    assert [(agent.skill, agent.web) for agent in settings.agents] == [
        (True, False),
        (True, False),
        (True, False),
        (False, True),
    ]
    assert settings.thresholds.value_tolerance_share == 0.05
    assert settings.judge.provider == "openai"
    assert (settings.judge.endpoint, settings.judge.model) == (
        "https://judge.example/v1",
        "judge-model",
    )
    assert settings.judge.max_retry_wait_seconds == 90
    assert settings.session.max_replies == 2
    assert settings.repetition.required_passes == 2
    assert settings.thresholds.provisional is True
    assert settings.codex.login_directory == tmp_path / "codex-login"
    assert settings.thresholds.answer_case_pass_share == 0.8
    assert settings.local_stack.qdrant_grpc_port == 56345
    assert settings.local_stack.http_port == 58080
    assert settings.local_stack.caller_limits.read.per_day == 10000
    assert settings.local_stack.caller_limits.filings_index.per_minute == 30
    assert settings.langfuse.enabled is True
    assert settings.trigger.distractor_skill_directories == (
        APP_DIRECTORY / "sec_rag/agent_eval/cases/distractors/web-research",
    )


def test_the_judge_price_is_optional_and_read_when_given(tmp_path):
    document = valid_settings(tmp_path)
    assert load(tmp_path, document).judge.price is None

    document["judge"]["price"] = PRICE
    price = load(tmp_path, document).judge.price

    assert price.model_dump() == PRICE


PRICE = {
    "input_usd_per_million_tokens": 0.25,
    "cache_write_5m_usd_per_million_tokens": 0.3125,
    "cache_write_1h_usd_per_million_tokens": 0.5,
    "cache_read_usd_per_million_tokens": 0.025,
    "output_usd_per_million_tokens": 2,
}


@pytest.mark.parametrize(
    "change",
    [
        {"input_usd_per_million_tokens": -1},
        {"cache_read_usd_per_million_tokens": -0.1},
        {"output_usd_per_million_tokens": ...},
        {"cache_write_1h_usd_per_million_tokens": ...},
        {"cached": 0},
    ],
    ids=["negative", "negative-read", "missing-output", "missing-1h-write", "unknown-field"],
)
def test_a_judge_price_that_is_not_complete_and_non_negative_is_refused(tmp_path, change):
    document = valid_settings(tmp_path)
    price = {**PRICE, **change}
    document["judge"]["price"] = {name: value for name, value in price.items() if value is not ...}

    with pytest.raises(SettingsError, match="judge.price"):
        load(tmp_path, document)


@pytest.mark.parametrize(
    ("judge", "valid"),
    [
        ({"provider": "openai", "endpoint": "https://judge.example/v1"}, True),
        ({"provider": "anthropic", "endpoint": "https://judge.example", "effort": "high"}, True),
        ({"provider": "claude_subscription", "effort": "medium"}, True),
        ({"provider": "openai"}, False),
        ({"provider": "openai", "endpoint": "https://judge.example/v1", "effort": "high"}, False),
        ({"provider": "anthropic", "endpoint": "https://judge.example"}, False),
        ({"provider": "claude_subscription"}, False),
        (
            {"provider": "claude_subscription", "endpoint": "https://x.example", "effort": "high"},
            False,
        ),
        ({"provider": "claude_subscription", "effort": "extreme"}, False),
    ],
    ids=[
        "openai", "anthropic", "subscription", "openai-without-endpoint", "openai-with-effort",
        "anthropic-without-effort", "subscription-without-effort", "subscription-with-endpoint",
        "unknown-effort",
    ],
)
def test_the_judge_has_an_endpoint_for_an_api_and_an_effort_for_a_claude_model(
    tmp_path, judge, valid
):
    document = valid_settings(tmp_path)
    document["judge"] = {
        "model": "judge-model", "max_retry_wait_seconds": 90, **judge
    }

    if valid:
        settings = load(tmp_path, document)
        assert settings.judge.provider == judge["provider"]
        assert settings.judge.effort == judge.get("effort")
    else:
        with pytest.raises(SettingsError, match="judge"):
            load(tmp_path, document)


def test_the_checked_in_configuration_is_valid_and_has_the_profiles_of_the_specification():
    settings = load_settings(SETTINGS_PATH)

    quick = resolve_profile(settings, "quick")
    full = resolve_profile(settings, "full")
    assert [agent.name for agent in quick.agents] == ["claude-sonnet"]
    assert (quick.layers, quick.runs) == (("trigger", "behaviour"), 1)
    assert [agent.name for agent in full.agents] == ["claude-sonnet", "codex"]
    assert full.layers == ("trigger", "behaviour", "answer")
    assert [agent.gating for agent in full.agents] == [True, False]
    assert full.agents[1].reasoning_effort == "medium"
    assert settings.thresholds.value_tolerance_share == 0.02
    # the user ended the provisional state on 2026-12-08
    assert settings.thresholds.provisional is False
    # the user's choice of 2026-12-04: Claude Sonnet 5.5 at its list price; of 2026-12-10: on
    # the subscription, at the effort level that the API judge ran at by default
    assert (settings.judge.provider, settings.judge.model) == (
        "claude_subscription",
        "claude-sonnet-5-5",
    )
    assert (settings.judge.endpoint, settings.judge.effort) == (None, "high")
    assert settings.judge.max_retry_wait_seconds == 120
    assert settings.judge.price.model_dump() == {
        "input_usd_per_million_tokens": 2.00,
        "cache_write_5m_usd_per_million_tokens": 2.50,
        "cache_write_1h_usd_per_million_tokens": 4.00,
        "cache_read_usd_per_million_tokens": 0.10,
        "output_usd_per_million_tokens": 10.00,
    }
    assert settings.local_stack.http_port == 47100
    assert settings.local_stack.caller_limits.model_dump() == {
        "read": {"per_minute": 120, "per_day": 10000},
        "filings_index": {"per_minute": 30, "per_day": 1000},
    }


def home_of(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    return home


def test_a_path_that_starts_with_a_tilde_is_taken_from_the_home_directory(tmp_path, monkeypatch):
    home = home_of(tmp_path, monkeypatch)
    document = valid_settings(tmp_path)
    document["report_root"] = "~/reports"
    document["codex"]["login_directory"] = "~/.codex-login"

    settings = load(tmp_path, document)

    assert settings.report_root == home / "reports"
    assert settings.codex.login_directory == home / ".codex-login"


def test_a_home_directory_inside_a_repository_is_refused(tmp_path, monkeypatch):
    home = home_of(tmp_path, monkeypatch)
    (home / ".git").mkdir()
    document = valid_settings(tmp_path)
    document["report_root"] = "~/reports"

    with pytest.raises(SettingsError, match="report_root"):
        load(tmp_path, document)


def test_the_local_file_beside_the_configuration_sets_this_machines_values(tmp_path):
    document = valid_settings(tmp_path)
    (tmp_path / "agent_eval.local.json").write_text(
        json.dumps(
            {
                "report_root": (tmp_path / "machine-reports").as_posix(),
                "codex": {"login_directory": (tmp_path / "machine-login").as_posix()},
            }
        ),
        encoding="utf-8",
    )

    settings = load(tmp_path, document)

    assert settings.report_root == tmp_path / "machine-reports"
    assert settings.codex.login_directory == tmp_path / "machine-login"
    # nothing else changes
    assert settings.local_stack.http_port == 58080
    assert [agent.name for agent in settings.agents] == [
        "claude-small",
        "claude-large",
        "codex",
        "claude-web",
    ]


@pytest.mark.parametrize(
    ("local", "field"),
    [
        ("{not json", "agent_eval.local.json"),
        ('{"report_root": "relative/reports"}', "report_root"),
        ('{"unknown": 1}', "unknown"),
    ],
    ids=["invalid-json", "relative-path", "unknown-key"],
)
def test_a_local_file_that_cannot_be_used_is_refused(tmp_path, local, field):
    (tmp_path / "agent_eval.local.json").write_text(local, encoding="utf-8")

    with pytest.raises(SettingsError, match=field):
        load(tmp_path, valid_settings(tmp_path))


def test_the_checked_in_configuration_names_no_machine_specific_path():
    document = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))

    assert document["report_root"].startswith("~/")
    assert document["codex"]["login_directory"].startswith("~/")


def test_opus_is_configured_for_on_demand_runs_only_and_is_not_gating():
    settings = load_settings(SETTINGS_PATH)

    on_demand = resolve_profile(settings, "full", agents=("claude-opus",))

    assert [(agent.name, agent.gating) for agent in on_demand.agents] == [("claude-opus", False)]


def change(path, value):
    """The valid document with the field at ``path`` replaced, or removed for ``...``."""

    def apply(document):
        node = document
        for key in path[:-1]:
            node = node[key]
        if value is ...:
            del node[path[-1]]
        else:
            node[path[-1]] = value

    return apply


@pytest.mark.parametrize(
    ("mutate", "field"),
    [
        (change(("version",), ...), "version"),
        (change(("version",), 2), "version"),
        (change(("version",), True), "version"),
        (change(("report_root",), ...), "report_root"),
        (change(("report_root",), "relative/reports"), "report_root"),
        (change(("agents",), []), "agents"),
        (change(("agents", 0, "model"), ...), "agents.0.model"),
        (change(("agents", 0, "model"), "  "), "agents.0.model"),
        (change(("agents", 0, "adapter"), MARKER), "agents.0.adapter"),
        (change(("agents", 0, "gating"), "yes"), "agents.0.gating"),
        # An agent configuration states both the skill and the web, as booleans.
        (change(("agents", 0, "skill"), ...), "agents.0.skill"),
        (change(("agents", 0, "web"), ...), "agents.0.web"),
        (change(("agents", 3, "skill"), ...), "agents.3.skill"),
        (change(("agents", 3, "web"), ...), "agents.3.web"),
        (change(("agents", 0, "skill"), "yes"), "agents.0.skill"),
        (change(("agents", 0, "web"), 0), "agents.0.web"),
        # Only a Claude session can run the web tools, and Codex runs with the skill.
        (change(("agents", 2, "web"), True), "agents.2"),
        (change(("agents", 2, "skill"), False), "agents.2"),
        (change(("profiles", "quick", "index"), ...), "profiles.quick.index"),
        (change(("profiles", "quick", "index"), "lukewarm"), "profiles.quick.index"),
        (change(("profiles", "quick", "index"), "warm"), "profiles.quick.index"),
        (change(("profiles", "quick", "index"), []), "profiles.quick.index"),
        (change(("profiles", "quick", "index"), ["warm", "warm"]), "profiles.quick.index"),
        (change(("profiles", "quick", "comparison"), ...), "profiles.quick.comparison"),
        (change(("profiles", "quick", "comparison"), "no"), "profiles.quick.comparison"),
        # The prices of the comparison come from dated configuration.
        (change(("prices",), ...), "prices"),
        (change(("prices", "read_on"), ...), "prices.read_on"),
        (change(("prices", "read_on"), "December"), "prices.read_on"),
        (change(("prices", "source"), "prices"), "prices.source"),
        (change(("prices", "models"), {}), "prices.models"),
        (
            change(("prices", "models", "model-a", "output_usd_per_million_tokens"), -1),
            "prices.models.model-a.output_usd_per_million_tokens",
        ),
        (
            change(("prices", "models", "model-a", "cache_write_1h_usd_per_million_tokens"), ...),
            "prices.models.model-a.cache_write_1h_usd_per_million_tokens",
        ),
        (change(("prices", "usd_per_thousand_web_searches"), ...), "prices.usd_per_thousand"),
        (change(("prices", "usd_per_thousand_web_searches"), -10), "prices.usd_per_thousand"),
        (change(("agents", 0, "reasoning_effort"), "low"), "agents.0.reasoning_effort"),
        (change(("agents", 2, "reasoning_effort"), ...), "agents.2.reasoning_effort"),
        (change(("agents", 2, "reasoning_effort"), None), "agents.2.reasoning_effort"),
        (change(("agents", 2, "reasoning_effort"), f'a" {MARKER}'), "agents.2.reasoning_effort"),
        (change(("agents", 0, "name"), "a b"), "agents.0.name"),
        (change(("agents", 1, "name"), "claude-small"), "agents"),
        (change(("judge",), ...), "judge"),
        (change(("judge", "provider"), ...), "judge.provider"),
        (change(("judge", "provider"), MARKER), "judge.provider"),
        (change(("judge", "endpoint"), MARKER), "judge.endpoint"),
        (change(("judge", "endpoint"), f"https://host:{MARKER}/v1"), "judge.endpoint"),
        (change(("judge", "model"), 5), "judge.model"),
        (change(("judge", "max_retry_wait_seconds"), ...), "judge.max_retry_wait_seconds"),
        (change(("judge", "max_retry_wait_seconds"), 0), "judge.max_retry_wait_seconds"),
        (change(("judge", "max_retry_wait_seconds"), "90"), "judge.max_retry_wait_seconds"),
        (change(("session", "max_turns"), 0), "session.max_turns"),
        (change(("session", "max_replies"), -1), "session.max_replies"),
        (change(("session", "timeout_seconds"), "600"), "session.timeout_seconds"),
        (change(("repetition", "runs"), ...), "repetition.runs"),
        (change(("repetition", "runs"), True), "repetition.runs"),
        (change(("repetition", "required_passes"), 4), "repetition.required_passes"),
        (change(("repetition", "required_passes"), 0), "repetition.required_passes"),
        (change(("thresholds", "provisional"), ...), "thresholds.provisional"),
        (change(("thresholds", "trigger_recall"), 1.5), "thresholds.trigger_recall"),
        (change(("thresholds", "false_trigger_rate"), -0.1), "thresholds.false_trigger_rate"),
        (change(("thresholds", "judge_agreement"), "0.9"), "thresholds.judge_agreement"),
        (change(("thresholds", "value_tolerance_share"), ...), "thresholds.value_tolerance_share"),
        (change(("thresholds", "value_tolerance_share"), 2), "thresholds.value_tolerance_share"),
        (change(("trigger", "distractor_skills"), "one"), "trigger.distractor_skills"),
        (change(("codex",), ...), "codex"),
        (change(("codex", "login_directory"), ...), "codex.login_directory"),
        (change(("codex", "login_directory"), f"relative/{MARKER}"), "codex.login_directory"),
        (change(("local_stack", "postgres_port"), 70000), "local_stack.postgres_port"),
        (change(("local_stack", "qdrant_http_port"), "56344"), "local_stack.qdrant_http_port"),
        (change(("local_stack", "qdrant_grpc_port"), 56344), "local_stack"),
        (change(("local_stack", "http_port"), ...), "local_stack.http_port"),
        (change(("local_stack", "http_port"), 55444), "local_stack"),
        (change(("local_stack", "caller_limits"), ...), "local_stack.caller_limits"),
        (
            change(("local_stack", "caller_limits", "read", "per_minute"), 0),
            "local_stack.caller_limits.read.per_minute",
        ),
        (
            change(("local_stack", "caller_limits", "read", "per_day"), "10000"),
            "local_stack.caller_limits.read.per_day",
        ),
        (
            change(("local_stack", "caller_limits", "filings_index"), ...),
            "local_stack.caller_limits.filings_index",
        ),
        (change(("langfuse", "enabled"), 1), "langfuse.enabled"),
        (change(("langfuse", "host"), "ftp://langfuse.example"), "langfuse.host"),
        (change(("profiles",), {}), "profiles"),
        (change(("profiles", "quick", "agents"), [MARKER]), "profiles.quick.agents"),
        (change(("profiles", "quick", "agents"), []), "profiles.quick.agents"),
        (change(("profiles", "quick", "layers"), ["trigger", MARKER]), "profiles.quick.layers.1"),
        (change(("profiles", "quick", "layers"), ["answer", "answer"]), "profiles.quick.layers"),
        (change(("profiles", "quick", "runs"), 0), "profiles.quick.runs"),
        (change(("unexpected",), MARKER), "unexpected"),
        (change(("judge", "temperature"), 0), "judge.temperature"),
    ],
)
def test_an_invalid_field_is_rejected_by_name_without_echoing_its_value(tmp_path, mutate, field):
    document = valid_settings(tmp_path)
    mutate(document)

    with pytest.raises(SettingsError) as raised:
        load(tmp_path, document)

    assert field in str(raised.value)
    assert MARKER not in str(raised.value)


def test_a_report_root_inside_a_repository_is_rejected(tmp_path):
    (tmp_path / "checkout" / ".git").mkdir(parents=True)
    document = valid_settings(tmp_path)
    document["report_root"] = (tmp_path / "checkout" / "reports").as_posix()

    with pytest.raises(SettingsError, match="report_root"):
        load(tmp_path, document)


def test_a_codex_login_directory_inside_a_repository_is_rejected(tmp_path):
    (tmp_path / "checkout" / ".git").mkdir(parents=True)
    document = valid_settings(tmp_path)
    document["codex"]["login_directory"] = (tmp_path / "checkout" / "login").as_posix()

    with pytest.raises(SettingsError, match="codex.login_directory"):
        load(tmp_path, document)


@pytest.mark.parametrize(
    "text",
    ["{", '{"version": 1, "version": 1}', '{"version": NaN}', "[]"],
    ids=["syntax", "duplicate-key", "not-a-number", "not-an-object"],
)
def test_a_file_that_is_not_one_strict_json_object_is_rejected(tmp_path, text):
    with pytest.raises(SettingsError, match="agent_eval.json"):
        load(tmp_path, text)


def test_a_missing_file_is_rejected(tmp_path):
    with pytest.raises(SettingsError, match="absent.json"):
        load_settings(tmp_path / "absent.json")


def names(profile):
    return [agent.name for agent in profile.agents]


def test_a_profile_without_overrides_takes_the_configured_repetition(tmp_path):
    profile = resolve_profile(load(tmp_path, valid_settings(tmp_path)), "full")

    assert profile.name == "full"
    assert names(profile) == ["claude-small", "claude-large", "codex"]
    assert profile.layers == ("trigger", "behaviour", "answer")
    assert (profile.runs, profile.required_passes) == (3, 2)


def test_a_profile_with_fewer_runs_than_required_passes_requires_every_run(tmp_path):
    profile = resolve_profile(load(tmp_path, valid_settings(tmp_path)), "quick")

    assert (profile.runs, profile.required_passes) == (1, 1)


@pytest.mark.parametrize(("runs", "required"), [(1, 1), (2, 2), (5, 2)])
def test_the_runs_override_replaces_the_number_of_runs(tmp_path, runs, required):
    settings = load(tmp_path, valid_settings(tmp_path))

    for name in ("quick", "full"):
        profile = resolve_profile(settings, name, runs=runs)
        assert (profile.runs, profile.required_passes) == (runs, required)


def test_the_agents_override_replaces_the_agents_of_the_profile(tmp_path):
    settings = load(tmp_path, valid_settings(tmp_path))

    profile = resolve_profile(settings, "full", agents=("codex", "claude-small"))

    assert names(profile) == ["codex", "claude-small"]
    assert profile.layers == ("trigger", "behaviour", "answer")


def test_the_agents_override_may_name_any_configured_agent(tmp_path):
    """The ``quick`` profile can be run with the Codex agent."""
    settings = load(tmp_path, valid_settings(tmp_path))

    profile = resolve_profile(settings, "quick", agents=("codex",))

    assert names(profile) == ["codex"]
    assert profile.layers == ("trigger", "behaviour")


def test_the_layers_override_narrows_the_profile_and_keeps_the_layer_order(tmp_path):
    settings = load(tmp_path, valid_settings(tmp_path))

    profile = resolve_profile(settings, "full", layers=("answer", "trigger"))

    assert profile.layers == ("trigger", "answer")


@pytest.mark.parametrize(
    ("name", "overrides", "field"),
    [
        (MARKER, {}, "--profile"),
        ("quick", {"agents": (MARKER,)}, "--agents"),
        ("quick", {"agents": ()}, "--agents"),
        ("quick", {"agents": ("codex", "codex")}, "--agents"),
        ("quick", {"layers": ("answer",)}, "--layers"),
        ("full", {"layers": (MARKER,)}, "--layers"),
        ("full", {"layers": ()}, "--layers"),
        ("full", {"layers": ("answer", "answer")}, "--layers"),
        ("full", {"runs": 0}, "--runs"),
    ],
)
def test_an_unusable_selection_is_rejected_by_option_name(tmp_path, name, overrides, field):
    settings = load(tmp_path, valid_settings(tmp_path))

    with pytest.raises(SettingsError) as raised:
        resolve_profile(settings, name, **overrides)

    assert field in str(raised.value)
    assert MARKER not in str(raised.value)


def test_an_agent_without_the_skill_runs_the_answer_layer_only(tmp_path):
    settings = load(tmp_path, valid_settings(tmp_path))

    web = resolve_profile(settings, "full", agents=("claude-web",), layers=("answer",))

    assert [(agent.skill, agent.web) for agent in web.agents] == [(False, True)]
    for layers in (None, ("trigger",), ("answer", "behaviour")):
        with pytest.raises(SettingsError, match="--agents: claude-web has no skill"):
            resolve_profile(settings, "full", agents=("claude-web",), layers=layers)


def test_the_index_state_comes_from_the_profile_and_the_option_replaces_it(tmp_path):
    settings = load(tmp_path, valid_settings(tmp_path))

    assert resolve_profile(settings, "full").index == "warm"
    assert resolve_profile(settings, "full", index="cold").index == "cold"


def test_the_checked_in_configuration_states_the_arms_it_has(tmp_path):
    settings = load_settings(SETTINGS_PATH)

    arms = {agent.name: (agent.skill, agent.web) for agent in settings.agents}

    # The sec-rag arm is today's behaviour; the web arm runs the web tools and has no skill.
    assert arms == {
        "claude-sonnet": (True, False),
        "claude-opus": (True, False),
        "codex": (True, False),
        "claude-sonnet-web": (False, True),
    }
    # The web arm runs in the comparison profile only.
    assert [name for name in settings.profiles if profile_has_web_arm(settings, name)] == [
        "comparison"
    ]


def profile_has_web_arm(settings, profile_name):
    arms = {agent.name: agent for agent in settings.agents}
    return any(not arms[name].skill for name in settings.profiles[profile_name].agents)


# --------------------------------------------------------------------------- comparison


def test_the_checked_in_comparison_profile_runs_both_arms_on_the_answer_layer_warm_and_cold():
    settings = load_settings(SETTINGS_PATH)

    warm, cold = resolve_runs(settings, "comparison")

    # Spec, Configuration: agents claude-sonnet and claude-sonnet-web, layer answer, warm and
    # cold for the sec-rag arm.
    assert names(warm) == ["claude-sonnet", "claude-sonnet-web"]
    assert (warm.layers, warm.index) == (("answer",), "warm")
    assert names(cold) == ["claude-sonnet"]
    assert (cold.layers, cold.index) == (("answer",), "cold")
    assert settings.profiles["comparison"].comparison is True
    assert not settings.profiles["quick"].comparison and not settings.profiles["full"].comparison


def test_the_checked_in_prices_are_those_read_from_the_pricing_page_with_their_date():
    """The values of the provider investigation (T1, read 2026-12-09): Sonnet 5.5 runs the
    agent, Haiku 5.5 its web searches, a search costs 10 USD per 1,000."""
    prices = load_settings(SETTINGS_PATH).prices

    assert prices.read_on.isoformat() == "2026-12-09"
    assert prices.source == "https://platform.claude.com/docs/en/about-claude/pricing"
    assert {model: tuple(price.model_dump().values()) for model, price in prices.models.items()} == {
        "claude-sonnet-5-5": (2.00, 2.50, 4.00, 0.10, 10.00),
        "claude-haiku-5-5": (0.10, 0.125, 0.20, 0.01, 0.50),
    }
    assert prices.usd_per_thousand_web_searches == 10.00


def test_a_profile_runs_once_per_state_of_its_index_and_later_states_only_with_the_skill(
    tmp_path,
):
    settings = load(tmp_path, valid_settings(tmp_path))

    runs = resolve_runs(settings, "comparison", runs=2)

    assert [(names(run), run.layers, run.index, run.runs) for run in runs] == [
        (["claude-small", "claude-web"], ("answer",), "warm", 2),
        (["claude-small"], ("answer",), "cold", 2),
    ]


def test_a_profile_with_several_states_runs_its_other_layers_once(tmp_path):
    document = valid_settings(tmp_path)
    document["profiles"]["full"]["index"] = ["cold", "warm"]
    settings = load(tmp_path, document)

    first, second = resolve_runs(settings, "full")

    assert (first.layers, first.index) == (("trigger", "behaviour", "answer"), "cold")
    assert (second.layers, second.index) == (("answer",), "warm")
    assert names(second) == names(first)


@pytest.mark.parametrize(
    ("name", "overrides"),
    [
        ("full", {}),  # one state
        ("comparison", {"index": "cold"}),  # the option replaces the states
        ("comparison", {"agents": ("claude-web",)}),  # no agent uses an index
    ],
)
def test_a_profile_runs_once_with_one_state_or_without_an_agent_that_uses_the_index(
    tmp_path, name, overrides
):
    settings = load(tmp_path, valid_settings(tmp_path))

    (run,) = resolve_runs(settings, name, **overrides)

    assert run.index == overrides.get("index", "warm")


@pytest.mark.parametrize(
    ("skill", "web", "index", "arm"),
    [
        (True, False, "warm", "sec-rag-warm"),
        (True, False, "cold", "sec-rag-cold"),
        (True, False, None, "sec-rag"),
        (False, True, "warm", "web"),
        (False, True, None, "web"),
        (True, True, "cold", "sec-rag-web-cold"),
        (False, False, "warm", "no-tools"),
    ],
)
def test_the_arm_names_what_the_agent_has_and_with_the_skill_the_index(skill, web, index, arm):
    assert arm_name(skill=skill, web=web, index=index) == arm
