"""The agent evaluation's use of the shared local stack: its names and its configured values."""

from __future__ import annotations

from functools import partial

from sec_rag.agent_eval.runner import STACK_CALLER_NAME, STACK_COMPOSE_PROJECT, Dependencies
from sec_rag.agent_eval.settings import SETTINGS_PATH, load_settings
from sec_rag.local_stack import running_local_stack
from sec_rag.pipeline.http_transport import CallerRegistry, load_http_config
from tests.test_local_stack import SECRETS, FakeHost


def test_the_run_starts_the_stack_under_the_names_the_documents_give(tmp_path) -> None:
    # A killed run leaves the Compose project `secrag-eval` behind; this is the name to remove it by.
    start = Dependencies().local_stack
    assert isinstance(start, partial) and start.func is running_local_stack
    assert start.keywords == {"compose_project": "secrag-eval", "caller_name": "agent-eval"}
    assert (STACK_COMPOSE_PROJECT, STACK_CALLER_NAME) == ("secrag-eval", "agent-eval")


def test_the_configured_settings_start_a_stack_on_their_port_with_their_limits(tmp_path) -> None:
    settings = load_settings(SETTINGS_PATH).local_stack
    host = FakeHost()
    host.service_is_live = lambda port: port == settings.http_port
    seen = {}

    with Dependencies().local_stack(
        settings, secret_values=SECRETS, filings=(), work_dir=tmp_path / "stack", host=host,
    ) as stack:
        config = load_http_config(tmp_path / "stack" / "config" / "on_demand.v1.json")
        token = stack.token_file.read_text(encoding="utf-8").strip()
        seen["caller"] = CallerRegistry(config.caller_registry_path).authenticate(token)

    assert stack.base_url == "http://127.0.0.1:47100"
    limits = {
        "read": {"per_minute": 120, "per_day": 10000},
        "filings_index": {"per_minute": 30, "per_day": 1000},
    }
    assert config.global_limits == limits
    assert seen["caller"].limits == limits
    assert seen["caller"].name == "agent-eval"
