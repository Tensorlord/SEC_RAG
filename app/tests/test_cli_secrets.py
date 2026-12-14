"""The CLI resolves its configured secrets before any setting is read, and configuration
faults map to one exit code (configuration_error, exit 3, as ON_DEMAND_CLI.md documents)."""

import io
import json
from pathlib import Path

import pytest

from sec_rag import errors
from sec_rag.facts.query import FactsConfig, FactsService
from sec_rag.pipeline import application as application_module
from sec_rag.pipeline.transports import cli_main
from sec_rag.secrets import resolve_process_secrets

CONFIG_PATH = Path(__file__).parents[1] / "config" / "on_demand.v1.json"
REQUEST = '{"company":"X","period":"FY2025","concept":"Revenues"}'
ARGUMENTS = ["facts", "search", "--output", "json", "--request-json", "-"]
PROCESS_NAMES = ["OPENAI_API_KEY", "VOYAGE_API_KEY", "DATABASE_URL"]
DEPLOYMENT_ONLY_NAMES = ["POSTGRES_PASSWORD"]


class FakeStore:
    def __init__(self, values):
        self.values, self.calls = values, []

    def get_secrets(self, project_id, required_names=None):
        self.calls.append((project_id, tuple(required_names)))
        return dict(self.values)


def write_configuration(directory, *, source="bitwarden", process_secrets=None):
    """Operator configuration beside a secrets.json that mirrors the repository file."""
    repository = json.loads((CONFIG_PATH.parent / "secrets.json").read_text(encoding="utf-8"))
    secrets = {**repository, "source": source, "bitwarden_project_id": "project-id",
               "bitwarden_access_token_file": "token-file"}
    if process_secrets is not None:
        secrets["process_secrets"] = process_secrets
    (directory / "secrets.json").write_text(json.dumps(secrets), encoding="utf-8")
    config = directory / "on_demand.v1.json"
    config.write_text(CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    return config


@pytest.fixture
def clean_environment(monkeypatch):
    for name in PROCESS_NAMES + DEPLOYMENT_ONLY_NAMES:
        monkeypatch.delenv(name, raising=False)


def run_cli(config, store):
    output = io.StringIO()
    code = cli_main(ARGUMENTS, stdin=io.StringIO(REQUEST), stdout=output, stderr=io.StringIO(),
                    secret_store=store)
    return code, json.loads(output.getvalue())


def test_cli_fetches_the_configured_process_secrets_before_reading_settings(
        tmp_path, monkeypatch, clean_environment):
    config = write_configuration(tmp_path)
    monkeypatch.setenv("SEC_RAG_CONFIG", str(config))
    store = FakeStore({name: f"value-of-{name}" for name in PROCESS_NAMES})
    seen = {}

    def stop_at_settings():
        import os

        seen.update({name: os.environ.get(name) for name in PROCESS_NAMES})
        raise errors.ConfigurationError("stop after settings")

    monkeypatch.setattr("sec_rag.config.get_settings", stop_at_settings)

    code, response = run_cli(config, store)

    assert seen == {name: f"value-of-{name}" for name in PROCESS_NAMES}
    assert store.calls == [("project-id", tuple(PROCESS_NAMES))]
    assert (code, response["status"]) == (3, "configuration_error")


def test_cli_does_not_ask_the_store_for_deployment_only_names(
        tmp_path, monkeypatch, clean_environment):
    config = write_configuration(tmp_path)
    monkeypatch.setenv("SEC_RAG_CONFIG", str(config))
    store = FakeStore({name: "v" for name in PROCESS_NAMES})
    monkeypatch.setattr("sec_rag.config.get_settings",
                        lambda: (_ for _ in ()).throw(errors.ConfigurationError()))

    run_cli(config, store)

    requested = set(store.calls[0][1])
    assert requested.isdisjoint(DEPLOYMENT_ONLY_NAMES)


@pytest.mark.parametrize("missing", PROCESS_NAMES)
def test_cli_missing_secret_name_is_configuration_error_exit_3(
        tmp_path, monkeypatch, clean_environment, missing):
    config = write_configuration(tmp_path)
    monkeypatch.setenv("SEC_RAG_CONFIG", str(config))
    values = {name: "secret-value-123" for name in PROCESS_NAMES if name != missing}
    reached_settings = []
    monkeypatch.setattr("sec_rag.config.get_settings", lambda: reached_settings.append(1))

    code, response = run_cli(config, FakeStore(values))

    assert code == 3
    assert response["status"] == response["error_class"] == "configuration_error"
    assert "secret-value-123" not in json.dumps(response)
    assert reached_settings == []


def test_cli_secret_store_values_replace_inherited_environment(
        tmp_path, monkeypatch, clean_environment):
    config = write_configuration(tmp_path)
    monkeypatch.setenv("SEC_RAG_CONFIG", str(config))
    monkeypatch.setenv("OPENAI_API_KEY", "inherited")
    store = FakeStore({name: "from-store" for name in PROCESS_NAMES})
    seen = []

    def stop_at_settings():
        import os

        seen.append(os.environ["OPENAI_API_KEY"])
        raise errors.ConfigurationError()

    monkeypatch.setattr("sec_rag.config.get_settings", stop_at_settings)

    run_cli(config, store)

    assert seen == ["from-store"]


def test_environment_source_leaves_the_process_environment_alone(tmp_path):
    config = write_configuration(tmp_path, source="environment")
    environ = {}

    assert resolve_process_secrets(config.parent / "secrets.json", environ=environ,
                                   store=FakeStore({})) == {}
    assert environ == {}


@pytest.mark.parametrize("process_secrets", [
    ["OPENAI_API_KEY", "NOT_A_DEPLOYMENT_NAME"],
    ["OPENAI_API_KEY", "OPENAI_API_KEY"],
    [],
    "OPENAI_API_KEY",
])
def test_process_secrets_must_be_a_subset_of_the_deployment_names(tmp_path, process_secrets):
    config = write_configuration(tmp_path, process_secrets=process_secrets)

    with pytest.raises(errors.ConfigurationError):
        resolve_process_secrets(config.parent / "secrets.json", environ={},
                                store=FakeStore({}))


def test_a_directory_without_secrets_configuration_is_a_configuration_error(
        tmp_path, monkeypatch, clean_environment):
    config = tmp_path / "on_demand.v1.json"
    config.write_text(CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setenv("SEC_RAG_CONFIG", str(config))

    code, response = run_cli(config, FakeStore({}))

    assert (code, response["status"]) == (3, "configuration_error")


def test_there_is_one_configuration_error_class():
    assert application_module.ConfigurationError is errors.ConfigurationError


def test_facts_search_without_database_secret_is_configuration_error_exit_3(monkeypatch):
    from tests.test_pipeline_application import make_application

    app, _ = make_application()
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["facts"]
    app.facts = FactsService(FactsConfig.from_mapping(config))
    monkeypatch.delenv(config["database_url_environment"], raising=False)
    output = io.StringIO()

    code = cli_main(
        ARGUMENTS,
        stdin=io.StringIO('{"company":"320193","period":"FY2023","concept":"Revenues"}'),
        stdout=output, stderr=io.StringIO(), application_factory=lambda: app)

    response = json.loads(output.getvalue())
    assert (code, response["status"], response["error_class"]) == (
        3, "configuration_error", "configuration_error")


def test_sec_access_fetches_only_the_database_url_from_the_store(
        tmp_path, monkeypatch, clean_environment):
    """The facts refresh reads no provider key, so it asks the store for none."""
    import asyncio

    from sec_rag.config import get_settings
    from sec_rag.pipeline.runtime import create_sec_access
    from sec_rag.pipeline.service_runtime import close_runtime_resources

    config = write_configuration(tmp_path)
    monkeypatch.setenv("SEC_USER_AGENT", "Test Runner test@example.com")
    url = "postgresql+psycopg://user:password@127.0.0.1:1/sec_rag"
    store = FakeStore({"DATABASE_URL": url})
    get_settings.cache_clear()

    access = create_sec_access(str(config), secret_store=store)
    asyncio.run(close_runtime_resources(access.resources))

    assert store.calls == [("project-id", ("DATABASE_URL",))]
    assert access.database_url == url


def test_a_process_reads_no_name_outside_the_configured_process_secrets(tmp_path):
    config = write_configuration(tmp_path, process_secrets=["DATABASE_URL"])

    with pytest.raises(errors.ConfigurationError):
        resolve_process_secrets(config.parent / "secrets.json", environ={},
                                store=FakeStore({}), names=["OPENAI_API_KEY"])
