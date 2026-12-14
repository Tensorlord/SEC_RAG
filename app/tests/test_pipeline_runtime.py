"""Runtime configuration checks for the production pipeline composition."""

import io
import json
import shutil
from pathlib import Path

import pytest

from sec_rag.pipeline.application import ConfigurationError
from sec_rag.pipeline.runtime import create_application
from sec_rag.pipeline.transports import cli_main

CONFIG_PATH = Path(__file__).parents[1] / "config" / "on_demand.v1.json"


@pytest.fixture(autouse=True)
def secrets_configuration_beside_the_operator_configuration(tmp_path):
    (tmp_path / "secrets.json").write_text(
        (CONFIG_PATH.parent / "secrets.json").read_text(encoding="utf-8"), encoding="utf-8")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("hosted_reranker_endpoint", ""),
        ("hosted_reranker_endpoint", "   "),
        ("hosted_reranker_model", ""),
        ("hosted_reranker_model", "   "),
    ],
)
def test_runtime_rejects_empty_hosted_reranker_configuration(tmp_path, key, value):
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config[key] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ConfigurationError) as error:
        create_application(str(path))

    assert str(error.value) == "Pipeline application configuration is unavailable or invalid"


@pytest.mark.parametrize("key", ["hosted_reranker_endpoint", "hosted_reranker_model"])
def test_runtime_rejects_missing_hosted_reranker_configuration(tmp_path, key):
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    configured_value = config.pop(key)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ConfigurationError) as error:
        create_application(str(path))

    assert configured_value not in str(error.value)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("hosted_reranker_endpoint", ""),
        ("hosted_reranker_endpoint", "   "),
        ("hosted_reranker_model", ""),
        ("hosted_reranker_model", "   "),
        ("hosted_reranker_endpoint", None),
        ("hosted_reranker_model", None),
    ],
)
def test_cli_reports_invalid_reranker_configuration_safely(
    tmp_path, monkeypatch, key, value
):
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if value is None:
        config.pop(key)
    else:
        config[key] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv("SEC_RAG_CONFIG", str(path))
    output = io.StringIO()

    code = cli_main(
        ["facts", "search", "--output", "json", "--request-json", "-"],
        stdin=io.StringIO('{"company":"X","period":"FY2025","concept":"Revenues"}'),
        stdout=output,
    )

    assert code == 3
    response = json.loads(output.getvalue())
    assert response["error_class"] == "configuration_error"
    assert response["status"] == "configuration_error"
    assert "api.voyageai.com" not in output.getvalue()
    assert "rerank-3" not in output.getvalue()


@pytest.fixture
def service_environment(monkeypatch):
    """A complete process environment, so only the configuration under test can fail."""
    from sec_rag.config import get_settings

    for name, value in {
        "OPENAI_API_KEY": "test-key-never-log", "VOYAGE_API_KEY": "test-key-never-log",
        "SEC_USER_AGENT": "Test Runner test@example.com",
        "DATABASE_URL": "postgresql+psycopg://user:password@127.0.0.1:1/sec_rag",
        "QDRANT_URL": "http://127.0.0.1:1",
    }.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _write_config(tmp_path, mutate=None):
    """Copy the configuration directory (the runtime reads ``config/bulk`` beside the file)."""
    shutil.copytree(CONFIG_PATH.parent, tmp_path / "app" / "config")
    path = tmp_path / "app" / "config" / CONFIG_PATH.name
    config = json.loads(path.read_text(encoding="utf-8"))
    if mutate:
        mutate(config)
    path.write_text(json.dumps(config), encoding="utf-8")
    return str(path)


def test_checked_in_configuration_holds_exactly_the_keys_the_loaders_read():
    from sec_rag.pipeline.runtime import configuration_keys

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    declared = configuration_keys()

    assert set(config) == declared[""]
    for section, keys in declared.items():
        if section:
            assert set(config[section]) == keys, section


def test_runtime_composes_the_checked_in_configuration(tmp_path, service_environment):
    assert create_application(_write_config(tmp_path)) is not None


def _unknown_top_level(config):
    config["indexing"] = {"qdrant_url": "http://localhost:6333"}


def _unknown_in_section(section):
    def mutate(config):
        config[section]["unread_key"] = 1
    return mutate


@pytest.mark.parametrize("mutate", [
    _unknown_top_level, *(_unknown_in_section(name) for name in
                          ("pipeline", "operations", "http", "catalog", "facts")),
], ids=["top-level", "pipeline", "operations", "http", "catalog", "facts"])
def test_runtime_rejects_a_key_no_loader_reads(tmp_path, service_environment, mutate):
    with pytest.raises(ConfigurationError):
        create_application(_write_config(tmp_path, mutate))


def _declared_keys(section):
    from sec_rag.pipeline.runtime import configuration_keys

    return sorted(configuration_keys()[section])


@pytest.mark.parametrize(("section", "key"), [
    (section, key) for section in ("pipeline", "operations", "catalog", "facts")
    for key in _declared_keys(section)
])
def test_runtime_requires_every_key_the_loaders_declare(tmp_path, service_environment, section, key):
    with pytest.raises(ConfigurationError):
        create_application(_write_config(tmp_path, lambda config: config[section].pop(key)))


def _set_facts(path, value):
    """Replace one value of the ``facts`` section, addressed by its key path."""
    def mutate(config):
        target = config["facts"]
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    return mutate


# Rules of the facts section, checked when the application starts.
@pytest.mark.parametrize("mutate", [
    lambda config: config.update(facts=[]),
    _set_facts(["database_url_environment"], "DATABASE URL"),
    _set_facts(["database_url_environment"], ""),
    _set_facts(["taxonomy"], ""),
    _set_facts(["taxonomy"], 1),
    _set_facts(["forms_by_period"], {"annual": ["10-K"]}),
    _set_facts(["forms_by_period", "semiannual"], ["10-K"]),
    _set_facts(["forms_by_period", "annual"], []),
    _set_facts(["forms_by_period", "annual"], ["10-K", "10-K"]),
    _set_facts(["forms_by_period", "quarterly"], ["10-K"]),
    _set_facts(["forms_by_period", "quarterly"], "10-Q"),
    _set_facts(["units"], ["USD"]),
], ids=[
    "section-not-object", "environment-name-with-space", "environment-name-empty",
    "taxonomy-empty", "taxonomy-not-string", "quarterly-missing", "unknown-period",
    "annual-empty", "annual-duplicate", "quarterly-annual-form", "quarterly-string",
    "unknown-key",
])
def test_runtime_rejects_a_malformed_facts_section(tmp_path, service_environment, mutate):
    with pytest.raises(ConfigurationError):
        create_application(_write_config(tmp_path, mutate))


def test_facts_search_with_units_as_a_string_is_a_configuration_error_not_no_match(
        tmp_path, service_environment, monkeypatch):
    monkeypatch.setenv("SEC_RAG_CONFIG", _write_config(tmp_path, _set_facts(["units"], "USD")))
    output = io.StringIO()

    code = cli_main(
        ["facts", "search", "--output", "json", "--request-json", "-"],
        stdin=io.StringIO('{"company":"320193","period":"FY2023","concept":"Revenues"}'),
        stdout=output, stderr=io.StringIO(),
    )

    response = json.loads(output.getvalue())
    assert (code, response["status"], response["error_class"]) == (
        3, "configuration_error", "configuration_error")


def test_runtime_requires_the_configuration_path(service_environment):
    with pytest.raises(ConfigurationError):
        create_application(None)


@pytest.mark.parametrize(("total", "foreground"), [(11, 6), (8, 8), (8, 0)])
def test_runtime_rejects_a_sec_rate_above_the_protocol_limit_or_a_foreground_share_outside_it(
        tmp_path, service_environment, total, foreground):
    def mutate(config):
        config["pipeline"].update(sec_total_rate=total, sec_foreground_share=foreground)

    with pytest.raises(ConfigurationError):
        create_application(_write_config(tmp_path, mutate))


def _write_raw_config(tmp_path, section, key, literal):
    """Write the configuration with ``literal`` as raw JSON text (NaN and Infinity included)."""
    path = _write_config(tmp_path)
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    document[section][key] = "@@"
    Path(path).write_text(
        json.dumps(document).replace('"@@"', literal), encoding="utf-8")
    return path


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "0", "-1", "true", '"5"'])
@pytest.mark.parametrize("key", ["foreground_timeout_seconds", "response_reserve_seconds",
                                 "poll_interval_seconds"])
def test_runtime_rejects_a_wait_that_is_not_a_positive_finite_number(
        tmp_path, service_environment, key, literal):
    path = _write_raw_config(tmp_path, "operations", key, literal)

    with pytest.raises(ConfigurationError):
        create_application(path)


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "7.5", "true"])
@pytest.mark.parametrize("key", ["sec_total_rate", "sec_foreground_share"])
def test_runtime_rejects_a_sec_rate_that_is_not_an_integer(
        tmp_path, service_environment, key, literal):
    path = _write_raw_config(tmp_path, "pipeline", key, literal)

    with pytest.raises(ConfigurationError):
        create_application(path)


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "0", "-1", "100"])
def test_http_configuration_rejects_a_deadline_that_is_not_finite_and_in_range(tmp_path, literal):
    from sec_rag.pipeline.http_transport import load_http_config

    path = _write_raw_config(tmp_path, "http", "request_deadline_seconds", literal)

    with pytest.raises(ConfigurationError):
        load_http_config(path)


@pytest.mark.parametrize("key", ["freshness_seconds", "http_timeout_seconds"])
@pytest.mark.parametrize("literal", ["NaN", "Infinity", "0", "-1"])
def test_catalog_configuration_rejects_a_duration_that_is_not_positive_and_finite(
        tmp_path, key, literal):
    from sec_rag.catalog import CatalogConfig

    path = _write_raw_config(tmp_path, "catalog", key, literal)

    with pytest.raises(ValueError):
        CatalogConfig.load(path)


@pytest.mark.parametrize("literal", ["NaN", "Infinity"])
def test_cli_reports_a_non_finite_wait_as_configuration_error(
        tmp_path, service_environment, monkeypatch, literal):
    monkeypatch.setenv("SEC_RAG_CONFIG", _write_raw_config(
        tmp_path, "operations", "foreground_timeout_seconds", literal))
    output = io.StringIO()

    code = cli_main(
        ["facts", "search", "--output", "json", "--request-json", "-"],
        stdin=io.StringIO('{"company":"X","period":"FY2025","concept":"Revenues"}'),
        stdout=output, stderr=io.StringIO())

    assert code == 3
    assert json.loads(output.getvalue())["error_class"] == "configuration_error"


# --- the company directory in the composition -----------------------------------------------------

COMPANY_KEYS = {"max_matches", "max_response_bytes", "ttl_seconds", "download_wait_seconds"}


def test_the_company_directory_section_has_exactly_the_four_keys_and_the_checked_in_file_agrees():
    from sec_rag.pipeline.runtime import configuration_keys

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    assert configuration_keys()["company_directory"] == COMPANY_KEYS
    assert set(config["company_directory"]) == COMPANY_KEYS
    assert "company_directory" in configuration_keys()[""]


def test_runtime_composes_the_directory_from_the_section_of_the_configuration(
        tmp_path, service_environment):
    application = create_application(_write_config(
        tmp_path, lambda config: config["company_directory"].update(max_matches=3)))

    assert application.company_directory is not None
    assert application.company_directory.config.max_matches == 3
    assert application.company_directory.config.download_wait_seconds == 20


@pytest.mark.parametrize("key", sorted(COMPANY_KEYS))
def test_runtime_requires_every_key_of_the_company_directory_section(
        tmp_path, service_environment, key):
    with pytest.raises(ConfigurationError):
        create_application(_write_config(tmp_path, lambda config: config["company_directory"].pop(key)))


def test_runtime_requires_the_company_directory_section(tmp_path, service_environment):
    with pytest.raises(ConfigurationError):
        create_application(_write_config(tmp_path, lambda config: config.pop("company_directory")))


def test_runtime_rejects_a_key_of_the_company_directory_section_that_no_loader_reads(
        tmp_path, service_environment):
    with pytest.raises(ConfigurationError):
        create_application(_write_config(tmp_path, _unknown_in_section("company_directory")))


@pytest.mark.parametrize(("deadline", "wait", "accepted"), [
    (95, 95, False), (95, 94.9, True), (95, 100, False), (95, 20, True),
    (15, 20, False), (15, 14, True), (15, 15, False),
], ids=["equal", "just-below", "above", "checked-in", "short-deadline", "short-below", "short-equal"])
def test_runtime_refuses_a_download_wait_that_is_not_below_the_request_deadline(
        tmp_path, service_environment, deadline, wait, accepted):
    def mutate(config):
        config["http"]["request_deadline_seconds"] = deadline
        config["company_directory"]["download_wait_seconds"] = wait

    path = _write_config(tmp_path, mutate)

    if accepted:
        assert create_application(path).company_directory.config.download_wait_seconds == wait
    else:
        with pytest.raises(ConfigurationError):
            create_application(path)


def test_the_directory_downloads_the_ticker_file_once_in_the_foreground_for_two_lookups():
    import asyncio

    from sec_rag.pipeline.company_directory import CompanyDirectoryConfig
    from sec_rag.pipeline.request_budget import RequestPriority
    from sec_rag.pipeline.runtime import build_company_directory

    class RecordingHttp:
        def __init__(self):
            self.calls = []

        async def get_json(self, url, *, priority):
            self.calls.append((url, priority))
            return {"0": {"cik_str": 1234567, "ticker": "ACMH", "title": "Acme Harbor Inc."}}

    http = RecordingHttp()
    ticker_url = "https://example.test/company_tickers.json"
    directory = build_company_directory(
        CompanyDirectoryConfig(25, 16384, 86400, 20), http, ticker_url)

    async def lookups():
        return [await directory.search("acme"), await directory.search("harbor")]

    first, second = asyncio.run(lookups())

    assert http.calls == [(ticker_url, RequestPriority.FOREGROUND)]
    assert [row["cik"] for row in first["matches"]] == ["0001234567"]
    assert [row["cik"] for row in second["matches"]] == ["0001234567"]


# The SEC access of the facts refresh: the SEC client and the database, nothing else.
SEC_ACCESS_ENVIRONMENT = {
    "SEC_USER_AGENT": "Test Runner test@example.com",
    "DATABASE_URL": "postgresql+psycopg://user:password@127.0.0.1:1/sec_rag",
}
NOT_READ_BY_SEC_ACCESS = ("OPENAI_API_KEY", "VOYAGE_API_KEY", "QDRANT_URL")


@pytest.fixture
def sec_access_environment(monkeypatch):
    """Only what SEC access reads: no provider key and no Qdrant URL."""
    from sec_rag.config import get_settings

    for name in NOT_READ_BY_SEC_ACCESS:
        monkeypatch.delenv(name, raising=False)
    for name, value in SEC_ACCESS_ENVIRONMENT.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_sec_access_starts_without_provider_keys_or_a_vector_store(
        tmp_path, sec_access_environment):
    import asyncio

    from sec_rag.pipeline.runtime import create_sec_access
    from sec_rag.pipeline.service_runtime import close_runtime_resources

    access = create_sec_access(_write_config(tmp_path))
    try:
        assert access.database_url == SEC_ACCESS_ENVIRONMENT["DATABASE_URL"]
        assert access.http in access.resources
    finally:
        asyncio.run(close_runtime_resources(access.resources))


@pytest.mark.parametrize("missing", sorted(SEC_ACCESS_ENVIRONMENT))
def test_sec_access_requires_the_database_url_and_the_sec_contact(
        tmp_path, sec_access_environment, monkeypatch, missing):
    from sec_rag.pipeline.runtime import create_sec_access

    monkeypatch.delenv(missing)

    with pytest.raises(ConfigurationError):
        create_sec_access(_write_config(tmp_path))


@pytest.mark.parametrize("mutate", [
    _unknown_top_level,
    _unknown_in_section("pipeline"),
    lambda config: config["pipeline"].update(sec_total_rate=7.5),
    lambda config: config["catalog"].pop("http_timeout_seconds"),
], ids=["unknown-top-level", "unknown-pipeline-key", "rate-not-integer", "timeout-missing"])
def test_sec_access_rejects_an_invalid_configuration(
        tmp_path, sec_access_environment, mutate):
    from sec_rag.pipeline.runtime import create_sec_access

    with pytest.raises(ConfigurationError):
        create_sec_access(_write_config(tmp_path, mutate))


def test_sec_access_requires_the_configuration_path(sec_access_environment):
    from sec_rag.pipeline.runtime import create_sec_access

    with pytest.raises(ConfigurationError):
        create_sec_access(None)


# --- retrieval parameters ---


def test_production_retrieval_values_are_the_ones_the_service_ran_with_before_they_were_configurable(
        tmp_path, service_environment):
    application = create_application(_write_config(tmp_path))

    assert application.retrieval.func.__name__ == "search_evidence"
    assert application.retrieval.keywords == {
        "candidate_pool": 10, "passage_limit": 10, "lexical": False}
    assert (application.embedder.provider, application.embedder.model,
            application.embedder.dimensions) == ("openai", "text-embedding-3-small", 1536)
    assert application.reranker is not None
    chunker = application.pipeline.chunker
    assert chunker.index_parameters["max_characters"] == 1200
    assert (chunker.index_parameters["overlap_characters"], chunker.index_parameters["boundary"]) == (
        0, "fixed")


def _retrieval_key(path, value=...):
    """Set (or, without a value, remove) one value of the ``retrieval`` section by key path."""
    def mutate(config):
        target = config["retrieval"]
        for key in path[:-1]:
            target = target[key]
        if value is ...:
            del target[path[-1]]
        else:
            target[path[-1]] = value
    return mutate


@pytest.mark.parametrize(("mutate", "named"), [
    (lambda config: config.pop("retrieval"), "retrieval"),
    *((_retrieval_key([key]), f"retrieval.{key}")
      for key in ("chunking", "embedding", "candidate_pool", "passage_limit", "lexical", "rerank")),
    *((_retrieval_key(["chunking", key]), f"retrieval.chunking.{key}")
      for key in ("overlap_characters", "boundary", "boundary_window_characters")),
    (_retrieval_key(["chunking", "boundary"], "paragraph"), "retrieval.chunking.boundary"),
    (_retrieval_key(["chunking", "overlap_characters"], 1200), "retrieval.chunking.overlap_characters"),
    (_retrieval_key(["chunking", "boundary_window_characters"], 2000),
     "retrieval.chunking.boundary_window_characters"),
    *((_retrieval_key(["embedding", key]), f"retrieval.embedding.{key}")
      for key in ("provider", "model", "dimensions", "endpoint", "output_dimension_supported")),
    (_retrieval_key(["unread"], 1), "retrieval.unread"),
    (_retrieval_key(["embedding", "unread"], 1), "retrieval.embedding.unread"),
    (_retrieval_key(["candidate_pool"], 9), "retrieval.candidate_pool"),
    (_retrieval_key(["candidate_pool"], "10"), "retrieval.candidate_pool"),
    (_retrieval_key(["passage_limit"], 0), "retrieval.passage_limit"),
    (_retrieval_key(["passage_limit"], True), "retrieval.passage_limit"),
    (_retrieval_key(["lexical"], "no"), "retrieval.lexical"),
    (_retrieval_key(["rerank"], 1), "retrieval.rerank"),
    (_retrieval_key(["embedding", "provider"], "cohere"), "retrieval.embedding.provider"),
    (_retrieval_key(["embedding", "model"], " "), "retrieval.embedding.model"),
    (_retrieval_key(["embedding", "dimensions"], 0), "retrieval.embedding.dimensions"),
    (_retrieval_key(["embedding", "dimensions"], 1536.0), "retrieval.embedding.dimensions"),
    (_retrieval_key(["embedding", "endpoint"], "https://x.example"), "retrieval.embedding.endpoint"),
    (_retrieval_key(["embedding", "output_dimension_supported"], True),
     "retrieval.embedding.output_dimension_supported"),
], ids=lambda value: value if isinstance(value, str) else "")
def test_a_missing_or_invalid_retrieval_key_is_a_configuration_error_naming_it(
        tmp_path, service_environment, mutate, named):
    with pytest.raises(ConfigurationError) as error:
        create_application(_write_config(tmp_path, mutate))

    assert named in str(error.value)


def _voyage(supported=True, model="voyage-3.5"):
    def voyage(config):
        config["retrieval"]["embedding"] = {
            "provider": "voyage", "model": model, "dimensions": 1024,
            "endpoint": "https://api.voyageai.com/v1/embeddings",
            "output_dimension_supported": supported}
    return voyage


@pytest.mark.parametrize("supported", [True, False])
def test_voyage_model_capability_for_the_dimension_option_comes_from_the_configuration(
        tmp_path, service_environment, supported):
    application = create_application(_write_config(tmp_path, _voyage(supported)))

    assert application.embedder._output_dimension_supported is supported


@pytest.mark.parametrize("value", [None, "yes", 1])
def test_voyage_needs_a_boolean_dimension_option_capability(tmp_path, service_environment, value):
    with pytest.raises(ConfigurationError, match=r"retrieval\.embedding\.output_dimension_supported"):
        create_application(_write_config(tmp_path, _voyage(value)))


def test_voyage_embeddings_are_composed_from_the_configuration_and_need_an_endpoint(tmp_path, service_environment, monkeypatch):
    voyage = _voyage()

    application = create_application(_write_config(tmp_path, voyage))
    assert (application.embedder.provider, application.embedder.model,
            application.embedder.dimensions) == ("voyage", "voyage-3.5", 1024)

    def without_endpoint(config):
        voyage(config)
        config["retrieval"]["embedding"]["endpoint"] = None

    with pytest.raises(ConfigurationError, match=r"retrieval\.embedding\.endpoint"):
        create_application(_write_config(tmp_path / "second", without_endpoint))


def test_without_a_reranker_the_service_composes_none_and_needs_no_voyage_key(
        tmp_path, service_environment, monkeypatch):
    monkeypatch.delenv("VOYAGE_API_KEY")

    application = create_application(
        _write_config(tmp_path, _retrieval_key(["rerank"], False)))

    assert application.reranker is None


def test_a_reranked_service_needs_the_voyage_key(tmp_path, service_environment, monkeypatch):
    monkeypatch.delenv("VOYAGE_API_KEY")
    with pytest.raises(ConfigurationError):
        create_application(_write_config(tmp_path))


def test_the_command_line_exits_3_for_an_invalid_retrieval_key(tmp_path, service_environment, monkeypatch):
    monkeypatch.setenv("SEC_RAG_CONFIG", _write_config(tmp_path, _retrieval_key(["candidate_pool"], 1)))
    output = io.StringIO()

    code = cli_main(
        ["facts", "search", "--output", "json", "--request-json", "-"],
        stdin=io.StringIO('{"company":"X","period":"FY2025","concept":"Revenues"}'),
        stdout=output,
    )

    assert code == 3
    assert json.loads(output.getvalue())["error_class"] == "configuration_error"


def test_a_configuration_of_the_previous_schema_version_is_refused(tmp_path, service_environment):
    def previous(config):
        config["schema_version"] = 1
        del config["retrieval"]

    with pytest.raises(ConfigurationError):
        create_application(_write_config(tmp_path, previous))


def test_the_http_service_exits_3_at_start_up_naming_the_invalid_retrieval_key(
        tmp_path, service_environment, monkeypatch, capsys):
    from sec_rag.pipeline.http_service import main

    monkeypatch.setenv("SEC_RAG_CONFIG", _write_config(tmp_path, _retrieval_key(["lexical"], "yes")))

    assert main() == 3
    assert capsys.readouterr().err == "sec-rag-http: configuration_error: retrieval.lexical must be true or false\n"
