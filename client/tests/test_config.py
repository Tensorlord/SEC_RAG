"""Client configuration and token file: one change to a valid file per case."""

from __future__ import annotations

import json
import os
import stat

import pytest
from conftest import TOKEN, home_environ, run_cli

from sec_rag_client.config import (
    ConfigurationError,
    Endpoint,
    RelativeOverrideError,
    default_config_path,
    is_token,
    load_config,
    parse_base_url,
    read_token,
    resolve_config_path,
    save_config,
    save_token,
)

SETUP_TEXT = "no client configuration found; run `sec-rag setup` to create it"
BASE_URL = "https://rag.example.test"


def test_valid_configuration_loads(setup, service):
    config = load_config(setup.environ)

    assert config.endpoint.scheme == "http"
    assert config.endpoint.host == "127.0.0.1"
    assert config.endpoint.port == service.port
    assert config.endpoint.path_prefix == ""
    assert config.token_file == setup.token_file
    assert config.request_timeout_seconds == 5.0


def test_https_url_defaults_to_port_443(setup):
    setup.rewrite(base_url="https://rag.example.test")

    endpoint = load_config(setup.environ).endpoint

    assert (endpoint.scheme, endpoint.host, endpoint.port) == ("https", "rag.example.test", 443)


def assert_configuration_error(setup, service):
    result = run_cli(setup.environ)

    assert result.code == 3
    assert result.envelope["status"] == "configuration_error"
    assert result.envelope["error_class"] == "configuration_error"
    assert result.envelope["version"] == 1
    assert result.stderr == ""
    assert service.requests == []
    return result


def write_default(home, document):
    """Write `document` at the default location under `home` and return the path."""
    path = home / ".config" / "sec-rag" / "client.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_default_location_is_client_json_under_the_dot_config_of_the_home(isolated_home):
    assert default_config_path(home_environ(isolated_home)) == (
        isolated_home / ".config" / "sec-rag" / "client.json"
    )


def test_variable_with_an_absolute_path_wins_over_the_default_file(setup, isolated_home):
    write_default(isolated_home, {**setup.config, "request_timeout_seconds": 99})
    environ = {**home_environ(isolated_home), **setup.environ}

    assert load_config(environ).request_timeout_seconds == 5.0


@pytest.mark.parametrize("set_empty", [True, False], ids=["empty", "unset"])
def test_empty_or_unset_variable_uses_the_default_file(setup, isolated_home, set_empty):
    write_default(isolated_home, {**setup.config, "request_timeout_seconds": 7})
    environ = home_environ(isolated_home)
    if set_empty:
        environ["SEC_RAG_CLIENT_CONFIG"] = ""

    config = load_config(environ)

    assert config.request_timeout_seconds == 7.0
    assert config.token_file == setup.token_file


def test_default_file_is_found_through_the_home_of_the_process(setup, isolated_home):
    write_default(isolated_home, setup.config)

    assert load_config({}).token_file == setup.token_file


def test_relative_variable_is_an_error_even_when_the_default_file_exists(
    setup, service, isolated_home, monkeypatch
):
    write_default(isolated_home, setup.config)
    monkeypatch.chdir(setup.directory)
    setup.environ["SEC_RAG_CLIENT_CONFIG"] = setup.config_file.name
    setup.environ.update(home_environ(isolated_home))

    result = assert_configuration_error(setup, service)

    assert result.envelope["body"]["message"] == "SEC_RAG_CLIENT_CONFIG must be an absolute path"


def test_variable_naming_a_missing_file_never_falls_back_to_the_default(
    setup, service, isolated_home
):
    write_default(isolated_home, setup.config)
    setup.environ.update(home_environ(isolated_home))
    setup.config_file.unlink()

    result = assert_configuration_error(setup, service)

    assert result.envelope["body"]["message"] == "configuration file is unreadable or not JSON"


@pytest.mark.parametrize("variable", [None, ""], ids=["unset", "empty"])
def test_no_override_and_no_default_file_says_to_run_setup(setup, service, isolated_home, variable):
    setup.environ.clear()
    setup.environ.update(home_environ(isolated_home))
    if variable is not None:
        setup.environ["SEC_RAG_CLIENT_CONFIG"] = variable

    result = assert_configuration_error(setup, service)

    assert result.envelope["body"]["message"] == SETUP_TEXT
    with pytest.raises(ConfigurationError) as raised:
        load_config(setup.environ)
    assert str(raised.value) == SETUP_TEXT


def test_a_default_file_that_exists_but_is_broken_is_not_the_setup_message(
    setup, service, isolated_home
):
    write_default(isolated_home, setup.config).write_text("{", encoding="utf-8")
    setup.environ.clear()
    setup.environ.update(home_environ(isolated_home))

    result = assert_configuration_error(setup, service)

    assert result.envelope["body"]["message"] == "configuration file is unreadable or not JSON"


def test_a_relative_home_is_a_configuration_error_without_its_value():
    environ = {"HOME": "relative/secret-dir", "USERPROFILE": "relative/secret-dir"}

    with pytest.raises(ConfigurationError) as raised:
        load_config(environ)

    assert "secret-dir" not in str(raised.value)


def test_relative_config_path_is_configuration_error(setup, service, monkeypatch):
    monkeypatch.chdir(setup.directory)
    setup.environ["SEC_RAG_CLIENT_CONFIG"] = setup.config_file.name

    assert_configuration_error(setup, service)


def test_missing_config_file_is_configuration_error(setup, service):
    setup.config_file.unlink()

    assert_configuration_error(setup, service)


@pytest.mark.parametrize("text", ["", "{", "[]", '"x"', "null", "1"])
def test_config_file_that_is_not_one_json_object_is_configuration_error(setup, service, text):
    setup.config_file.write_text(text, encoding="utf-8")

    assert_configuration_error(setup, service)


@pytest.mark.parametrize("key", ["version", "base_url", "token_file", "request_timeout_seconds"])
def test_missing_key_is_configuration_error(setup, service, key):
    setup.rewrite(**{key: None})

    assert_configuration_error(setup, service)


@pytest.mark.parametrize("key", ["verify_tls", "insecure", "proxy", "token", "retries", "extra"])
def test_unknown_key_is_configuration_error(setup, service, key):
    setup.rewrite(**{key: True})

    assert_configuration_error(setup, service)


@pytest.mark.parametrize("version", [0, 2, "1", True, 1.5, None])
def test_wrong_version_is_configuration_error(setup, service, version):
    document = {**setup.config, "version": version}
    setup.config_file.write_text(json.dumps(document), encoding="utf-8")

    assert_configuration_error(setup, service)


@pytest.mark.parametrize(
    "base_url",
    [
        "http://rag.example.test",  # plain HTTP is for loopback only
        "http://127.0.0.1.example.test:80",
        "http://10.0.0.5:8080",
        "http://0.0.0.0:8080",
        "ftp://127.0.0.1",
        "rag.example.test",
        "https://",
        "https://user:pw@rag.example.test",
        "https://rag.example.test?x=1",
        "https://rag.example.test#frag",
        "https://rag.example.test:notaport",
        7,
        None,
        "",
    ],
)
def test_invalid_base_url_is_configuration_error(setup, service, base_url):
    document = {**setup.config, "base_url": base_url}
    setup.config_file.write_text(json.dumps(document), encoding="utf-8")

    assert_configuration_error(setup, service)


@pytest.mark.parametrize(
    "base_url",
    ["http://127.0.0.1:8080", "http://localhost:8080", "http://[::1]:8080", "http://127.5.5.5"],
)
def test_loopback_hosts_may_use_plain_http(setup, base_url):
    setup.rewrite(base_url=base_url)

    assert load_config(setup.environ).endpoint.scheme == "http"


@pytest.mark.parametrize("token_file", ["token", 5, None, ["x"]])
def test_token_file_must_be_an_absolute_path_string(setup, service, token_file):
    document = {**setup.config, "token_file": token_file}
    setup.config_file.write_text(json.dumps(document), encoding="utf-8")

    assert_configuration_error(setup, service)


@pytest.mark.parametrize("timeout", [0, -1, "5", True, None, [], 1e999])
def test_invalid_timeout_is_configuration_error(setup, service, timeout):
    setup.config_file.write_text(
        json.dumps({**setup.config, "request_timeout_seconds": timeout}).replace(
            "Infinity", "1e999"
        ),
        encoding="utf-8",
    )

    assert_configuration_error(setup, service)


def test_fractional_timeout_is_accepted(setup):
    setup.rewrite(request_timeout_seconds=0.25)

    assert load_config(setup.environ).request_timeout_seconds == 0.25


def test_missing_token_file_is_configuration_error(setup, service):
    setup.token_file.unlink()

    assert_configuration_error(setup, service)


def test_unreadable_token_file_is_configuration_error(setup, service):
    # A directory cannot be read as a file on any platform.
    setup.token_file.unlink()
    setup.token_file.mkdir()

    assert_configuration_error(setup, service)


@pytest.mark.parametrize(
    "content",
    [
        "",
        "\n",
        "two\nlines\n",
        "two\nlines",
        "with space\n",
        " leading\n",
        "trailing \n",
        "tab\ttoken\n",
        'quo"te\n',
        "back\\slash\n",
        "café\n",
        "token\n\n",
        pytest.param("a" * 70000, id="over-size-limit"),
    ],
)
def test_token_file_must_hold_exactly_one_token_line(setup, service, content):
    setup.token_file.write_text(content, encoding="utf-8", newline="")

    result = assert_configuration_error(setup, service)
    assert "token file" in result.envelope["body"]["message"]


@pytest.mark.parametrize("content", [TOKEN, TOKEN + "\n", TOKEN + "\r\n"])
def test_token_file_accepts_one_line_with_or_without_newline(tmp_path, content):
    path = tmp_path / "token"
    path.write_bytes(content.encode("utf-8"))

    assert read_token(path) == TOKEN


def test_token_file_with_a_byte_order_mark_is_accepted(tmp_path):
    path = tmp_path / "token"
    path.write_bytes(b"\xef\xbb\xbf" + TOKEN.encode() + b"\r\n")

    assert read_token(path) == TOKEN


def test_configuration_errors_never_contain_a_value_from_the_files(setup, service):
    secret_looking = "SECRET-VALUE-9f8e7d"
    setup.rewrite(unknown_key=secret_looking, base_url=secret_looking, token_file=secret_looking)

    result = run_cli(setup.environ)

    assert result.code == 3
    assert secret_looking not in result.stdout + result.stderr
    with pytest.raises(ConfigurationError) as raised:
        load_config(setup.environ)
    assert secret_looking not in str(raised.value)


def test_token_file_content_is_never_in_the_error_message(setup, service):
    setup.token_file.write_text(TOKEN + " extra\n", encoding="utf-8")

    result = assert_configuration_error(setup, service)

    assert TOKEN not in result.stdout + result.stderr


# Writers: save_config and save_token (content, protection, atomic replacement).


def test_saved_configuration_has_exactly_the_four_keys_and_loads(tmp_path):
    path = tmp_path / "client.json"
    token_file = tmp_path / "token"
    save_token(token_file, TOKEN)

    save_config(path, base_url=BASE_URL, token_file=token_file, request_timeout_seconds=30)

    assert json.loads(path.read_text(encoding="utf-8")) == {
        "version": 1,
        "base_url": BASE_URL,
        "token_file": str(token_file),
        "request_timeout_seconds": 30,
    }
    config = load_config({"SEC_RAG_CLIENT_CONFIG": str(path)})
    assert (config.endpoint.host, config.token_file, config.request_timeout_seconds) == (
        "rag.example.test",
        token_file,
        30.0,
    )


def test_saved_token_file_path_is_absolute_even_when_given_relative(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "client.json"

    save_config(path, base_url=BASE_URL, token_file="token", request_timeout_seconds=5)

    written = json.loads(path.read_text(encoding="utf-8"))["token_file"]
    assert written == os.path.abspath(tmp_path / "token")
    assert os.path.isabs(written)


@pytest.mark.parametrize(
    "changes",
    [
        {"base_url": "http://rag.example.test"},
        {"base_url": "https://user:pw@rag.example.test"},
        {"base_url": 7},
        {"request_timeout_seconds": 0},
        {"request_timeout_seconds": True},
        {"request_timeout_seconds": float("inf")},
    ],
)
def test_save_config_refuses_values_that_would_not_load_and_writes_nothing(tmp_path, changes):
    arguments = {
        "base_url": BASE_URL,
        "token_file": tmp_path / "token",
        "request_timeout_seconds": 5,
        **changes,
    }

    with pytest.raises(ConfigurationError):
        save_config(tmp_path / "client.json", **arguments)

    assert list(tmp_path.iterdir()) == []


def test_save_config_refuses_a_relative_configuration_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ConfigurationError):
        save_config(
            "client.json", base_url=BASE_URL, token_file=tmp_path / "t", request_timeout_seconds=5
        )

    assert list(tmp_path.iterdir()) == []


def test_relative_token_file_in_a_written_file_stays_an_error_on_load(tmp_path):
    path = tmp_path / "client.json"
    save_config(path, base_url=BASE_URL, token_file=tmp_path / "token", request_timeout_seconds=5)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["token_file"] = "token"
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ConfigurationError):
        load_config({"SEC_RAG_CLIENT_CONFIG": str(path)})


def test_missing_directories_are_created(tmp_path):
    path = tmp_path / "a" / "b" / "client.json"
    token_file = tmp_path / "a" / "b" / "token"

    save_token(token_file, TOKEN)
    save_config(path, base_url=BASE_URL, token_file=token_file, request_timeout_seconds=5)

    assert load_config({"SEC_RAG_CLIENT_CONFIG": str(path)}).token_file == token_file


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_created_directories_are_0700_under_a_permissive_umask(tmp_path):
    old = os.umask(0)
    try:
        save_token(tmp_path / "a" / "b" / "token", TOKEN)
    finally:
        os.umask(old)

    assert stat.S_IMODE((tmp_path / "a").stat().st_mode) == 0o700
    assert stat.S_IMODE((tmp_path / "a" / "b").stat().st_mode) == 0o700


def test_saved_token_is_one_line_with_lf_and_no_byte_order_mark(tmp_path):
    path = tmp_path / "token"

    save_token(path, TOKEN)

    assert path.read_bytes() == TOKEN.encode("ascii") + b"\n"
    assert read_token(path) == TOKEN


def test_saving_a_token_again_replaces_it(tmp_path):
    path = tmp_path / "token"
    save_token(path, TOKEN)

    save_token(path, "second-token")

    assert read_token(path) == "second-token"
    assert [p.name for p in tmp_path.iterdir()] == ["token"]


@pytest.mark.parametrize(
    "value",
    [
        "",
        "SECRET-9f8e 7d",
        "SECRET-9f8e\n7d",
        "SECRET-9f8e\tx",
        'SECRET-9f8e"x',
        "SECRET-9f8e-café",
        " SECRET-9f8e",
        "SECRET-9f8e" + "x" * 70000,
    ],
    ids=["empty", "space", "newline", "tab", "quote", "non-ascii", "leading-space", "too-long"],
)
def test_save_token_rejects_a_value_outside_the_token_grammar_without_echoing_it(tmp_path, value):
    with pytest.raises(ConfigurationError) as raised:
        save_token(tmp_path / "token", value)

    assert "SECRET-9f8e" not in str(raised.value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_token_file_is_created_with_mode_0600_under_umask_0(tmp_path):
    path = tmp_path / "token"
    old = os.umask(0)
    try:
        save_token(path, TOKEN)
    finally:
        os.umask(old)

    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_token_is_never_in_a_file_wider_than_0600_before_the_rename(tmp_path, monkeypatch):
    seen = []
    real_replace = os.replace

    def spy(source, destination):
        seen.append(stat.S_IMODE(os.stat(source).st_mode))
        real_replace(source, destination)

    monkeypatch.setattr(os, "replace", spy)
    old = os.umask(0)
    try:
        save_token(tmp_path / "token", TOKEN)
    finally:
        os.umask(old)

    assert seen == [0o600]


@pytest.mark.parametrize("writer", ["token", "config"])
def test_a_failed_replace_leaves_the_old_file_and_no_temporary_file(tmp_path, monkeypatch, writer):
    token_file = tmp_path / "token"
    config_file = tmp_path / "client.json"
    save_token(token_file, TOKEN)
    save_config(config_file, base_url=BASE_URL, token_file=token_file, request_timeout_seconds=5)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    def failing(source, destination):
        raise OSError("replace refused")

    monkeypatch.setattr(os, "replace", failing)
    with pytest.raises(OSError, match="replace refused"):
        if writer == "token":
            save_token(token_file, "new-token")
        else:
            save_config(
                config_file,
                base_url="https://other.example.test",
                token_file=token_file,
                request_timeout_seconds=9,
            )

    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_a_failed_write_leaves_no_temporary_file(tmp_path, monkeypatch):
    def failing(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(os, "fsync", failing)

    with pytest.raises(OSError, match="disk full"):
        save_token(tmp_path / "token", TOKEN)

    assert list(tmp_path.iterdir()) == []


# --- the public validators and the path rule ------------------------------------------------


@pytest.mark.parametrize(
    ("value", "endpoint"),
    [
        ("https://rag.example.test", Endpoint("https", "rag.example.test", 443, "")),
        ("https://rag.example.test:8443/api/", Endpoint("https", "rag.example.test", 8443, "/api")),
        ("http://127.0.0.1:8080", Endpoint("http", "127.0.0.1", 8080, "")),
        ("http://localhost", Endpoint("http", "localhost", 80, "")),
        ("http://[::1]:8080/x", Endpoint("http", "::1", 8080, "/x")),
    ],
)
def test_parse_base_url_returns_the_endpoint(value, endpoint):
    assert parse_base_url(value) == endpoint


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("http://rag.example.test", "configuration key 'base_url' must use https"),
        ("http://10.0.0.5:8080", "configuration key 'base_url' must use https"),
        ("ftp://127.0.0.1", "configuration key 'base_url' is not a valid service URL"),
        ("rag.example.test", "configuration key 'base_url' is not a valid service URL"),
        (
            "https://user:pw@rag.example.test",
            "configuration key 'base_url' is not a valid service URL",
        ),
        ("https://rag.example.test?x=1", "configuration key 'base_url' is not a valid service URL"),
        (
            "https://rag.example.test:notaport",
            "configuration key 'base_url' is not a valid service URL",
        ),
        (7, "configuration key 'base_url' is not a valid service URL"),
        (None, "configuration key 'base_url' is not a valid service URL"),
    ],
)
def test_parse_base_url_rejects_with_the_configuration_message(value, message):
    with pytest.raises(ConfigurationError) as raised:
        parse_base_url(value)

    assert str(raised.value) == message


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (TOKEN, True),
        ("aZ09._~+/=-", True),
        ("", False),
        ("with space", False),
        ("two\nlines", False),
        ("trailing\n", False),
        ("café", False),
        ('quo"te', False),
        (None, False),
        (b"bytes", False),
    ],
)
def test_is_token_is_the_rfc_6750_grammar_without_a_length_limit(value, expected):
    assert is_token(value) is expected


def test_is_token_has_no_length_limit_of_its_own():
    assert is_token("a" * 100_000)


def test_the_path_rule_for_an_absolute_override(tmp_path):
    path = tmp_path / "other.json"

    resolved = resolve_config_path({"SEC_RAG_CLIENT_CONFIG": str(path)})

    assert (resolved.path, resolved.overridden) == (path, True)


@pytest.mark.parametrize(
    "environ_extra", [{}, {"SEC_RAG_CLIENT_CONFIG": ""}], ids=["unset", "empty"]
)
def test_the_path_rule_for_an_unset_or_empty_override_is_the_default(isolated_home, environ_extra):
    environ = {**home_environ(isolated_home), **environ_extra}

    resolved = resolve_config_path(environ)

    assert resolved.path == isolated_home / ".config" / "sec-rag" / "client.json"
    assert resolved.overridden is False


def test_the_path_rule_for_a_relative_override_is_an_error_even_with_a_usable_home(isolated_home):
    environ = {**home_environ(isolated_home), "SEC_RAG_CLIENT_CONFIG": "relative.json"}

    with pytest.raises(RelativeOverrideError) as raised:
        resolve_config_path(environ)

    assert str(raised.value) == "SEC_RAG_CLIENT_CONFIG must be an absolute path"
    assert isinstance(raised.value, ConfigurationError)


def test_the_path_rule_with_no_override_and_no_usable_home_is_a_plain_configuration_error():
    with pytest.raises(ConfigurationError) as raised:
        resolve_config_path({"HOME": "relative-home", "USERPROFILE": "relative-home"})

    assert not isinstance(raised.value, RelativeOverrideError)
