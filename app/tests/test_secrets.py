import json
import logging
import os
import shutil
import stat
import subprocess
import traceback

import pytest

from sec_rag.errors import ConfigurationError
from sec_rag.secrets import (
    BitwardenCliStore,
    main,
    resolve_required_secrets,
    write_environment_file,
    write_environment_files,
)


def config_file(tmp_path):
    path = tmp_path / "secrets.json"
    path.write_text(json.dumps({
        "schema_version": 2,
        "source": "environment",
        "bitwarden_project_id": "project-id",
        "bitwarden_access_token_file": "",
        "required_secrets": ["OPENAI_API_KEY", "VOYAGE_API_KEY", "DATABASE_URL"],
    }), encoding="utf-8")
    return path


def test_loader_writes_only_required_values_with_private_mode_and_no_secret_logs(
        tmp_path, caplog, monkeypatch):
    config = config_file(tmp_path)
    output = tmp_path / "runtime" / "secrets.env"
    secret = 'token with spaces "quoted" \\ value'
    modes = []
    real_chmod = os.chmod

    def record_mode(path, mode):
        modes.append(mode)
        real_chmod(path, mode)

    monkeypatch.setattr(os, "chmod", record_mode)

    class FakeStore:
        def get_secrets(self, project_id, required_names=None):
            assert project_id == "project-id"
            return {"OPENAI_API_KEY": secret, "VOYAGE_API_KEY": "voyage-test",
                    "DATABASE_URL": "postgresql://user:pw@db/name",
                    "UNUSED": "must not be written"}

    with caplog.at_level(logging.INFO):
        write_environment_file(config, output, FakeStore())

    if os.name == "posix":
        assert modes == [0o600]
        assert stat.S_IMODE(output.stat().st_mode) == 0o600
    else:
        assert modes == []
    assert output.read_text(encoding="utf-8") == (
        'OPENAI_API_KEY="token with spaces \\\"quoted\\\" \\\\ value"\n'
        'VOYAGE_API_KEY="voyage-test"\n'
        'DATABASE_URL="postgresql://user:pw@db/name"\n'
    )
    assert "must not be written" not in output.read_text(encoding="utf-8")
    assert secret not in caplog.text
    assert "postgresql://user:pw@db/name" not in caplog.text


def test_missing_secret_from_store_fails_without_overwriting_output(tmp_path):
    config = config_file(tmp_path)
    output = tmp_path / "secrets.env"
    output.write_text("previous", encoding="utf-8")

    class FakeStore:
        def get_secrets(self, project_id):
            return {"OPENAI_API_KEY": "value"}

    with pytest.raises(ConfigurationError, match="Required secrets"):
        write_environment_file(config, output, FakeStore())
    assert output.read_text(encoding="utf-8") == "previous"


def test_bitwarden_cli_adapter_keeps_token_out_of_arguments(tmp_path, monkeypatch):
    import sec_rag.secrets as secrets

    token_file = tmp_path / "access-token"
    token_file.write_text("machine-account-token", encoding="utf-8")
    observed = {}

    def fake_run(command, **kwargs):
        observed["command"] = command
        observed["env"] = kwargs["env"]
        return type("Completed", (), {"stdout": '[{"key":"OPENAI_API_KEY","value":"secret"}]'})()

    monkeypatch.setattr(secrets.subprocess, "run", fake_run)
    result = BitwardenCliStore(token_file).get_secrets("project-id", ["OPENAI_API_KEY"])
    assert result == {"OPENAI_API_KEY": "secret"}
    assert observed["command"] == ["bws", "secret", "list", "project-id", "--output", "json"]
    assert "machine-account-token" not in observed["command"]
    assert observed["env"]["BWS_ACCESS_TOKEN"] == "machine-account-token"
    assert observed["env"] is not os.environ


def test_bitwarden_source_fetches_only_required_names_and_keeps_values_in_process(
        tmp_path, monkeypatch):
    config = json.loads(config_file(tmp_path).read_text(encoding="utf-8"))
    config.update(source="bitwarden", bitwarden_access_token_file=str(
        tmp_path / "directory with spaces" / "machine-token"))
    config_path = tmp_path / "secrets.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    token_path = tmp_path / "directory with spaces" / "machine-token"
    token_path.parent.mkdir()
    token_path.write_text("fake-token", encoding="utf-8")
    if os.name == "nt":
        assert "\\" in str(token_path)
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return type("Completed", (), {"stdout": json.dumps([
            {"key": "OPENAI_API_KEY", "value": "fake-openai"},
            {"key": "VOYAGE_API_KEY", "value": "fake-voyage"},
            {"key": "DATABASE_URL", "value": "fake-database"},
            {"key": "UNUSED", "value": "not-selected"},
        ])})()

    monkeypatch.setattr("sec_rag.secrets.subprocess.run", fake_run)
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-openai")
    monkeypatch.setenv("DATABASE_URL", "ambient-database")
    original = dict(os.environ)
    selected = resolve_required_secrets(config_path, environ={}, store=None)
    assert selected == {"OPENAI_API_KEY": "fake-openai", "VOYAGE_API_KEY": "fake-voyage",
                        "DATABASE_URL": "fake-database"}
    assert os.environ.get("BWS_ACCESS_TOKEN") == original.get("BWS_ACCESS_TOKEN")
    command, kwargs = calls[0]
    assert command == ["bws", "secret", "list", "project-id", "--output", "json"]
    assert "shell" not in kwargs  # subprocess.run defaults to shell=False.
    assert kwargs["env"]["BWS_ACCESS_TOKEN"] == "fake-token"
    assert "OPENAI_API_KEY" not in kwargs["env"]
    assert "VOYAGE_API_KEY" not in kwargs["env"]
    assert "DATABASE_URL" not in kwargs["env"]
    assert "fake-token" not in command


@pytest.mark.parametrize("failure", ["missing_project_id", "missing_token_file",
                                      "unreadable_token", "empty_token", "bws_missing",
                                      "network", "missing_secret"])
def test_bitwarden_failures_are_generic_configuration_errors(tmp_path, monkeypatch, failure):
    config = json.loads(config_file(tmp_path).read_text(encoding="utf-8"))
    token_path = tmp_path / "token file"
    config.update(source="bitwarden", bitwarden_access_token_file=str(token_path))
    if failure == "missing_project_id":
        config["bitwarden_project_id"] = ""
    config_path = tmp_path / "secrets.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    if failure == "unreadable_token":
        token_path.mkdir()
    elif failure != "missing_token_file":
        token_path.write_text("" if failure == "empty_token" else "private-token", encoding="utf-8")

    def fake_run(*args, **kwargs):
        if failure == "bws_missing":
            raise FileNotFoundError("private-token")
        if failure == "network":
            raise subprocess.CalledProcessError(1, "bws", stderr="private-token")
        values = [{"key": "OPENAI_API_KEY", "value": "fake-secret"}]
        if failure != "missing_secret":
            values.extend([{"key": "VOYAGE_API_KEY", "value": "fake-voyage"},
                           {"key": "DATABASE_URL", "value": "fake-url"}])
        return type("Completed", (), {"stdout": json.dumps(values)})()

    monkeypatch.setattr("sec_rag.secrets.subprocess.run", fake_run)
    with pytest.raises(ConfigurationError) as error:
        resolve_required_secrets(config_path, environ={})
    assert "private-token" not in str(error.value)
    assert "fake-secret" not in str(error.value)
    rendered = "".join(traceback.format_exception(error.value))
    assert "private-token" not in rendered
    assert "fake-secret" not in rendered


def test_environment_source_does_not_fall_back_to_bitwarden(tmp_path, monkeypatch):
    config = config_file(tmp_path)
    monkeypatch.setattr("sec_rag.secrets.subprocess.run",
                        lambda *args, **kwargs: pytest.fail("Bitwarden must not be called"))
    with pytest.raises(ConfigurationError):
        resolve_required_secrets(config, environ={"OPENAI_API_KEY": "in-env"})


def test_environment_file_writer_keeps_atomic_private_file_behavior(tmp_path):
    config = config_file(tmp_path)

    class FakeStore:
        def get_secrets(self, project_id, required_names=None):
            assert required_names == ["OPENAI_API_KEY", "VOYAGE_API_KEY", "DATABASE_URL"]
            return {"OPENAI_API_KEY": "key", "VOYAGE_API_KEY": "voyage", "DATABASE_URL": "url"}

    output = tmp_path / "out.env"
    write_environment_file(config, output, FakeStore())
    assert output.exists()


@pytest.mark.parametrize(("failure", "reason"), [
    ("config_invalid", "config_invalid"),
    ("token_unreadable", "token_unreadable"),
    ("bitwarden_unavailable", "bitwarden_unavailable"),
    ("secret_missing_or_invalid", "secret_missing_or_invalid"),
    ("output_unwritable", "output_unwritable"),
])
def test_oneshot_reports_reason_without_disclosing_values_or_paths(
        tmp_path, monkeypatch, capsys, failure, reason):
    import sec_rag.secrets as secrets

    private_dir = tmp_path / "PATH_SENTINEL"
    private_dir.mkdir()
    token_path = private_dir / "token"
    config = json.loads(config_file(tmp_path).read_text(encoding="utf-8"))
    config.update(source="bitwarden", bitwarden_project_id="project-id",
                  bitwarden_access_token_file=str(token_path))
    if failure == "config_invalid":
        config["bitwarden_access_token_file"] = ""
    config_path = private_dir / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    if failure not in ("config_invalid", "token_unreadable"):
        token_path.write_text("TOKEN_SENTINEL", encoding="utf-8")
    output = private_dir / "runtime" / "secrets.env"
    if failure == "output_unwritable":
        output.parent.write_text("occupied", encoding="utf-8")

    def fake_run(*args, **kwargs):
        if failure == "bitwarden_unavailable":
            raise OSError("TOKEN_SENTINEL PATH_SENTINEL")
        values = [{"key": "OPENAI_API_KEY", "value": "VALUE_SENTINEL"}]
        if failure != "secret_missing_or_invalid":
            values.extend([{"key": "VOYAGE_API_KEY", "value": "voyage"},
                           {"key": "DATABASE_URL", "value": "database"}])
        return type("Completed", (), {"stdout": json.dumps(values)})()

    monkeypatch.setattr(secrets.subprocess, "run", fake_run)
    assert main(["--config", str(config_path), "--output", str(output)]) == 3
    captured = capsys.readouterr()
    assert captured.out == '{"schema_version": 1, "status": "configuration_error"}\n'
    assert captured.err == f"{reason}\n"
    rendered = captured.out + captured.err
    for sentinel in ("PATH_SENTINEL", "TOKEN_SENTINEL", "VALUE_SENTINEL"):
        assert sentinel not in rendered


def test_oneshot_reads_token_path_from_config_and_keeps_stdout_shape(
        tmp_path, monkeypatch, capsys):
    import sec_rag.secrets as secrets

    config = json.loads(config_file(tmp_path).read_text(encoding="utf-8"))
    token_path = tmp_path / "token-from-config"
    token_path.write_text("TOKEN_SENTINEL", encoding="utf-8")
    config.update(source="bitwarden", bitwarden_project_id="project-id",
                  bitwarden_access_token_file=str(token_path))
    config_path = tmp_path / "secrets.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    observed = {}

    def fake_run(command, **kwargs):
        observed["command"] = command
        observed["token"] = kwargs["env"]["BWS_ACCESS_TOKEN"]
        return type("Completed", (), {"stdout": json.dumps([
            {"key": "OPENAI_API_KEY", "value": "openai"},
            {"key": "VOYAGE_API_KEY", "value": "voyage"},
            {"key": "DATABASE_URL", "value": "database"},
        ])})()

    monkeypatch.setattr(secrets.subprocess, "run", fake_run)
    output = tmp_path / "secrets.env"
    assert main(["--config", str(config_path), "--output", str(output)]) == 0
    captured = capsys.readouterr()
    assert captured.out == '{"schema_version": 1, "status": "ok"}\n'
    assert captured.err == ""
    assert observed["token"] == "TOKEN_SENTINEL"
    assert output.exists()


def _write_one_secret(tmp_path, value):
    class FakeStore:
        def get_secrets(self, project_id, required_names=None):
            return {"OPENAI_API_KEY": value, "VOYAGE_API_KEY": "v", "DATABASE_URL": "u"}

    output = tmp_path / "secrets.env"
    write_environment_file(config_file(tmp_path), output, FakeStore())
    return output


def test_dollar_sign_is_escaped_in_the_double_quoted_form_and_backtick_is_single_quoted(tmp_path):
    dollar = _write_one_secret(tmp_path, 'pa$$ ${HOME} "x"').read_text(encoding="utf-8")
    assert dollar.splitlines()[0] == r'OPENAI_API_KEY="pa\$\$ \${HOME} \"x\""'

    backtick = _write_one_secret(tmp_path, r"a`id`$b\c").read_text(encoding="utf-8")
    assert backtick.splitlines()[0] == r"OPENAI_API_KEY='a`id`$b\c'"


def test_value_with_backtick_and_single_quote_is_refused_and_keeps_the_previous_file(tmp_path):
    output = tmp_path / "secrets.env"
    output.write_text("previous", encoding="utf-8")

    with pytest.raises(ConfigurationError):
        _write_one_secret(tmp_path, "it's `x`")

    assert output.read_text(encoding="utf-8") == "previous"


@pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX shell")
@pytest.mark.parametrize("value", [
    'pa$$word ${HOME} $(id) $USER',
    "back`echo INJECTED`tick $HOME",
    r'quote " backslash \ dollar $ end',
    r"apostrophe ' dollar $HOME \$HOME \n",
])
def test_posix_shell_sourcing_of_the_written_file_returns_the_secret_unchanged(tmp_path, value):
    output = _write_one_secret(tmp_path, value)

    completed = subprocess.run(
        ["sh", "-c", '. "$1"; printf %s "$OPENAI_API_KEY"', "sh", output.as_posix()],
        capture_output=True, text=True, check=True,
    )

    assert completed.stdout == value


DEPLOYMENT_NAMES = ["OPENAI_API_KEY", "VOYAGE_API_KEY", "DATABASE_URL",
                    "POSTGRES_PASSWORD", "WORKER_TOKEN"]


def deployment_config_file(tmp_path):
    path = tmp_path / "deployment-secrets.json"
    path.write_text(json.dumps({
        "schema_version": 2,
        "source": "bitwarden",
        "bitwarden_project_id": "project-id",
        "bitwarden_access_token_file": str(tmp_path / "token"),
        "required_secrets": DEPLOYMENT_NAMES,
    }), encoding="utf-8")
    return path


class DeploymentStore:
    def __init__(self):
        self.calls = []

    def get_secrets(self, project_id, required_names=None):
        self.calls.append(list(required_names))
        return {name: f"value-of-{name}" for name in DEPLOYMENT_NAMES}


def test_each_output_file_receives_only_the_names_assigned_to_it(tmp_path):
    store = DeploymentStore()
    worker = tmp_path / "run" / "worker.env"
    application = tmp_path / "run" / "application.env"

    write_environment_files(deployment_config_file(tmp_path), {
        worker: ["WORKER_TOKEN"],
        application: ["OPENAI_API_KEY", "VOYAGE_API_KEY", "DATABASE_URL"],
    }, store)

    # One fetch of every required name, so a missing deployment secret still fails.
    assert store.calls == [DEPLOYMENT_NAMES]
    assert worker.read_text(encoding="utf-8") == (
        'WORKER_TOKEN="value-of-WORKER_TOKEN"\n')
    assert application.read_text(encoding="utf-8") == (
        'OPENAI_API_KEY="value-of-OPENAI_API_KEY"\n'
        'VOYAGE_API_KEY="value-of-VOYAGE_API_KEY"\n'
        'DATABASE_URL="value-of-DATABASE_URL"\n'
    )
    if os.name == "posix":
        assert stat.S_IMODE(worker.stat().st_mode) == 0o600
        assert stat.S_IMODE(application.stat().st_mode) == 0o600


@pytest.mark.parametrize("names", [
    [],
    ["NOT_REQUIRED"],
    ["OPENAI_API_KEY", "OPENAI_API_KEY"],
    ["bad-name"],
    "OPENAI_API_KEY",
])
def test_an_output_with_names_outside_the_required_list_is_refused_before_any_fetch(
        tmp_path, names):
    store = DeploymentStore()
    output = tmp_path / "worker.env"
    output.write_text("previous", encoding="utf-8")

    with pytest.raises(ConfigurationError) as error:
        write_environment_files(deployment_config_file(tmp_path), {output: names}, store)

    assert error.value.reason_code == "config_invalid"
    assert store.calls == []
    assert output.read_text(encoding="utf-8") == "previous"


def test_oneshot_writes_one_file_per_output_argument(tmp_path, monkeypatch, capsys):
    import sec_rag.secrets as secrets

    config = deployment_config_file(tmp_path)
    (tmp_path / "token").write_text("TOKEN_SENTINEL", encoding="utf-8")
    monkeypatch.setattr(secrets.subprocess, "run", lambda *args, **kwargs: type(
        "Completed", (), {"stdout": json.dumps(
            [{"key": name, "value": f"v-{name}"} for name in DEPLOYMENT_NAMES])})())
    worker = tmp_path / "worker.env"
    postgres = tmp_path / "postgres.env"

    assert main(["--config", str(config),
                 "--output", f"{worker}=WORKER_TOKEN",
                 "--output", f"{postgres}=POSTGRES_PASSWORD,DATABASE_URL"]) == 0

    assert capsys.readouterr().out == '{"schema_version": 1, "status": "ok"}\n'
    assert worker.read_text(encoding="utf-8") == (
        'WORKER_TOKEN="v-WORKER_TOKEN"\n')
    assert postgres.read_text(encoding="utf-8") == (
        'POSTGRES_PASSWORD="v-POSTGRES_PASSWORD"\nDATABASE_URL="v-DATABASE_URL"\n')


def test_oneshot_refuses_two_outputs_to_the_same_file(tmp_path, capsys):
    output = tmp_path / "same.env"

    assert main(["--config", str(deployment_config_file(tmp_path)),
                 "--output", f"{output}=OPENAI_API_KEY",
                 "--output", f"{output}=POSTGRES_PASSWORD"]) == 3

    assert capsys.readouterr().err == "config_invalid\n"
    assert not output.exists()
