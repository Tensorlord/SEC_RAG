"""Configuration validation and Bitwarden Secrets Manager environment loading."""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

from sec_rag.errors import ConfigurationError

logger = logging.getLogger(__name__)
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


class _SecretsError(ConfigurationError):
    """Sanitized oneshot failure with a stable journal reason code."""

    def __init__(self, reason_code: str):
        super().__init__("Required secrets could not be loaded")
        self.reason_code = reason_code


class SecretStore(Protocol):
    def get_secrets(self, project_id: str, required_names=None) -> dict[str, str]: ...


def load_secret_config(path: str | Path) -> dict:
    """Load and validate required secret names without exposing configuration data."""
    try:
        config = json.loads(Path(path).read_text(encoding="utf-8"))
        source = config["source"]
        project_id = config["bitwarden_project_id"]
        token_file = config["bitwarden_access_token_file"]
        required = config["required_secrets"]
        if (config["schema_version"] != 2 or source not in ("environment", "bitwarden")
                or not isinstance(project_id, str) or not isinstance(token_file, str)
                or (source == "bitwarden" and not token_file.strip())
                or not isinstance(required, list) or not required
                or any(not isinstance(name, str) or not _ENV_NAME.fullmatch(name)
                       for name in required)
                or len(set(required)) != len(required)):
            raise ValueError
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        raise _SecretsError("config_invalid") from None
    return config


def resolve_process_secrets(config_path: str | Path, environ=None,
                            store: SecretStore | None = None,
                            names: Sequence[str] | None = None) -> dict[str, str]:
    """Resolve the secrets one application process needs and publish them in its environment.

    With the ``environment`` source the process environment already is the source and
    nothing is resolved. With ``bitwarden`` the names in ``process_secrets`` (default:
    ``required_secrets``) come from the store, replace any inherited value and are
    written to ``environ``; a missing name raises ``ConfigurationError``. ``names``
    narrows them for a process that reads fewer (it must be a subset of
    ``process_secrets``). The deployment file writer (``python -m sec_rag.secrets``)
    keeps using every ``required_secrets`` name.
    """
    config = load_secret_config(config_path)
    if config["source"] != "bitwarden":
        return {}
    env = os.environ if environ is None else environ
    configured = config.get("process_secrets", config["required_secrets"])
    if (not isinstance(configured, list) or not configured
            or any(not isinstance(name, str) or not _ENV_NAME.fullmatch(name)
                   for name in configured)
            or len(set(configured)) != len(configured)
            or not set(configured) <= set(config["required_secrets"])):
        raise _SecretsError("config_invalid")
    names = configured if names is None else list(names)
    if not names or len(set(names)) != len(names) or not set(names) <= set(configured):
        raise _SecretsError("config_invalid")
    values = resolve_required_secrets(config_path, environ=env, store=store, names=names)
    env.update(values)
    return values


def resolve_required_secrets(config_path: str | Path, environ=None,
                             store: SecretStore | None = None,
                             names: list[str] | None = None) -> dict[str, str]:
    """Resolve only configured names (all ``required_secrets`` unless ``names`` narrows them)."""
    config = load_secret_config(config_path)
    env = os.environ if environ is None else environ
    required = config["required_secrets"] if names is None else names
    if config["source"] == "environment":
        try:
            values = {name: env[name] for name in required}
            if any(not isinstance(value, str) or not value.strip() for value in values.values()):
                raise ValueError
            return values
        except (KeyError, TypeError, ValueError):
            raise _SecretsError("config_invalid") from None

    project_id = config["bitwarden_project_id"].strip()
    token_file = config["bitwarden_access_token_file"]
    if not project_id:
        raise _SecretsError("config_invalid") from None
    try:
        values = (store or BitwardenCliStore(token_file)).get_secrets(project_id, required)
        selected = {name: values[name] for name in required}
        if any(not isinstance(value, str) or not value.strip() for value in selected.values()):
            raise ValueError
        return selected
    except _SecretsError:
        raise
    except (KeyError, OSError, TypeError, ValueError, subprocess.SubprocessError):
        raise _SecretsError("secret_missing_or_invalid") from None


def _quote_environment_value(value: str) -> str:
    r"""Quote a value for the three readers of the runtime environment file.

    systemd (``EnvironmentFile``), ``docker compose --env-file`` and ``sh`` (the
    migration task sources the file as root) read the same text. In double quotes all
    three take a backslash before a backslash, a double quote or a dollar sign (compose
    and sh would otherwise expand ``$``). A backtick cannot be escaped for all of them:
    ``sh`` needs a backslash that compose keeps. Single quotes are literal in all three,
    so a value with a backtick is single-quoted, and one that also has a single quote
    cannot be written.
    """
    if "`" in value:
        if "'" in value:
            raise _SecretsError("secret_missing_or_invalid")
        return f"'{value}'"
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$")
    return f'"{escaped}"'


class BitwardenCliStore:
    """Fetch project secrets through the installed Bitwarden Secrets Manager CLI."""

    def __init__(self, access_token_file: str | Path, executable: str = "bws"):
        self.access_token_file = Path(access_token_file)
        self.executable = executable

    def get_secrets(self, project_id: str, required_names=None) -> dict[str, str]:
        try:
            token = self.access_token_file.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            raise _SecretsError("token_unreadable") from None
        if not token:
            raise _SecretsError("token_unreadable") from None
        child_environment = dict(os.environ)
        if required_names is not None:
            for name in required_names:
                child_environment.pop(name, None)
        child_environment["BWS_ACCESS_TOKEN"] = token
        try:
            result = subprocess.run(
                [self.executable, "secret", "list", project_id, "--output", "json"],
                check=True, capture_output=True, text=True,
                env=child_environment,
            )
            entries = json.loads(result.stdout)
            if not isinstance(entries, list):
                raise ValueError
            allowed = set(required_names) if required_names is not None else None
            secrets = {item["key"]: item["value"] for item in entries
                       if isinstance(item, dict) and isinstance(item.get("key"), str)
                       and (allowed is None or item["key"] in allowed)}
            if any(not isinstance(key, str) or not isinstance(value, str)
                   for key, value in secrets.items()):
                raise ValueError
            return secrets
        except (OSError, subprocess.SubprocessError):
            raise _SecretsError("bitwarden_unavailable") from None
        except (UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            raise _SecretsError("secret_missing_or_invalid") from None


def _write_private_file(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=".secrets-", dir=target.parent, text=True)
    try:
        if os.name == "posix" and hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, target)
        if os.name == "posix":
            os.chmod(target, 0o600)
    except Exception:
        with contextlib.suppress(OSError):
            os.close(fd)
        Path(temporary_name).unlink(missing_ok=True)
        raise


def write_environment_files(config_path: str | Path,
                            outputs: Mapping[str | Path, Sequence[str] | None],
                            store: SecretStore) -> None:
    """Resolve every required name once and atomically write one owner-only env file per output.

    ``outputs`` maps a file to the names it receives (``None``: every ``required_secrets``
    name), so each consumer's file holds only the secrets that consumer reads. Every
    output is validated before the store is called, and every value before any file
    is written.
    """
    config = load_secret_config(config_path)
    required = config["required_secrets"]
    if not outputs:
        raise _SecretsError("config_invalid")
    assigned = {}
    for output_path, names in outputs.items():
        names = required if names is None else names
        if (not isinstance(names, list | tuple) or not names
                or any(not isinstance(name, str) or name not in required for name in names)
                or len(set(names)) != len(names)):
            raise _SecretsError("config_invalid")
        assigned[Path(output_path)] = list(names)
    try:
        if config["source"] == "bitwarden" and not config["bitwarden_project_id"].strip():
            raise _SecretsError("config_invalid")
        values = store.get_secrets(config["bitwarden_project_id"], required)
        if not isinstance(values, dict):
            raise _SecretsError("secret_missing_or_invalid")
        selected = {name: values[name] for name in required}
        if any(not isinstance(value, str) or not value
               or "\n" in value or "\r" in value or "\0" in value
               for value in selected.values()):
            raise _SecretsError("secret_missing_or_invalid")
        contents = {
            target: "".join(f"{name}={_quote_environment_value(selected[name])}\n"
                            for name in names)
            for target, names in assigned.items()
        }
        for target, content in contents.items():
            _write_private_file(target, content)
        logger.info("Loaded configured secrets into the runtime environment files")
    except _SecretsError:
        raise
    except (KeyError, TypeError, ValueError):
        raise _SecretsError("secret_missing_or_invalid") from None
    except OSError:
        raise _SecretsError("output_unwritable") from None


def write_environment_file(config_path: str | Path, output_path: str | Path,
                           store: SecretStore) -> None:
    """Resolve configured names and atomically write them all to one owner-only env file."""
    write_environment_files(config_path, {output_path: None}, store)


def _parse_outputs(values: list[str]) -> dict[str, list[str] | None]:
    """``PATH`` (every required name) or ``PATH=NAME,NAME`` per ``--output``; one per file."""
    outputs: dict[str, list[str] | None] = {}
    for value in values:
        path, separator, names = value.rpartition("=")
        if not separator:
            path, names = value, None
        else:
            names = names.split(",")
            if any(not _ENV_NAME.fullmatch(name) for name in names):
                raise _SecretsError("config_invalid")
        if not path or os.path.abspath(path) in {os.path.abspath(p) for p in outputs}:
            raise _SecretsError("config_invalid")
        outputs[path] = names
    return outputs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--output", required=True, action="append",
        help="PATH, or PATH=NAME[,NAME...] to write only those required names; repeatable",
    )
    args = parser.parse_args(argv)
    try:
        outputs = _parse_outputs(args.output)
        config = load_secret_config(args.config)
        store = BitwardenCliStore(config["bitwarden_access_token_file"])
        write_environment_files(args.config, outputs, store)
    except ConfigurationError as error:
        print(json.dumps({"schema_version": 1, "status": "configuration_error"}))
        print(getattr(error, "reason_code", "config_invalid"), file=sys.stderr)
        return 3
    print(json.dumps({"schema_version": 1, "status": "ok"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
