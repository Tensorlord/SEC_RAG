"""Load and validate the client configuration and read the token file.

Every message names only fixed text and the fixed configuration key names, never a value taken
from the configuration file, the token file or the environment.

The configuration file is the absolute path in `SEC_RAG_CLIENT_CONFIG` when that variable is set
and not empty (the override), otherwise `client.json` in the per-user directory.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit

from sec_rag_client.user_home import HomeDirectoryError, home_directory

CONFIG_ENVIRONMENT_VARIABLE = "SEC_RAG_CLIENT_CONFIG"
# Below the user's home: `.config/sec-rag/client.json`, the same on every operating system.
DEFAULT_CONFIG_PARTS = (".config", "sec-rag", "client.json")
NO_CONFIGURATION_TEXT = "no client configuration found; run `sec-rag setup` to create it"
_DIRECTORY_MODE = 0o700  # POSIX only; Windows keeps the permissions inherited from the profile
CONFIG_VERSION = 1
CONFIG_KEYS = ("version", "base_url", "token_file", "request_timeout_seconds")
MAX_FILE_BYTES = 64 * 1024
# The token grammar of RFC 6750 (b64token): what a bearer token may contain.
_TOKEN = re.compile(r"[A-Za-z0-9._~+/=-]+")
_LOOPBACK_NAMES = ("localhost",)


class ConfigurationError(Exception):
    """The client configuration or token file cannot be used; the text is safe to print."""


class RelativeOverrideError(ConfigurationError):
    """The override variable holds a path that is not absolute."""


class ConfigPath(NamedTuple):
    path: Path
    overridden: bool  # True when the path comes from the override variable


class Endpoint(NamedTuple):
    scheme: str
    host: str
    port: int
    path_prefix: str


class ClientConfig(NamedTuple):
    endpoint: Endpoint
    token_file: Path
    request_timeout_seconds: float


def default_config_path(environ: Mapping[str, str]) -> Path:
    """The configuration file used when the override variable is unset or empty."""
    try:
        return home_directory(environ).joinpath(*DEFAULT_CONFIG_PARTS)
    except HomeDirectoryError as error:
        raise ConfigurationError(str(error)) from None


def resolve_config_path(environ: Mapping[str, str]) -> ConfigPath:
    """The configuration file path: the override when set and not empty, else the default.

    A relative override raises `RelativeOverrideError`; an unusable home directory (no override)
    raises `ConfigurationError`.
    """
    override = environ.get(CONFIG_ENVIRONMENT_VARIABLE)
    if not override:
        return ConfigPath(default_config_path(environ), False)
    path = Path(override)
    if not path.is_absolute():
        raise RelativeOverrideError(f"{CONFIG_ENVIRONMENT_VARIABLE} must be an absolute path")
    return ConfigPath(path, True)


def load_config(environ: Mapping[str, str]) -> ClientConfig:
    path, override = resolve_config_path(environ)
    try:
        document = json.loads(_read_text(path))
    except FileNotFoundError:
        if override:
            raise ConfigurationError("configuration file is unreadable or not JSON") from None
        raise ConfigurationError(NO_CONFIGURATION_TEXT) from None
    except (OSError, ValueError):
        raise ConfigurationError("configuration file is unreadable or not JSON") from None
    return _validate_document(document)


def _validate_document(document: object) -> ClientConfig:
    if not isinstance(document, dict):
        raise ConfigurationError("configuration file must hold one JSON object")
    for key in CONFIG_KEYS:
        if key not in document:
            raise ConfigurationError(f"configuration key '{key}' is missing")
    if set(document) != set(CONFIG_KEYS):
        raise ConfigurationError("configuration file has an unknown key")
    if type(document["version"]) is not int or document["version"] != CONFIG_VERSION:
        raise ConfigurationError("configuration version is not supported")
    endpoint = parse_base_url(document["base_url"])
    token_file = document["token_file"]
    if not isinstance(token_file, str) or not Path(token_file).is_absolute():
        raise ConfigurationError("configuration key 'token_file' must be an absolute path")
    timeout = document["request_timeout_seconds"]
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, int | float)
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ConfigurationError(
            "configuration key 'request_timeout_seconds' must be a positive number"
        )
    return ClientConfig(endpoint, Path(token_file), float(timeout))


def is_token(value: object) -> bool:
    """Whether `value` is one token of the closed grammar (a length limit is the caller's rule)."""
    return isinstance(value, str) and _TOKEN.fullmatch(value) is not None


def read_token(token_file: Path) -> str:
    """Read the one-line token file; called on every request."""
    try:
        text = _read_text(token_file)
    except (OSError, ValueError):
        raise ConfigurationError("token file is unreadable") from None
    token = text.removesuffix("\n").removesuffix("\r")
    if not is_token(token):
        raise ConfigurationError("token file must hold exactly one token line")
    return token


def _read_text(path: Path) -> str:
    with open(path, "rb") as handle:
        raw = handle.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("file too large")
    return raw.decode("utf-8-sig")


def parse_base_url(value: object) -> Endpoint:
    """The endpoint of a base URL, or `ConfigurationError` when it is not a valid service URL."""
    invalid = ConfigurationError("configuration key 'base_url' is not a valid service URL")
    if not isinstance(value, str):
        raise invalid
    try:
        parts = urlsplit(value)
        host = parts.hostname
        port = parts.port
    except ValueError:
        raise invalid from None
    if (
        parts.scheme not in ("https", "http")
        or not host
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
        or "?" in value
        or "#" in value
    ):
        raise invalid
    if parts.scheme == "http" and not _is_loopback(host):
        raise ConfigurationError("configuration key 'base_url' must use https")
    default_port = 443 if parts.scheme == "https" else 80
    return Endpoint(parts.scheme, host, port or default_port, parts.path.rstrip("/"))


def _is_loopback(host: str) -> bool:
    if host.lower() in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def save_config(
    path: str | Path,
    *,
    base_url: object,
    token_file: str | Path,
    request_timeout_seconds: object,
) -> None:
    """Write the configuration file atomically; `load_config` reads back what this writes.

    The document is checked by the rules of `load_config` before anything is written, and
    `token_file` is stored as an absolute path so the file found never depends on the working
    directory. Missing directories above `path` are created (POSIX mode 0700).
    """
    path = Path(path)
    if not path.is_absolute():
        raise ConfigurationError("the configuration path must be absolute")
    document = {
        "version": CONFIG_VERSION,
        "base_url": base_url,
        "token_file": os.path.abspath(token_file),
        "request_timeout_seconds": request_timeout_seconds,
    }
    _validate_document(document)
    text = json.dumps(document, indent=2) + "\n"
    _write_atomically(path, text.encode("utf-8"))


def save_token(path: str | Path, token: str) -> None:
    """Write the token as one LF-terminated line, created with mode 0600 on POSIX."""
    if (
        not is_token(token)
        or len(token) >= MAX_FILE_BYTES  # read_token reads at most MAX_FILE_BYTES, newline included
    ):
        raise ConfigurationError("the token must be one token of the RFC 6750 token grammar")
    _write_atomically(Path(path), token.encode("ascii") + b"\n")


def _write_atomically(path: Path, data: bytes) -> None:
    """Write `data` to a temporary file next to `path` and rename it over `path`.

    The temporary file is created by `mkstemp`, that is with mode 0600 from the first byte, so
    neither a secret nor a window with a wider mode ever exists. An interrupted run leaves the old
    file (or none) and removes its temporary file.
    """
    _make_directories(path.parent)
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(name)
        raise


def _make_directories(directory: Path) -> None:
    missing = []
    while not directory.exists() and directory not in missing:
        missing.append(directory)
        directory = directory.parent
    for created in reversed(missing):
        created.mkdir(mode=_DIRECTORY_MODE, exist_ok=True)
