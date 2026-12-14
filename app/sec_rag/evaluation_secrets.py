"""The secrets of an evaluation: read the named ones from the environment or the secret store."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from sec_rag.errors import ConfigurationError
from sec_rag.secrets import resolve_required_secrets

# The operator configuration of the service; the app keeps its secrets.json next to it.
_OPERATOR_CONFIG_VARIABLE = "SEC_RAG_CONFIG"
_SECRETS_FILE = "secrets.json"


class SecretsUnavailable(ConfigurationError):
    """A secret is neither in the environment nor in the secret store. The text holds no value."""


def resolve_secrets(
    names: Sequence[str],
    *,
    config_directory: Path,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """The values of the secrets ``names``: each from the process environment, and those it
    lacks from the secret store that ``secrets.json`` names. That file lies next to the
    operator configuration when ``SEC_RAG_CONFIG`` names one, else in ``config_directory``."""
    environment = os.environ if environ is None else environ
    values = {name: environment[name] for name in names if environment.get(name, "").strip()}
    missing = [name for name in names if name not in values]
    if missing:
        operator = environment.get(_OPERATOR_CONFIG_VARIABLE)
        directory = Path(operator).parent if operator else config_directory
        path = directory / _SECRETS_FILE
        try:
            values.update(resolve_required_secrets(path, environment, names=missing))
        except ConfigurationError as failure:
            reason = getattr(failure, "reason_code", type(failure).__name__)
            raise SecretsUnavailable(
                f"cannot read the secrets {', '.join(missing)} from the environment or the "
                f"secret store of {path}: {reason}"
            ) from None
    return values
