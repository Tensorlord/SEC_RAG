"""The dedicated evaluation login of Codex.

The login is the ``auth.json`` of a Codex home that exists for the evaluation alone. A session's
own Codex home holds a hard link to that file. This module only reads the file, and only to
learn which strings must be kept out of everything the evaluation writes or sends: the values
stay in memory.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from sec_rag.agent_eval.agents.session_types import HarnessFault

AUTH_FILE = "auth.json"
SECRET_NAME_PREFIX = "CODEX_EVALUATION_LOGIN"
# Fields of auth.json that hold no credential; their values are ordinary words and times.
_PUBLIC_FIELDS = frozenset({"auth_mode", "last_refresh"})
# A shorter string is no credential, and replacing it would damage unrelated text.
_SHORTEST_CREDENTIAL = 8


class CodexLogin:
    """The evaluation login in ``directory``; creating it fails when there is no such login."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._secrets: dict[str, str] = {}
        self._read()

    @property
    def auth_file(self) -> Path:
        return self.directory / AUTH_FILE

    def secrets(self) -> dict[str, str]:
        """Name and value of every credential string the file has held while it was watched.

        The file is read again on each call, because Codex rewrites it when it renews its
        tokens; the values read earlier stay, as a session may have printed them.
        """
        self._read()
        return dict(self._secrets)

    def is_linked_at(self, codex_home: Path) -> bool:
        """Whether the ``auth.json`` of ``codex_home`` is this login's file itself."""
        try:
            return os.path.samefile(codex_home / AUTH_FILE, self.auth_file)
        except OSError:
            return False

    def _read(self) -> None:
        unusable = (
            f"there is no usable Codex evaluation login at {self.auth_file} (setting "
            "codex.login_directory): create it with `codex login` while CODEX_HOME names "
            "that directory"
        )
        try:
            document = json.loads(self.auth_file.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            raise HarnessFault(unusable) from None
        credentials = list(_credentials(document))
        if not credentials:
            raise HarnessFault(unusable)
        known = set(self._secrets.values())
        for field, value in credentials:
            if value in known:
                continue
            name = f"{SECRET_NAME_PREFIX}_{field}"
            number = 1
            while name in self._secrets:
                number += 1
                name = f"{SECRET_NAME_PREFIX}_{field}_{number}"
            self._secrets[name] = value
            known.add(value)


def _credentials(document: Any) -> Iterator[tuple[str, str]]:
    """Every string of the document outside the public fields, with its field path as a name."""

    def walk(value: Any, path: tuple[str, ...]) -> Iterator[tuple[str, str]]:
        if isinstance(value, dict):
            for key, entry in value.items():
                yield from walk(entry, (*path, str(key)))
        elif isinstance(value, list):
            for position, entry in enumerate(value):
                yield from walk(entry, (*path, str(position)))
        elif isinstance(value, str) and len(value.strip()) >= _SHORTEST_CREDENTIAL:
            yield "_".join(path).upper(), value

    if isinstance(document, dict):
        for key, entry in document.items():
            if key not in _PUBLIC_FIELDS:
                yield from walk(entry, (key,))
