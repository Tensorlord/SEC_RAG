"""Resolve the home directory of the user, where the per-user files live."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path


class HomeDirectoryError(Exception):
    """The home directory cannot be used; the text names the variable, never its value."""


def home_directory(environ: Mapping[str, str]) -> Path:
    name = "USERPROFILE" if os.name == "nt" else "HOME"
    value = environ.get(name)
    home = Path(value) if value else Path.home()
    if not home.is_absolute():
        raise HomeDirectoryError(f"the home directory ({name}) is not an absolute path")
    return home
