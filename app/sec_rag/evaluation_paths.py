"""Where an evaluation may keep its files: never inside a git repository."""

from __future__ import annotations

from pathlib import Path


def in_home_directory(path: Path) -> Path:
    """The path with a leading ``~`` replaced by the home directory of the user.

    Raises ``ValueError`` (a validator's rejection) when that directory is unknown.
    """
    try:
        return path.expanduser()
    except RuntimeError:
        raise ValueError("starts with ~ but the home directory is unknown") from None


def outside_every_repository(path: Path) -> Path:
    """The absolute path, with a leading ``~`` replaced by the home directory of the user.

    Raises ``ValueError`` (a validator's rejection) when the path is relative or lies inside a
    git repository.
    """
    path = in_home_directory(path)
    if not path.is_absolute():
        raise ValueError("must be an absolute path")
    if any((directory / ".git").exists() for directory in (path, *path.parents)):
        raise ValueError("must lie outside every git repository")
    return path
