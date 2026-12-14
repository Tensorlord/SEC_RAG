"""Install the bundled agent skill into a user skills directory.

Writes only the skill directory this module owns (a directory carrying the marker file). It
never touches AGENTS.md, CLAUDE.md, settings or hooks.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping
from typing import IO, TYPE_CHECKING, Any, NamedTuple

from sec_rag_client import __version__
from sec_rag_client.user_home import HomeDirectoryError, home_directory

if TYPE_CHECKING:
    from pathlib import Path

COMMAND = "install-skill"
SKILL_NAME = "sec-rag"
MARKER_NAME = ".sec-rag-client-skill"
MARKER_OWNER = "sec-rag-client"
# Where each agent loads user skills from (the agents' convention, not a documented interface).
TARGET_DIRECTORIES = {
    "agents": (".agents", "skills"),
    "claude": (".claude", "skills"),
}

# A target is detected when one of these directories exists in the home (a link to a directory
# counts; a file of that name does not). Claude Code keeps its state in ~/.claude; Codex reads user
# skills from ~/.agents/skills and keeps its state in ~/.codex.
TARGET_MARKERS = {
    "agents": (".agents", ".codex"),
    "claude": (".claude",),
}

EXIT_OK = 0
EXIT_REFUSED = 1  # refused to replace, unusable home or target, a write failed, or no target found


class InstallRefused(Exception):
    """The install did not happen; the message says why and what to do."""


def bundled_skill_dir() -> Path:
    """The skill files: `sec_rag_client/skill` in a wheel, `client/skills/sec-rag` in a checkout."""
    from pathlib import Path

    package = Path(__file__).resolve().parent
    installed = package / "skill"
    if installed.is_dir():
        return installed
    return package.parents[1] / "skills" / SKILL_NAME


def skill_files(source: Path) -> list[str]:
    """Relative POSIX paths of every file of the skill, sorted."""
    return sorted(
        path.relative_to(source).as_posix()
        for path in source.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    )


def detected_targets(home: Path) -> list[str]:
    """The targets whose agent is present in `home`, in the order of TARGET_DIRECTORIES.

    Looks only: it creates nothing. Each target appears once, however many of its directories exist.
    """
    return [
        target
        for target in TARGET_DIRECTORIES
        if any(home.joinpath(name).is_dir() for name in TARGET_MARKERS[target])
    ]


def add_subcommand(groups: Any) -> None:
    command = groups.add_parser(
        COMMAND,
        help="copy the bundled agent skill to the user's skills directory",
        description=(
            f"Copy the bundled {SKILL_NAME} skill to ~/.agents/skills/{SKILL_NAME} (Codex) or "
            f"~/.claude/skills/{SKILL_NAME} (Claude Code). Without --target it installs for every "
            "agent found in the home directory: claude when ~/.claude is a directory, agents when "
            "~/.agents or ~/.codex is a directory; it creates none of these directories and "
            "prints one JSON object per target, one per line. A directory this command did not "
            "create is refused unless --force is given. No other file is written."
        ),
    )
    command.add_argument(
        "--target",
        choices=tuple(TARGET_DIRECTORIES),
        help="install for this agent only; without it, for every agent found in the home directory",
    )
    command.add_argument("--dry-run", action="store_true", help="list what would be written")
    command.add_argument(
        "--force",
        action="store_true",
        help="replace an existing directory this command did not create (deletes its contents)",
    )


def run(
    args: argparse.Namespace, *, stdout: IO[str], stderr: IO[str], environ: Mapping[str, str]
) -> int:
    try:
        home = home_directory(environ)
    except HomeDirectoryError as refusal:
        stderr.write(f"sec-rag install-skill: {refusal}\n")
        return EXIT_REFUSED
    if args.target is not None:
        return _install_one(home, args.target, args, stdout=stdout, stderr=stderr)
    targets = detected_targets(home)
    if not targets:
        stderr.write(
            "sec-rag install-skill: no agent found in the home directory (looked for .claude, "
            ".agents and .codex); nothing was written. Use --target agents or --target claude\n"
        )
        return EXIT_REFUSED
    codes = [_install_one(home, target, args, stdout=stdout, stderr=stderr) for target in targets]
    return max(codes)


def _install_one(
    home: Path, target: str, args: argparse.Namespace, *, stdout: IO[str], stderr: IO[str]
) -> int:
    try:
        report = install(home, target, dry_run=args.dry_run, force=args.force)
    except InstallRefused as refusal:
        stderr.write(f"sec-rag install-skill: {refusal}\n")
        return EXIT_REFUSED
    except OSError as error:
        stderr.write(f"sec-rag install-skill: cannot write the skill ({error.strerror or error})\n")
        return EXIT_REFUSED
    stdout.write(json.dumps(report, sort_keys=True) + "\n")
    return EXIT_OK


class _Plan(NamedTuple):
    directory: Path
    action: str  # create, update or replace
    files: list[str]


def install(
    home: Path, target: str, *, dry_run: bool = False, force: bool = False
) -> dict[str, Any]:
    """Install the skill under `home` for `target` and describe what was (or would be) written."""
    source = bundled_skill_dir()
    names = skill_files(source)
    if "SKILL.md" not in names:
        raise InstallRefused("the bundled skill is missing SKILL.md; reinstall sec-rag-client")
    directory = home.joinpath(*TARGET_DIRECTORIES[target], SKILL_NAME)
    plan = _plan(directory, names, force=force)
    if not dry_run:
        _write(plan, source)
    return {
        "action": plan.action,
        "directory": str(plan.directory),
        "dry_run": dry_run,
        "files": plan.files,
        "target": target,
    }


def _plan(directory: Path, names: list[str], *, force: bool) -> _Plan:
    files = sorted([*names, MARKER_NAME])
    if not os.path.lexists(directory):
        return _Plan(directory, "create", files)
    if _is_link(directory) or not directory.is_dir():
        raise InstallRefused(
            f"{directory} is a link or not a directory; remove it yourself, nothing was changed"
        )
    if _read_marker(directory) is not None:
        return _Plan(directory, "update", files)
    if force:
        return _Plan(directory, "replace", files)
    raise InstallRefused(
        f"{directory} exists and was not created by sec-rag install-skill; "
        "nothing was changed. Use --force to replace it, which deletes its contents"
    )


def _write(plan: _Plan, source: Path) -> None:
    import shutil

    directory = plan.directory
    if plan.action == "replace":
        shutil.rmtree(directory)
    elif plan.action == "update":
        _remove_stale_files(directory, keep=set(plan.files))
    directory.mkdir(parents=True, exist_ok=True)
    for name in plan.files:
        if name == MARKER_NAME:
            continue
        destination = directory.joinpath(*name.split("/"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source.joinpath(*name.split("/")), destination)
    marker = {"files": plan.files, "installed_by": MARKER_OWNER, "version": __version__}
    (directory / MARKER_NAME).write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")


def _remove_stale_files(directory: Path, *, keep: set[str]) -> None:
    """Delete files a previous install wrote that the bundle no longer holds."""
    previous = _read_marker(directory) or []
    for name in previous:
        if name in keep:
            continue
        path = directory.joinpath(*name.split("/"))
        if _is_link(path) or not path.is_file():
            continue
        path.unlink()
        _remove_empty_parents(path.parent, directory)


def _remove_empty_parents(path: Path, stop: Path) -> None:
    while path != stop and path.is_dir() and not any(path.iterdir()):
        path.rmdir()
        path = path.parent


def _read_marker(directory: Path) -> list[str] | None:
    """The files a previous install wrote, or None when the marker is absent or not ours."""
    marker = directory / MARKER_NAME
    try:
        document = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(document, dict) or document.get("installed_by") != MARKER_OWNER:
        return None
    files = document.get("files")
    if not isinstance(files, list):
        return []
    return [name for name in files if isinstance(name, str) and _is_relative_name(name)]


def _is_relative_name(name: str) -> bool:
    parts = name.split("/")
    return (
        bool(name)
        and name != MARKER_NAME
        and all(part not in ("", ".", "..") for part in parts)
        and (":" not in name and "\\" not in name)
    )


def _is_link(path: Path) -> bool:
    """A symbolic link or, on Windows, a junction or any other reparse point."""
    import stat

    if path.is_symlink():
        return True
    try:
        attributes = getattr(os.lstat(path), "st_file_attributes", 0)
    except OSError:
        return False
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))
