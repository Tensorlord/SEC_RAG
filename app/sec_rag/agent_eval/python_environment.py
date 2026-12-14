"""The Python environment that the agent evaluation runs in.

It is a virtual environment outside every repository, shared by the checkouts of this one, so
that the evaluation's dependencies stay out of the global Python. It holds what
``app/pyproject.toml`` declares for the app and its ``agent-eval`` extra, and not the code of a
checkout: ``python -m`` run from ``app/`` imports the checkout it is run from. Its directory is
set per machine in ``config/agent_eval_environment.json``; the untracked file
``config/agent_eval_environment.local.json`` replaces it where it exists.

    python -m sec_rag.agent_eval.python_environment refresh       create it or bring it up to date
    python -m sec_rag.agent_eval.python_environment interpreter   print the path of its interpreter

Standard library only, because it runs before the environment exists. Exit code 2: it could
not do what was asked.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tomllib
from collections.abc import Callable, Sequence
from pathlib import Path

from sec_rag.errors import ConfigurationError

APP_DIRECTORY = Path(__file__).resolve().parents[2]
CONFIG_PATH = APP_DIRECTORY / "config" / "agent_eval_environment.json"
_CONFIG_VERSION = 1
_EXTRA = "agent-eval"
# What a run imports: its command line, and the two packages that it imports only when it needs
# them.
_IMPORT_CHECK = "import sec_rag.agent_eval.__main__, claude_agent_sdk, langfuse.api"
CANNOT = 2

# Runs a command in a directory and returns its exit code; its output goes to the console.
CommandRunner = Callable[[Sequence[str], Path], int]


class PythonEnvironmentError(ConfigurationError):
    """The environment cannot be located, built or used."""


def load_directory(path: Path = CONFIG_PATH) -> Path:
    """The configured directory of the environment: absolute and outside every repository.

    A leading ``~`` stands for the home directory. The untracked file beside ``path`` with the
    suffix ``.local.json`` takes the place of ``path`` where it exists, so that a machine's own
    value never enters the repository."""
    local = path.with_suffix(".local.json")
    if local.is_file():
        path = local
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as failure:
        raise PythonEnvironmentError(f"{path}: cannot be read ({type(failure).__name__})") from None
    if (
        not isinstance(document, dict)
        or set(document) != {"version", "directory"}
        or type(document["version"]) is not int
        or document["version"] != _CONFIG_VERSION
        or not isinstance(document["directory"], str)
    ):
        raise PythonEnvironmentError(
            f'{path}: expected "version": {_CONFIG_VERSION} and "directory", a path'
        )
    try:
        directory = Path(document["directory"]).expanduser()
    except RuntimeError:
        raise PythonEnvironmentError(f"{path}: the home directory is unknown") from None
    if not directory.is_absolute():
        raise PythonEnvironmentError(f"{path}: directory must be an absolute path")
    if any((parent / ".git").exists() for parent in (directory, *directory.parents)):
        raise PythonEnvironmentError(f"{path}: directory must lie outside every git repository")
    return directory


def interpreter(directory: Path) -> Path:
    """The interpreter of the environment in ``directory`` (a Windows layout)."""
    return directory / "Scripts" / "python.exe"


def requirements(app_directory: Path = APP_DIRECTORY) -> list[str]:
    """What the environment holds: the app's dependencies and those of the evaluation's extra."""
    path = app_directory / "pyproject.toml"
    try:
        project = tomllib.loads(path.read_text(encoding="utf-8"))["project"]
        return [*project["dependencies"], *project["optional-dependencies"][_EXTRA]]
    except (OSError, ValueError, KeyError, TypeError) as failure:
        raise PythonEnvironmentError(
            f"{path}: cannot read the dependencies ({type(failure).__name__})"
        ) from None


def _run(argv: Sequence[str], directory: Path) -> int:
    return subprocess.run(list(argv), cwd=directory, stdin=subprocess.DEVNULL).returncode


def refresh(
    directory: Path, *, app_directory: Path = APP_DIRECTORY, run: CommandRunner = _run
) -> Path:
    """Create the environment in ``directory`` when it is not there, install the declared
    dependencies into it, upgraded to the newest releases they allow, and check that they fit
    together and that the evaluation of this checkout imports. Return its interpreter."""
    wanted = requirements(app_directory)
    python = interpreter(directory)

    def step(description: str, argv: Sequence[str]) -> None:
        print(f"{description} ...", flush=True)
        try:
            code = run(argv, app_directory)
        except OSError as failure:
            raise PythonEnvironmentError(f"{description} failed: {type(failure).__name__}") from None
        if code != 0:
            raise PythonEnvironmentError(f"{description} failed (exit {code}); its output is above")

    if not python.is_file():
        is_environment = (directory / "pyvenv.cfg").is_file()
        if directory.exists() and not is_environment and any(directory.iterdir()):
            raise PythonEnvironmentError(
                f"{directory} holds files and is no virtual environment: choose another directory"
            )
        step(f"creating {directory}", [sys.executable, "-I", "-m", "venv", str(directory)])
    step(
        "installing the dependencies",
        [str(python), "-I", "-m", "pip", "install", "--upgrade", "--quiet",
         "--disable-pip-version-check", *wanted],
    )
    step(
        "checking the installed packages",
        [str(python), "-I", "-m", "pip", "check", "--disable-pip-version-check"],
    )
    # -E and not -I: the checkout's code is found in the working directory.
    step("importing the evaluation", [str(python), "-E", "-c", _IMPORT_CHECK])
    return python


def main(
    argv: Sequence[str] | None = None,
    *,
    config_path: Path = CONFIG_PATH,
    run: CommandRunner = _run,
) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sec_rag.agent_eval.python_environment",
        description="The virtual environment that the agent evaluation runs in.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("refresh", help="create the environment or bring it up to date")
    commands.add_parser("interpreter", help="print the path of the environment's interpreter")
    arguments = parser.parse_args(argv)
    try:
        directory = load_directory(config_path)
        if arguments.command == "refresh":
            python = refresh(directory, run=run)
            print(f"Ready: {python.as_posix()}")
        else:
            python = interpreter(directory)
            if not python.is_file():
                raise PythonEnvironmentError(
                    f"there is no environment in {directory}: create it with the refresh command"
                )
            print(python.as_posix())
    except ConfigurationError as failure:
        print(f"error: {failure}", file=sys.stderr)
        return CANNOT
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
