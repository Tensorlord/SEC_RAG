"""The Python environment of the agent evaluation. No command is run: a fake runner records them."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from sec_rag.agent_eval import python_environment as environment

APP_DIRECTORY = Path(__file__).resolve().parents[1]

PYPROJECT = """
[project]
name = "example"
dependencies = ["alpha>=1", "beta[extra]>=2,<3"]

[project.optional-dependencies]
agent-eval = ["gamma==4.5"]
dev = ["delta"]
"""


def app(tmp_path: Path) -> Path:
    directory = tmp_path / "app"
    directory.mkdir()
    (directory / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    return directory


class Commands:
    """Records the commands; ``venv`` makes the interpreter, as the real one does."""

    def __init__(self, failing: str | None = None) -> None:
        self.run: list[tuple[list[str], Path]] = []
        self.failing = failing

    def __call__(self, argv, directory: Path) -> int:
        argv = list(argv)
        self.run.append((argv, directory))
        if self.failing is not None and self.failing in argv:
            return 1
        if "venv" in argv:
            python = environment.interpreter(Path(argv[-1]))
            python.parent.mkdir(parents=True)
            python.write_bytes(b"")
        return 0

    def named(self) -> list[str]:
        """Each command by its module, or ``import`` for the ``-c`` command."""
        return [
            "import" if "-c" in argv else " ".join(argv[argv.index("-m") + 1 :][:2])
            for argv, _ in self.run
        ]


def test_a_missing_environment_is_created_filled_and_checked(tmp_path):
    app_directory, directory, commands = app(tmp_path), tmp_path / "environment", Commands()

    python = environment.refresh(directory, app_directory=app_directory, run=commands)

    assert python == directory / "Scripts" / "python.exe"
    (create, _), (install, _), (check, _), (imports, imported_from) = commands.run
    # The base interpreter is the one that runs the command; everything later runs in the new one.
    assert create == [sys.executable, "-I", "-m", "venv", str(directory)]
    assert [argv[0] for argv in (install, check, imports)] == [str(python)] * 3
    # The app's dependencies and the evaluation's extra: no other extra, and not the app itself.
    assert install[install.index("install") :] == [
        "install", "--upgrade", "--quiet", "--disable-pip-version-check",
        "alpha>=1", "beta[extra]>=2,<3", "gamma==4.5",
    ]
    assert check[check.index("pip") :][:2] == ["pip", "check"]
    assert "claude_agent_sdk" in imports[-1] and "langfuse" in imports[-1]
    assert imported_from == app_directory


def test_an_existing_environment_is_brought_up_to_date_and_not_created_again(tmp_path):
    app_directory, directory = app(tmp_path), tmp_path / "environment"
    environment.refresh(directory, app_directory=app_directory, run=Commands())
    commands = Commands()

    environment.refresh(directory, app_directory=app_directory, run=commands)

    assert commands.named() == ["pip install", "pip check", "import"]


def test_a_directory_with_other_content_is_left_alone(tmp_path):
    app_directory, directory, commands = app(tmp_path), tmp_path / "documents", Commands()
    directory.mkdir()
    (directory / "notes.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(environment.PythonEnvironmentError, match="no virtual environment"):
        environment.refresh(directory, app_directory=app_directory, run=commands)

    assert commands.run == []


@pytest.mark.parametrize(
    ("failing", "ran"),
    [
        ("venv", ["venv {directory}"]),
        ("install", ["venv {directory}", "pip install"]),
        ("check", ["venv {directory}", "pip install", "pip check"]),
    ],
)
def test_a_failed_step_ends_the_refresh(tmp_path, failing, ran):
    app_directory, directory = app(tmp_path), tmp_path / "environment"
    commands = Commands(failing)

    with pytest.raises(environment.PythonEnvironmentError, match=r"failed \(exit 1\)"):
        environment.refresh(directory, app_directory=app_directory, run=commands)

    assert commands.named() == [step.format(directory=directory) for step in ran]


# --------------------------------------------------------------------------- the configuration


def configuration(tmp_path: Path, **changes) -> Path:
    document = {"version": 1, "directory": str(tmp_path / "environment"), **changes}
    path = tmp_path / "environment.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_the_directory_comes_from_the_configuration(tmp_path):
    assert environment.load_directory(configuration(tmp_path)) == tmp_path / "environment"


def test_a_directory_that_starts_with_a_tilde_is_taken_from_the_home_directory(
    tmp_path, monkeypatch
):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))

    path = configuration(tmp_path, directory="~/.venvs/example")

    assert environment.load_directory(path) == home / ".venvs" / "example"


def test_the_local_file_beside_the_configuration_replaces_it(tmp_path):
    path = configuration(tmp_path)
    (tmp_path / "environment.local.json").write_text(
        json.dumps({"version": 1, "directory": str(tmp_path / "machine-environment")}),
        encoding="utf-8",
    )

    assert environment.load_directory(path) == tmp_path / "machine-environment"


def test_a_local_file_that_cannot_be_used_is_refused(tmp_path):
    path = configuration(tmp_path)
    (tmp_path / "environment.local.json").write_text(
        json.dumps({"version": 1, "directory": "relative/environment"}), encoding="utf-8"
    )

    with pytest.raises(environment.PythonEnvironmentError, match=r"environment\.local\.json"):
        environment.load_directory(path)


def test_the_checked_in_configuration_names_no_machine_specific_directory():
    document = json.loads(environment.CONFIG_PATH.read_text(encoding="utf-8"))

    assert document["directory"].startswith("~/")


def test_the_checked_in_configuration_names_a_directory_outside_every_repository():
    assert environment.load_directory().is_absolute()


@pytest.mark.parametrize(
    "changes",
    [
        {"directory": "relative/environment"},
        {"directory": str(APP_DIRECTORY / "environment")},  # inside this repository
        {"directory": None},
        {"version": 2},
        {"version": True},
        {"python": "3.12"},
    ],
)
def test_an_unusable_configuration_is_refused(tmp_path, changes):
    with pytest.raises(environment.PythonEnvironmentError):
        environment.load_directory(configuration(tmp_path, **changes))


# --------------------------------------------------------------------------- the command line


def test_interpreter_prints_the_path_with_forward_slashes(tmp_path, capsys):
    python = environment.interpreter(tmp_path / "environment")
    python.parent.mkdir(parents=True)
    python.write_bytes(b"")

    code = environment.main(["interpreter"], config_path=configuration(tmp_path))

    assert code == 0
    assert capsys.readouterr().out == python.as_posix() + "\n"


def test_interpreter_exits_2_when_there_is_no_environment(tmp_path, capsys):
    code = environment.main(["interpreter"], config_path=configuration(tmp_path))

    captured = capsys.readouterr()
    assert (code, captured.out) == (2, "")
    assert "refresh" in captured.err


def test_a_failed_refresh_exits_2(tmp_path, capsys):
    code = environment.main(
        ["refresh"], config_path=configuration(tmp_path), run=Commands(failing="venv")
    )

    assert code == 2
    assert "failed (exit 1)" in capsys.readouterr().err


def test_it_runs_with_the_standard_library_alone():
    # -S: no site packages, as in an interpreter that has none of the dependencies yet.
    result = subprocess.run(
        [sys.executable, "-S", "-m", "sec_rag.agent_eval.python_environment", "--help"],
        cwd=APP_DIRECTORY, capture_output=True, text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "refresh" in result.stdout
